"""Autonomous simulator match driven only through the GUI execution adapter.

The policy, encoder and C++ simulator are the same ones the dashboard uses.
The difference is the action path: a deploy is not applied to the engine until
two real mouse clicks have landed on the local Tk test surface and the surface
has reported both coordinates back.  A missing click, wrong slot, wrong tile,
focus loss or emergency stop rejects the action and stops the match.

This is the validation surface for a future authorized external environment.
It is intentionally not connected to the official game.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
for entry in (str(ROOT), str(ROOT / "python_ai"), str(ROOT / "perception")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import clash_royale_env  # noqa: E402
from python_ai.eval.match_outcome import score_from_towers  # noqa: E402
from python_ai.models.policy_io import LSTM_HIDDEN  # noqa: E402
from python_ai.search.search import greedy_from_logits, policy_head  # noqa: E402

from live.execution import (  # noqa: E402
    ActionRequest,
    ExecutionCalibration,
    ExecutionController,
    WindowsGuiBackend,
    calibrate_for_title,
    client_rect,
    focus_window,
    load_calibration,
    save_calibration,
    validate_engine_action,
)
from live.gui_surface_protocol import ARENA, CARDS, TITLE  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
SKIP = 10
TICKS_PER_SECOND = 10.0
REGULATION_TICKS = 1800
RESULT_NAMES = {1.0: "Blue wins", 0.5: "Draw", 0.0: "Red wins"}


def _card(card_id):
    try:
        info = clash_royale_env.get_card_info(int(card_id))
        return {"id": int(card_id), "name": str(info["name"]),
                "cost": float(info.get("cost", 0))}
    except Exception:
        return {"id": int(card_id), "name": f"card {card_id}", "cost": 0.0}


def _result_name(env):
    try:
        return RESULT_NAMES[score_from_towers(env)]
    except Exception:
        return "Finished"


def _players(env, tower_max):
    lane_y = float(clash_royale_env.arena_princess_y(0))
    enemy_lane_y = float(clash_royale_env.arena_princess_y(1))
    king_y = {0: float(clash_royale_env.arena_king_y(0)),
              1: float(clash_royale_env.arena_king_y(1))}
    lane_x = (float(clash_royale_env.ARENA_LEFT_LANE_X),
              float(clash_royale_env.ARENA_RIGHT_LANE_X))
    out = []
    for team in (0, 1):
        towers = []
        princess_y = lane_y if team == 0 else enemy_lane_y
        for slot, name in enumerate(("King", "Left Princess", "Right Princess")):
            x = float(clash_royale_env.ARENA_CENTER_X) if slot == 0 else lane_x[slot - 1]
            y = king_y[team] if slot == 0 else princess_y
            try:
                hp = max(0.0, float(env.get_tower_hp(team, slot)))
                max_hp = float(env.get_tower_max_hp(team, slot))
                if max_hp > 0:
                    tower_max[(team, slot)] = max_hp
                else:
                    max_hp = tower_max.get((team, slot), 0.0)
                towers.append({"slot": slot, "name": name, "x": x, "y": y,
                               "hp": hp, "maxHp": max_hp})
            except Exception:
                towers.append({"slot": slot, "name": name, "x": x, "y": y,
                               "hp": 0.0, "maxHp": tower_max.get((team, slot), 0.0)})
        out.append({"team": team,
                    "hand": [_card(c) for c in env.get_hand_for_team(team)],
                    "elixir": float(env.get_elixir_for_team(team)),
                    "towers": towers})
    return out


def _units(env):
    out = []
    for unit in env.get_units():
        if getattr(unit, "tower", False):
            continue
        out.append({"id": int(unit.id), "name": str(unit.name),
                    "team": int(unit.team), "x": float(unit.x), "y": float(unit.y),
                    "hp": float(unit.hp),
                    "building": bool(getattr(unit, "building", False)),
                    "spell": bool(getattr(unit, "spell", False))})
    return out


class GuiSurface:
    """Owns the Tk test-surface process and the physical-click receipts."""

    def __init__(self, token: str, log=None):
        self.token = token
        self._log = log or (lambda *_args: None)
        self.process = None
        self.title = TITLE
        self._lock = threading.RLock()
        self._click_cond = threading.Condition(self._lock)
        self.clicks: deque = deque(maxlen=200)
        self.total_clicks = 0
        self.last_register = None
        self.last_error = ""

    @property
    def running(self):
        return bool(self.process is not None and self.process.poll() is None)

    def open(self, port: int, timeout: float = 10.0) -> tuple[bool, str]:
        with self._lock:
            if self.running:
                return True, "test surface already running"
            script = ROOT / "perception" / "tools" / "gui_surface.py"
            if not script.is_file():
                return False, f"test surface missing: {script}"
            python = Path(sys.executable)
            pythonw = python.with_name("pythonw.exe")
            exe = str(pythonw if pythonw.is_file() else python)
            cmd = [exe, str(script), "--url", f"http://127.0.0.1:{port}",
                   "--token", self.token]
            try:
                self.process = subprocess.Popen(cmd, cwd=str(ROOT))
            except Exception as exc:
                self.last_error = str(exc)
                return False, f"could not open test surface: {exc}"
            deadline = time.time() + timeout
            hwnd = None
            while time.time() < deadline:
                if self.process.poll() is not None:
                    self.last_error = "test surface exited during startup"
                    return False, self.last_error
                try:
                    from live.execution import find_window
                    hwnd = find_window(TITLE)
                except Exception:
                    hwnd = None
                if hwnd:
                    break
                time.sleep(0.15)
            if not hwnd:
                self.last_error = "test surface window did not appear"
                return False, self.last_error
            self.last_error = ""
            return True, "test surface opened"

    def register(self, payload: dict) -> tuple[bool, str]:
        if payload.get("token") != self.token:
            return False, "invalid surface token"
        with self._lock:
            self.last_register = {k: payload.get(k) for k in
                                  ("title", "width", "height", "pid", "at")}
        return True, "registered"

    def accept_click(self, payload: dict) -> tuple[bool, str]:
        if payload.get("token") != self.token:
            return False, "invalid surface token"
        with self._click_cond:
            click = {
                "x": int(payload.get("x", -1)), "y": int(payload.get("y", -1)),
                "slot": payload.get("slot"),
                "tile": payload.get("tile"),
                "width": payload.get("width"), "height": payload.get("height"),
                "at": float(payload.get("at") or time.time()),
            }
            self.clicks.append(click)
            self.total_clicks += 1
            self._click_cond.notify_all()
        return True, "click recorded"

    def click_mark(self) -> int:
        with self._lock:
            return len(self.clicks)

    def wait_for_clicks(self, mark: int, slot: int, tile: tuple[int, int],
                        timeout: float = 2.0) -> tuple[bool, str, list[dict]]:
        deadline = time.time() + timeout
        with self._click_cond:
            while len(self.clicks) < mark + 2 and time.time() < deadline:
                self._click_cond.wait(max(0.02, deadline - time.time()))
            new = list(self.clicks)[mark:mark + 2]
        if len(new) < 2:
            return False, f"GUI confirmation missing ({len(new)}/2 clicks)", new
        first, second = new
        if first.get("slot") != slot:
            return False, f"card click landed on slot {first.get('slot')}, expected {slot}", new
        expected_tile = [int(round(tile[0])), int(round(tile[1]))]
        if second.get("tile") != expected_tile:
            return False, f"arena click landed on tile {second.get('tile')}, expected {expected_tile}", new
        return True, "two clicks confirmed at the intended slot and tile", new

    def close(self):
        with self._lock:
            process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass

    def snapshot(self):
        with self._lock:
            return {
                "running": self.running,
                "title": TITLE,
                "lastRegister": dict(self.last_register) if self.last_register else None,
                "lastError": self.last_error,
                "totalClicks": self.total_clicks,
                "clicks": list(self.clicks)[-8:],
            }


class GuiSimRunner:
    """One full local-simulator match with GUI-confirmed deployments."""

    def __init__(self, net, deck, opp_deck, device, seed, *, port: int,
                 max_ticks: int = REGULATION_TICKS, speed: float = 8.0,
                 log=None):
        self.net = net
        self.deck = list(deck)
        self.opp_deck = list(opp_deck)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.port = int(port)
        self.max_ticks = int(max_ticks)
        self.speed = float(speed)
        self._log = log or (lambda *_args: None)
        self.surface = GuiSurface(__import__("secrets").token_urlsafe(24), log=log)
        self.controller = ExecutionController(WindowsGuiBackend(), dry_run=True, log=log)
        saved = load_calibration()
        if saved is not None and saved.title == TITLE:
            self.controller.set_calibration(saved)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._run = None
        self._counter = 0
        self._tower_max = {}
        self._latencies = []
        self._execution_latencies = []
        self._decisions = deque(maxlen=40)
        self.state = self._idle("Ready. Open the test surface, calibrate, then start.")
        self._configured = False

    # ------------------------------------------------------------- lifecycle
    def _idle(self, message):
        return {
            "status": "idle", "running": False, "message": message,
            "tick": 0, "maxTicks": self.max_ticks,
            "regulationTicks": REGULATION_TICKS,
            "result": None, "players": None, "units": [], "decision": None,
            "stats": {"decisions": 0, "deployments": 0, "rejected": 0,
                      "waits": 0, "successfulActions": 0, "rejectedActions": 0,
                      "lastLatencyMs": None, "medianLatencyMs": None,
                      "visionLatencyMs": None, "executionLatencyMs": None,
                      "lastExecutionMs": None, "endToEndMs": None},
            "decisionLog": [],
            "surface": self.surface.snapshot(),
            "execution": self.controller.snapshot(),
            "speed": self.speed,
            "dryRun": self.controller.dry_run,
            "calibrated": self.controller.calibration is not None,
            "authorization": "local test surface only; official input disabled",
        }

    def set_net(self, net):
        self.net = net

    def configure(self, *, speed=None, dry_run=None) -> tuple[bool, str]:
        with self._lock:
            if speed is not None:
                try:
                    value = float(speed)
                except (TypeError, ValueError):
                    return False, "speed must be a number"
                if value not in (1.0, 2.0, 4.0, 8.0):
                    return False, "speed must be 1, 2, 4 or 8"
                self.speed = value
            if dry_run is not None:
                self.controller.set_dry_run(bool(dry_run))
            self.state["speed"] = self.speed
            self.state["dryRun"] = self.controller.dry_run
        return True, "execution configuration updated"

    def calibrate(self) -> tuple[bool, str]:
        ok, message = self.surface.open(self.port)
        if not ok and not self.surface.running:
            return False, message
        try:
            profile = calibrate_for_title(TITLE, arena=ARENA, cards=CARDS,
                                          source="gui-test-surface")
            save_calibration(profile)
            self.controller.set_calibration(profile)
            hwnd = profile.hwnd
            if hwnd:
                focus_window(hwnd)
            with self._lock:
                self.state["calibrated"] = True
                self.state["execution"] = self.controller.snapshot()
            return True, "calibrated to the test surface"
        except Exception as exc:
            with self._lock:
                self.state["execution"] = self.controller.snapshot()
            return False, f"calibration failed: {exc}"

    def open_surface(self) -> tuple[bool, str]:
        ok, message = self.surface.open(self.port)
        if ok:
            self.calibrate()
        with self._lock:
            self.state["surface"] = self.surface.snapshot()
            self.state["execution"] = self.controller.snapshot()
        return ok, message

    def close_surface(self):
        self.stop()
        self.surface.close()

    def start(self) -> tuple[bool, str]:
        if self.net is None:
            return False, "checkpoint is not loaded"
        with self._cond:
            if self._run and self._run["thread"].is_alive():
                return False, "GUI simulator match already active"
        ok, message = self.surface.open(self.port)
        if not ok and not self.surface.running:
            return False, message
        if self.controller.calibration is None:
            ok, message = self.calibrate()
            if not ok:
                return False, message
        else:
            hwnd = self.controller.calibration.hwnd
            if not hwnd or not focus_window(hwnd):
                ok, message = self.calibrate()
                if not ok:
                    return False, message
        self.controller.reset_emergency()
        with self._cond:
            self._counter += 1
            run = {"id": self._counter, "stop": threading.Event(),
                   "paused": False, "thread": None}
            self._tower_max = {}
            self._latencies.clear()
            self._execution_latencies.clear()
            self._decisions.clear()
            self.state = self._idle("Starting GUI-driven simulator match...")
            self.state.update(status="running", running=True, result=None)
            thread = threading.Thread(target=self._worker, args=(run,),
                                      name=f"gui-sim-{run['id']}", daemon=True)
            run["thread"] = thread
            self._run = run
            thread.start()
        self._log("execution", "GUI simulator match started; every deployment needs two clicks.", "system")
        return True, "GUI simulator started"

    def pause(self):
        with self._cond:
            if not (self._run and self._run["thread"].is_alive()):
                return False, "no GUI simulator match"
            self._run["paused"] = True
            self.state.update(status="paused", message="Paused before the next decision.")
            self._cond.notify_all()
        return True, "paused"

    def resume(self):
        with self._cond:
            if not (self._run and self._run["thread"].is_alive()):
                return False, "no GUI simulator match"
            self._run["paused"] = False
            self.state.update(status="running", message="Running.")
            self._cond.notify_all()
        return True, "resumed"

    def stop(self, label="Stopped"):
        with self._cond:
            run = self._run
            if not (run and run["thread"].is_alive()):
                return False, "no active GUI simulator match"
            run["stop"].set()
            self._cond.notify_all()
            thread = run["thread"]
        thread.join(timeout=4.0)
        with self._cond:
            if self.state.get("result") is None:
                self.state["result"] = label
            self.state.update(status="stopped", running=False,
                              message=f"{label}. No further actions will be sent.")
            self.state["execution"] = self.controller.snapshot()
        return True, "stopped"

    def emergency(self):
        result = self.controller.emergency_stop()
        self.stop("Emergency stop")
        return True, f"emergency stop; {result['drained']} queued actions cancelled"

    def snapshot(self):
        with self._lock:
            state = dict(self.state)
            state["surface"] = self.surface.snapshot()
            state["execution"] = self.controller.snapshot()
            state["decisionLog"] = list(self._decisions)[-20:]
            state["calibrated"] = self.controller.calibration is not None
            state["dryRun"] = self.controller.dry_run
            return state

    # ---------------------------------------------------------------- worker
    def _worker(self, run):
        env = None
        try:
            env = CE(list(self.deck), list(self.opp_deck), self.max_ticks)
            env.seed(self.seed)
            env.reset()
            obs = env.get_observation_for_team(0)
            hidden = (torch.zeros(1, LSTM_HIDDEN, device=self.device),
                      torch.zeros(1, LSTM_HIDDEN, device=self.device))
            decisions = deployments = rejected = waits = successful = 0
            done = False
            max_steps = math.ceil(self.max_ticks / SKIP)
            with self._cond:
                self.state.update(
                    status="running", running=True, tick=int(env.get_current_tick()),
                    players=_players(env, self._tower_max), units=_units(env),
                    result=None, message="Neural policy running through GUI clicks.")
            while not done and decisions < max_steps:
                with self._cond:
                    while not run["stop"].is_set() and run["paused"]:
                        self._cond.wait(0.1)
                    if run["stop"].is_set():
                        break
                started = time.perf_counter()
                obs_t = torch.tensor(np.asarray(obs, dtype=np.float32),
                                     device=self.device).unsqueeze(0)
                card_logits, card_embeds, spatial_map, value, hidden_next = policy_head(
                    self.net, obs_t, hidden)
                action = greedy_from_logits(self.net, obs_t, card_logits, card_embeds,
                                            spatial_map, hidden_next)
                inference_ms = (time.perf_counter() - started) * 1000.0
                hand = list(env.get_hand())
                slot = int(action[0])
                x, y = float(action[1]), float(action[2])
                card_id = int(hand[slot]) if slot < len(hand) else -1
                wait = card_id == -1
                probs = torch.softmax(card_logits[0], dim=-1).detach().cpu().numpy()
                probability = float(probs[slot]) if slot < len(probs) else 0.0
                valid, reasons = (True, []) if wait else validate_engine_action(
                    env, slot, card_id, (x, y))
                decision_id = decisions + 1
                request = ActionRequest(
                    match_id=f"gui-{run['id']}", decision_id=decision_id,
                    slot=None if wait else slot, tile=None if wait else (x, y),
                    card_id=None if wait else card_id,
                    card_name="Wait" if wait else _card(card_id)["name"],
                    probability=probability, wait=wait, valid=valid,
                    validation=reasons, inference_ms=inference_ms,
                    source="gui-simulator", dry_run=self.controller.dry_run)
                exec_started = time.perf_counter()
                mark = self.surface.click_mark()
                receipt = self.controller.submit(request, timeout=4.0)
                execution_ms = (time.perf_counter() - exec_started) * 1000.0
                click_result = None
                confirmed = receipt.ok
                if confirmed and not wait and not self.controller.dry_run:
                    confirmed, click_message, click_result = self.surface.wait_for_clicks(
                        mark, slot, (int(round(x)), int(round(y))), timeout=2.5)
                    if not confirmed:
                        receipt.ok = False
                        receipt.reason = click_message
                        receipt.confirmation = click_message
                accepted = False
                if wait:
                    result = env.step(slot, x, y, SKIP)
                    waits += 1
                    done = bool(result.done)
                elif not valid:
                    rejected += 1
                elif not confirmed:
                    rejected += 1
                    with self._cond:
                        self.state.update(
                            status="error", running=False,
                            message=f"Execution stopped: {receipt.reason}")
                    run["stop"].set()
                else:
                    previous = env.get_last_played_tick(0, card_id)
                    result = env.step(slot, x, y, SKIP)
                    accepted = env.get_last_played_tick(0, card_id) != previous
                    if accepted:
                        deployments += 1
                        successful += 1
                    else:
                        rejected += 1
                    done = bool(result.done)
                if not run["stop"].is_set():
                    # Always advance the observation, including after a wait;
                    # reusing the previous board would feed the recurrent
                    # policy stale state.
                    try:
                        obs = env.get_observation_for_team(0)
                    except Exception:
                        pass
                hidden = hidden_next
                decisions += 1
                self._latencies.append(inference_ms)
                self._execution_latencies.append(execution_ms)
                total_ms = inference_ms + execution_ms
                decision = {
                    "id": decision_id,
                    "tick": int(env.get_current_tick()),
                    "at": time.strftime("%H:%M:%S"),
                    "slot": None if wait else slot,
                    "cardId": None if wait else card_id,
                    "cardName": "Wait" if wait else _card(card_id)["name"],
                    "x": x, "y": y,
                    "probability": round(probability, 5),
                    "valid": valid, "validation": reasons,
                    "wait": wait,
                    "accepted": accepted,
                    "confirmed": bool(confirmed),
                    "inferenceMs": round(inference_ms, 3),
                    "executionMs": round(execution_ms, 3),
                    "totalMs": round(total_ms, 3),
                    "execution": receipt.to_dict(),
                    "clicks": click_result,
                    "policy": [
                        {"slot": i, "name": _card(c)["name"], "cost": _card(c)["cost"],
                         "probability": round(float(probs[i]), 5), "chosen": i == slot}
                        for i, c in enumerate(hand)
                    ] + [{"slot": len(hand), "name": "Wait", "cost": 0,
                          "probability": round(float(probs[len(hand)]), 5),
                          "chosen": wait}],
                }
                self._decisions.append(decision)
                stats = {
                    "decisions": decisions, "deployments": deployments,
                    "rejected": rejected, "waits": waits,
                    "successfulActions": successful,
                    "rejectedActions": rejected,
                    "lastLatencyMs": round(inference_ms, 3),
                    "medianLatencyMs": round(float(statistics.median(self._latencies)), 3),
                    "visionLatencyMs": None,
                    "executionLatencyMs": round(float(statistics.median(
                        self._execution_latencies)), 3),
                    "lastExecutionMs": round(execution_ms, 3),
                    "endToEndMs": round(total_ms, 3),
                }
                result_name = _result_name(env) if done else None
                with self._cond:
                    self.state.update(
                        tick=int(env.get_current_tick()),
                        players=_players(env, self._tower_max), units=_units(env),
                        decision=decision, stats=stats, result=result_name,
                        status="finished" if done else "running",
                        running=not done,
                        message=("Match finished: " + result_name) if done
                        else "Running. Every deploy is confirmed by the GUI surface.")
                if done:
                    break
                if run["stop"].is_set():
                    break
                # Pace in slices so pause and emergency are responsive.  A
                # match remains a full 1800-tick match; speed only shortens the
                # wall-clock wait between decisions.  At 8x inference + clicks
                # can exceed the budget entirely; that is not an error.
                remaining = (1.0 / max(0.25, self.speed)) - (
                    time.perf_counter() - started)
                while remaining > 0:
                    if run["stop"].is_set():
                        break
                    with self._cond:
                        paused = run["paused"]
                    if paused:
                        break
                    time.sleep(max(0.001, min(0.02, remaining)))
                    remaining = (1.0 / max(0.25, self.speed)) - (
                        time.perf_counter() - started)
            with self._cond:
                if run["stop"].is_set() and self.state.get("status") not in ("error",):
                    self.state.update(status="stopped", running=False,
                                      message="Stopped. No further actions will be sent.")
                elif not done:
                    self.state.update(status="error", running=False,
                                      message="Decision budget exhausted before the match ended.")
                self.state["surface"] = self.surface.snapshot()
                self.state["execution"] = self.controller.snapshot()
        except Exception as exc:
            traceback.print_exc()
            with self._cond:
                self.state.update(status="error", running=False,
                                  message=f"{type(exc).__name__}: {exc}")
                self.state["execution"] = self.controller.snapshot()
