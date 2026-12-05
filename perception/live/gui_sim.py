"""Autonomous simulator match driven only through the GUI execution adapter.

The policy, encoder and C++ simulator are the same ones the dashboard uses.
The difference is the action path: a deploy is not applied to the engine until
two real mouse clicks have landed on the local Tk test surface and the surface
has reported both coordinates back.  A missing click, wrong slot, wrong tile,
focus loss or emergency stop rejects the action and stops the match.

Before any physical deployment the operator is asked on the test surface
("deploy this play? yes/no").  A decline skips the deployment: the match keeps
running, the clock advances and no click is sent.

This is the validation surface for a future authorized external environment.
It is intentionally not connected to the official game.
"""
from __future__ import annotations

import atexit
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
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
    ActionReceipt,
    ActionRequest,
    ExecutionCalibration,
    ExecutionController,
    WindowsGuiBackend,
    calibrate_for_title,
    client_rect,
    find_window,
    focus_window,
    foreground_window,
    load_calibration,
    save_calibration,
    validate_engine_action,
)
from live.gui_surface_protocol import ARENA, CARDS, TITLE  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
SKIP = 10
TICKS_PER_SECOND = 10.0
REGULATION_TICKS = 1800
# How long the operator has to answer a deployment prompt before it is treated
# as "no".  The match waits on the surface, so this is the only bound on it.
APPROVAL_TIMEOUT_S = 30.0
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
        self.hwnd: int | None = None
        self.title = TITLE
        self._lock = threading.RLock()
        self._click_cond = threading.Condition(self._lock)
        self.clicks: deque = deque(maxlen=200)
        self.total_clicks = 0
        self.last_register = None
        self.last_error = ""
        self.focus_req = 0
        self._armed = None
        self._approval = None

    @property
    def running(self):
        return bool(self.process is not None and self.process.poll() is None)

    def request_focus(self):
        with self._lock:
            self.focus_req += 1

    def open(self, port: int, timeout: float = 10.0) -> tuple[bool, str]:
        with self._lock:
            if self.running and self.hwnd:
                return True, "test surface already running"
            script = ROOT / "perception" / "tools" / "gui_surface.py"
            if not script.is_file():
                return False, f"test surface missing: {script}"
            # Tk needs only the standard library. Launch the base interpreter
            # so the Popen PID is the window owner, including from a Windows venv.
            cmd = [sys._base_executable, str(script), "--url", f"http://127.0.0.1:{port}",
                   "--token", self.token]
            self.hwnd = None
            self.last_register = None
            self.focus_req = 0
            try:
                self.process = subprocess.Popen(
                    cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as exc:
                self.last_error = str(exc)
                return False, f"could not open test surface: {exc}"
            process = self.process
        deadline = time.monotonic() + timeout
        with self._click_cond:
            while process.poll() is None and time.monotonic() < deadline:
                if self.last_register is not None:
                    hwnd = find_window(TITLE, pid=process.pid)
                    if hwnd:
                        self.hwnd = hwnd
                        self.last_error = ""
                        return True, "test surface opened"
                self._click_cond.wait(0.1)
            self.last_error = (f"Test surface exited during startup (code {process.returncode})." if process.poll() is not None
                               else "Test surface did not register. Start play.ps1 on your Windows desktop.")
        self.close()
        return False, self.last_error

    def register(self, payload: dict) -> tuple[bool, str]:
        if payload.get("token") != self.token:
            return False, "invalid surface token"
        with self._click_cond:
            if not self.running or payload.get("pid") != self.process.pid or payload.get("title") != TITLE:
                return False, "registration does not match the launched surface"
            self.last_register = {k: payload.get(k) for k in
                                  ("title", "width", "height", "pid", "at")}
            self._click_cond.notify_all()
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
                "matchId": payload.get("matchId"),
                "decisionId": payload.get("decisionId"),
            }
            self.total_clicks += 1
            click["sequence"] = self.total_clicks
            self.clicks.append(click)
            self._click_cond.notify_all()
        return True, "click recorded"

    def acknowledge_action(self, payload: dict) -> tuple[bool, str]:
        if payload.get("token") != self.token:
            return False, "invalid surface token"
        with self._click_cond:
            self._armed = (payload.get("matchId"), payload.get("decisionId"))
            self._click_cond.notify_all()
        return True, "action received by the surface"

    def submit_approval(self, payload: dict) -> tuple[bool, str]:
        """Record the operator's yes/no answer for the pending deployment."""
        if payload.get("token") != self.token:
            return False, "invalid surface token"
        if not isinstance(payload.get("approve"), bool):
            return False, "approve must be true or false"
        with self._click_cond:
            self._approval = {
                "matchId": payload.get("matchId"),
                "decisionId": payload.get("decisionId"),
                "approve": bool(payload.get("approve")),
                "at": float(payload.get("at") or time.time()),
            }
            self._click_cond.notify_all()
        return True, "approval recorded"

    def wait_for_approval(self, action, stop, timeout: float = APPROVAL_TIMEOUT_S) -> bool:
        """Block until the operator answers yes or no for this decision.

        Only a fresh yes for this exact match and decision id lets a click fly.
        A timeout, a stop request or a closed surface all read as "no".
        """
        deadline = time.monotonic() + timeout
        with self._click_cond:
            while not stop.is_set() and self.running:
                answer = self._approval
                if (answer is not None and
                        (answer["matchId"], answer["decisionId"]) ==
                        (action.match_id, action.decision_id)):
                    self._approval = None
                    return bool(answer["approve"])
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._click_cond.wait(min(0.05, remaining))
        return False

    def wait_until_armed(self, action, stop, timeout=0.75):
        deadline = time.monotonic() + timeout
        with self._click_cond:
            while not stop.is_set() and self.running:
                if self._armed == (action.match_id, action.decision_id):
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._click_cond.wait(min(0.05, remaining))
        return False

    def click_mark(self) -> int:
        with self._lock:
            return self.total_clicks

    def wait_for_clicks(self, mark: int, slot: int, tile: tuple[int, int],
                        timeout: float = 2.0, *, action=None, stop=None) -> tuple[bool, str, list[dict]]:
        deadline = time.monotonic() + timeout
        with self._click_cond:
            while True:
                new = [click for click in self.clicks if click["sequence"] > mark and (
                    action is None or (click["matchId"], click["decisionId"]) == (action.match_id, action.decision_id))][:2]
                if stop is not None and stop.is_set():
                    return False, "execution stopped before confirmation", new
                remaining = deadline - time.monotonic()
                if len(new) == 2 or remaining <= 0:
                    break
                self._click_cond.wait(min(0.05, remaining))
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
            self.hwnd = None
        if process is not None and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=1.0)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass

    def begin_match(self):
        with self._lock:
            self.clicks.clear()
            self.total_clicks = 0
            self._armed = None

    def snapshot(self):
        with self._lock:
            return {
                "running": self.running,
                "title": TITLE,
                "hwnd": self.hwnd,
                "focusReq": self.focus_req,
                "lastRegister": dict(self.last_register) if self.last_register else None,
                "lastError": self.last_error,
                "totalClicks": self.total_clicks,
                "clicks": list(self.clicks)[-8:],
            }


class GuiSimRunner:
    """One full local-simulator match with GUI-confirmed deployments."""

    def __init__(self, net, deck, opp_deck, device, seed, *, port: int,
                 max_ticks: int = REGULATION_TICKS, speed: float = 8.0,
                 confirm: bool = True, log=None):
        self.net = net
        self.deck = list(deck)
        self.opp_deck = list(opp_deck)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.port = int(port)
        self.max_ticks = int(max_ticks)
        self.speed = float(speed)
        # Ask the operator before every physical deployment by default.
        self.confirm = bool(confirm)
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
        atexit.register(self.close)

    # ------------------------------------------------------------- lifecycle
    def _idle(self, message):
        return {
            "status": "idle", "running": False, "message": message,
            "matchId": None, "runId": None, "startedAt": 0.0,
            "environment": "local-gui-surface",
            "targetWindow": TITLE,
            "tick": 0, "maxTicks": self.max_ticks,
            "regulationTicks": REGULATION_TICKS,
            "result": None, "players": None, "units": [], "decision": None,
            "pendingApproval": None, "confirmDeployments": self.confirm,
            "stats": {"decisions": 0, "deployments": 0, "rejected": 0,
                      "physicalInputEvents": 0, "confirmedDeployments": 0,
                      "simulatedActions": 0, "dryRunActions": 0,
                      "declinedDeployments": 0, "approvalsRequired": self.confirm,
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

    def configure(self, *, speed=None, dry_run=None, confirm=None) -> tuple[bool, str]:
        with self._lock:
            if dry_run is not None and not isinstance(dry_run, bool):
                return False, "dryRun must be true or false"
            if confirm is not None and not isinstance(confirm, bool):
                return False, "confirm must be true or false"
            if dry_run is not None and self.worker_active and dry_run != self.controller.dry_run:
                return False, "Stop the match before changing the input setting."
            if confirm is not None and self.worker_active and confirm != self.confirm:
                return False, "Stop the match before changing the approval setting."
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
            if confirm is not None:
                self.confirm = bool(confirm)
            self.state["speed"] = self.speed
            self.state["dryRun"] = self.controller.dry_run
            self.state["confirmDeployments"] = self.confirm
            self.state["stats"]["approvalsRequired"] = self.confirm
        return True, "execution configuration updated"

    @property
    def worker_active(self):
        with self._lock:
            return bool(self._run and self._run["thread"] and self._run["thread"].is_alive())

    def check_prerequisites(self, *, dry_run=None) -> tuple[bool, str]:
        """Verify model, surface script, and allow-listed target BEFORE opening Tk."""
        if self.net is None:
            return False, "checkpoint is not loaded"
        script = ROOT / "perception" / "tools" / "gui_surface.py"
        if not script.is_file():
            return False, f"test surface missing: {script}"
        backend = self.controller.backend
        allowed = getattr(backend, "allowed_titles", None)
        if allowed is not None and "*" not in allowed and TITLE not in allowed:
            return False, f"execution target {TITLE!r} is not allow-listed by {getattr(backend, 'name', 'backend')}"
        if not (self.controller.dry_run if dry_run is None else dry_run) and not foreground_window():
            return False, "Physical input requires an unlocked interactive Windows desktop. Relaunch play.ps1 from regular Windows PowerShell."
        return True, "execution prerequisites satisfied"

    def calibrate(self) -> tuple[bool, str]:
        ok, message = self.check_prerequisites()
        if not ok:
            return False, message
        opened_now = not self.surface.running
        ok, message = self.surface.open(self.port)
        if not ok and not self.surface.running:
            return False, message
        try:
            profile = calibrate_for_title(TITLE, arena=ARENA, cards=CARDS,
                                          source="gui-test-surface",
                                          hwnd=self.surface.hwnd)
            profile.pid = self.surface.process.pid
            save_calibration(profile)
            self.controller.set_calibration(profile)
            hwnd = profile.hwnd
            if hwnd:
                focus_window(hwnd)
            with self._lock:
                self.state["calibrated"] = True
                self.state["surface"] = self.surface.snapshot()
                self.state["execution"] = self.controller.snapshot()
            return True, "calibrated to the test surface"
        except Exception as exc:
            if opened_now:
                self.surface.close()
            with self._lock:
                self.state["surface"] = self.surface.snapshot()
                self.state["execution"] = self.controller.snapshot()
            return False, f"calibration failed: {exc}"

    def open_surface(self) -> tuple[bool, str]:
        ok, message = self.check_prerequisites()
        if not ok:
            return False, message
        ok, message = self.surface.open(self.port)
        if ok:
            ok_cal, cal_msg = self.calibrate()
            if not ok_cal:
                self.surface.close()
                ok, message = False, cal_msg
        with self._lock:
            self.state["surface"] = self.surface.snapshot()
            self.state["execution"] = self.controller.snapshot()
        return ok, message

    def close_surface(self):
        self.stop(close_surface=True)

    def close(self):
        try:
            self.stop("Shutdown", close_surface=True)
        except Exception:
            pass
        try:
            self.surface.close()
        except Exception:
            pass
        try:
            self.controller.close()
        except Exception:
            pass

    def start(self) -> tuple[bool, str]:
        ok, message = self.check_prerequisites()
        if not ok:
            return False, message
        with self._cond:
            if self._run and self._run["thread"].is_alive():
                return False, "GUI simulator match already active"
            self._decisions.clear()
            self.controller.reset_match()
            self.state = self._idle("Checking the local execution surface.")
            self.state["status"] = "starting"
        self.controller.reset_emergency()
        if self.controller.dry_run:
            self.surface.close()
            self.controller.set_calibration(ExecutionCalibration(TITLE, arena=ARENA, cards=CARDS))
        else:
            ok, message = self.calibrate()
            if not ok:
                self.surface.close()
                return self._start_failed(message)
            hwnd = self.controller.calibration.hwnd
            if not focus_window(hwnd):
                self.surface.request_focus()
                focus_deadline = time.time() + 1.5
                while time.time() < focus_deadline:
                    if focus_window(hwnd):
                        break
                    time.sleep(0.08)
                else:
                    self.surface.close()
                    return self._start_failed("Windows did not grant foreground access to the local test surface.")
        if self.controller.emergency_active:
            self.surface.close()
            return self._start_failed("Emergency stop cancelled the match startup.")
        self.surface.begin_match()
        with self._cond:
            self._counter += 1
            started_at = time.time()
            run = {"id": self._counter, "stop": threading.Event(),
                   "paused": False, "thread": None, "started_at": started_at,
                   "dry_run": self.controller.dry_run}
            self._tower_max = {}
            self._latencies.clear()
            self._execution_latencies.clear()
            self._decisions.clear()
            self.state = self._idle("Starting GUI-driven simulator match...")
            self.state.update(
                status="running", running=True, result=None,
                matchId=f"gui-{run['id']}", runId=f"gui-{run['id']}",
                startedAt=started_at)
            thread = threading.Thread(target=self._worker, args=(run,),
                                      name=f"gui-sim-{run['id']}", daemon=True)
            run["thread"] = thread
            self._run = run
            thread.start()
        self._log("execution", "GUI simulator match started; every deployment needs two clicks.", "system")
        return True, "GUI simulator started"

    def _start_failed(self, message):
        with self._cond:
            self.state.update(status="error", running=False, message=message)
        return False, message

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

    def stop(self, label="Stopped", *, close_surface: bool = False):
        with self._cond:
            run = self._run
            running = bool(run and run["thread"].is_alive())
            if running:
                run["stop"].set()
                self.controller.emergency_stop()
                self._cond.notify_all()
                thread = run["thread"]
            else:
                thread = None
        if thread is not None:
            thread.join(timeout=4.0)
            if thread.is_alive():
                return False, "GUI worker is still stopping."
        if close_surface:
            self.surface.close()
        if not running:
            with self._cond:
                self.state["surface"] = self.surface.snapshot()
                self.state["execution"] = self.controller.snapshot()
            return False, "no active GUI simulator match"
        with self._cond:
            if self.state.get("result") is None:
                self.state["result"] = label
            self.state.update(status="stopped", running=False,
                              message=f"{label}. No further actions will be sent.")
            self.state["surface"] = self.surface.snapshot()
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

    def _await_approval(self, run, request, env) -> bool:
        """Prompt the operator on the test surface; True only on an explicit yes."""
        with self._cond:
            self.state["pendingApproval"] = {
                "matchId": request.match_id,
                "decisionId": request.decision_id,
                "cardName": request.card_name,
                "slot": request.slot,
                "tile": list(request.tile or ()),
                "probability": request.probability,
                "elixir": round(float(env.get_elixir_for_team(0)), 2),
            }
            self.state["message"] = f"Waiting for approval: deploy {request.card_name}?"
            self._cond.notify_all()
        try:
            return self.surface.wait_for_approval(request, run["stop"])
        finally:
            with self._cond:
                self.state["pendingApproval"] = None
                self._cond.notify_all()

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
            decisions = deployments = rejected = waits = declined = 0
            physical_events = confirmed_deployments = dry_actions = 0
            dry_run = run.get("dry_run", self.controller.dry_run)
            done = False
            max_steps = math.ceil(self.max_ticks / SKIP) + 5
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
                if valid and not wait:
                    # The engine placement predicate covers the tile. A one-tick
                    # probe on its independent snapshot also checks slot cooldowns
                    # and the complete engine play conditions before any click.
                    probe = env.snapshot()
                    probe.step(slot, x, y, 1)
                    if probe.get_last_played_tick(0, card_id) == env.get_last_played_tick(0, card_id):
                        valid = False
                        reasons = ["engine rejected deployment in preflight"]
                decision_id = decisions + 1
                request = ActionRequest(
                    match_id=f"gui-{run['id']}", decision_id=decision_id,
                    slot=None if wait else slot, tile=None if wait else (x, y),
                    card_id=None if wait else card_id,
                    card_name="Wait" if wait else _card(card_id)["name"],
                    probability=probability, wait=wait, valid=valid,
                    validation=reasons, inference_ms=inference_ms,
                    source="gui-simulator", dry_run=dry_run)
                exec_started = time.perf_counter()
                mark = self.surface.click_mark()
                physical = valid and not wait and not dry_run
                approved = True
                approval_ms = 0.0
                if physical and self.confirm:
                    asked_at = time.perf_counter()
                    approved = self._await_approval(run, request, env)
                    approval_ms = (time.perf_counter() - asked_at) * 1000.0
                if physical and approved:
                    with self._cond:
                        self.state["pendingAction"] = {"matchId": request.match_id, "decisionId": decision_id}
                    armed = self.surface.wait_until_armed(request, run["stop"])
                else:
                    armed = True
                # The engine is frozen while the prompt is up, so the wait does not
                # age the observation; only the decision and dispatch time do.
                request.capture_age_ms = (time.perf_counter() - started) * 1000.0 - approval_ms
                if physical and not approved:
                    receipt = ActionReceipt(request, False, "operator declined this deployment",
                                            dry_run=dry_run)
                elif armed and not run["stop"].is_set():
                    receipt = self.controller.submit(request)
                else:
                    receipt = ActionReceipt(request, False, "local GUI did not acknowledge the current action", dry_run=dry_run)
                click_result = []
                clicks_received = False
                physical_events += receipt.input_events
                if receipt.ok and physical:
                    clicks_received, message, click_result = self.surface.wait_for_clicks(
                        mark, slot, (int(round(x)), int(round(y))), timeout=1.0,
                        action=request, stop=run["stop"])
                    receipt.ok = clicks_received
                    receipt.reason = "" if clicks_received else message
                    receipt.confirmation = message
                with self._cond:
                    self.state.pop("pendingAction", None)
                # Prompt time is not execution latency, and a declined play sends
                # no input at all.
                execution_ms = ((time.perf_counter() - exec_started) * 1000.0
                                if physical and approved else None)
                accepted = False
                elixir_before = float(env.get_elixir_for_team(0))
                if run["stop"].is_set() or self.controller.emergency_active:
                    run["stop"].set()
                elif wait:
                    result = env.step(slot, x, y, SKIP)
                    waits += 1
                    done = bool(result.done)
                elif not approved:
                    # A veto skips this deployment: the clock advances, the match
                    # keeps running and no click is ever sent.
                    result = env.step(len(hand), 0.0, 0.0, SKIP)
                    declined += 1
                    done = bool(result.done)
                elif not valid:
                    # Step the engine cleanly as a no-op wait so invalid policy
                    # actions advance simulation ticks instead of exhausting budget.
                    result = env.step(len(hand), 0.0, 0.0, SKIP)
                    rejected += 1
                    done = bool(result.done)
                elif not receipt.ok:
                    rejected += 1
                    stopped_by_emergency = bool(self.controller.emergency_active)
                    with self._cond:
                        self.state.update(
                            status="stopped" if stopped_by_emergency else "error",
                            running=False,
                            message=(
                                "Emergency stop. No further actions will be sent."
                                if stopped_by_emergency
                                else f"Execution stopped: {receipt.reason}"))
                    run["stop"].set()
                else:
                    previous = env.get_last_played_tick(0, card_id)
                    result = env.step(slot, x, y, SKIP)
                    accepted = env.get_last_played_tick(0, card_id) != previous
                    if dry_run:
                        dry_actions += 1
                    if accepted:
                        deployments += 1
                        if clicks_received:
                            confirmed_deployments += 1
                            receipt.confirmed = True
                            receipt.confirmation = "Tk received both clicks and the engine accepted the deployment"
                    else:
                        rejected += 1
                        receipt.reason = "engine rejected the deployment"
                        receipt.ok = False
                    done = bool(result.done)
                if not run["stop"].is_set():
                    # Always advance the observation, including after a wait;
                    # reusing the previous board would feed the recurrent
                    # policy stale state.
                    obs = env.get_observation_for_team(0)
                hidden = hidden_next
                decisions += 1
                self._latencies.append(inference_ms)
                if execution_ms is not None:
                    self._execution_latencies.append(execution_ms)
                total_ms = (time.perf_counter() - started) * 1000.0
                decision = {
                    "id": decision_id,
                    "matchId": f"gui-{run['id']}",
                    "frameId": int(env.get_current_tick()),
                    "tick": int(env.get_current_tick()),
                    "at": time.strftime("%H:%M:%S"),
                    "observationTimestamp": round(time.time(), 3),
                    "slot": None if wait else slot,
                    "cardId": None if wait else card_id,
                    "cardName": "Wait" if wait else _card(card_id)["name"],
                    "x": x, "y": y,
                    "tile": None if wait else [round(x, 2), round(y, 2)],
                    "probability": round(probability, 5),
                    "valid": valid, "validation": reasons,
                    "wait": wait,
                    "approvalRequired": bool(physical and self.confirm),
                    "declined": bool(physical and not approved),
                    "accepted": accepted,
                    "confirmed": bool(accepted and clicks_received),
                    "elixirBefore": round(elixir_before, 3),
                    "elixirAfter": round(float(env.get_elixir_for_team(0)), 3),
                    "inferenceMs": round(inference_ms, 3),
                    "executionMs": round(execution_ms, 3) if execution_ms is not None else None,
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
                    "declinedDeployments": declined,
                    "approvalsRequired": self.confirm,
                    "successfulActions": confirmed_deployments,
                    "physicalInputEvents": physical_events,
                    "confirmedDeployments": confirmed_deployments,
                    "simulatedActions": deployments if dry_run else 0,
                    "dryRunActions": dry_actions,
                    "rejectedActions": rejected,
                    "lastLatencyMs": round(inference_ms, 3),
                    "medianLatencyMs": round(float(statistics.median(self._latencies)), 3),
                    "visionLatencyMs": None,
                    "executionLatencyMs": round(statistics.median(self._execution_latencies), 3)
                    if self._execution_latencies else None,
                    "lastExecutionMs": round(execution_ms, 3) if execution_ms is not None else None,
                    "endToEndMs": round(total_ms, 3),
                }
                result_name = _result_name(env) if done else None
                with self._cond:
                    if not wait:
                        self.state["lastDeploymentAttempt"] = decision
                    if not run["stop"].is_set():
                        self.state.update(
                            tick=int(env.get_current_tick()),
                            players=_players(env, self._tower_max), units=_units(env),
                            decision=decision, stats=stats, result=result_name,
                            status="finished" if done else "running",
                            running=not done,
                            message=("Match finished: " + result_name) if done
                            else ("Running in dry run. Deployments are simulated." if dry_run
                                  else "Running through the local Tk surface."))
                    else:
                        self.state.update(
                            tick=int(env.get_current_tick()),
                            players=_players(env, self._tower_max), units=_units(env),
                            decision=decision, stats=stats)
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
        finally:
            self.surface.close()
