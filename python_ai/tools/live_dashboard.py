"""Interactive local-simulator dashboard for the trained policy.

Serves a browser UI and a small JSON API. The match runs in a worker thread
using exactly the decision path of `demo_match.py`: the epoch-250 checkpoint,
`policy_head` + `greedy_from_logits`, the C++ simulator and its
HeuristicOpponent. Nothing here picks a card or a placement by hand.

The browser can start, pause, resume, stop, restart and change the playback
speed. The LSTM hidden state lives for one match and is reset to zeros for
every new match.

    python_ai/venv/Scripts/python.exe python_ai/tools/live_dashboard.py --open

Then open http://127.0.0.1:8770/ (the launcher does this) and click Start AI.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "python_ai"))
sys.path.insert(0, os.path.join(ROOT, "perception"))

import python_ai  # noqa: E402,F401

import clash_royale_env  # noqa: E402
from python_ai.deck import SHIPPED_DECK  # noqa: E402
from python_ai.eval.match_outcome import score_from_towers  # noqa: E402
from python_ai.models.policy_io import LSTM_HIDDEN, load_net  # noqa: E402
from python_ai.search.search import greedy_from_logits, policy_head  # noqa: E402
from python_ai.tools.demo_match import (  # noqa: E402
    SKIP,
    card_name,
    checkpoint_meta,
    resolve_opponent,
)
from live.vision_stream import (  # noqa: E402
    VisionSession,
    current_desktop_name,
    discover_recordings,
    discover_windows,
)
from live.gui_sim import GuiSimRunner  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
TICKS_PER_SECOND = 10.0          # 1,800 ticks == a 180 s regulation match
REGULATION_TICKS = 1800
BASE_DECISION_SECONDS = 1.0      # one decision advances 10 ticks == 1 s
RESULT_NAMES = {1.0: "Blue wins", 0.5: "Draw", 0.0: "Red wins"}
DEFAULT_CHECKPOINT = os.path.join(ROOT, "submission", "checkpoints", "epoch_250.pt")
DEFAULT_PAGE = os.path.join(ROOT, "web", "live_dashboard.html")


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


class _Run:
    """One match: its control flags and worker thread."""

    def __init__(self, run_id):
        self.id = run_id
        self.stop = threading.Event()
        self.paused = False
        self.thread = None


class LiveSession:
    def __init__(self, checkpoint, opp_deck="mirror", seed=7, max_ticks=3600,
                 device="cpu", interval=BASE_DECISION_SECONDS):
        self.checkpoint = os.path.abspath(checkpoint)
        self.opp_deck = opp_deck
        self.seed = int(seed)
        self.max_ticks = int(max_ticks)
        self.device = torch.device(device)
        self.interval = float(interval)
        self.speed = 1.0
        self._tower_max = {}
        self._cond = threading.Condition(threading.RLock())
        self._transition_lock = threading.RLock()
        self._run = None
        self._run_counter = 0
        self._session_seq = 0
        self._active_session_id = "idle-0"
        self._requested_mode = "simulator"
        self._transitioning = False
        self._latencies = []
        self._stop_snapshot = None
        self.meta = checkpoint_meta(self.checkpoint)
        self.opp_name, self.opp_deck_ids, self.opp_archetype = resolve_opponent(opp_deck)
        self.agent_deck = [_card(c) for c in SHIPPED_DECK]
        self.opp_deck_cards = [_card(c) for c in self.opp_deck_ids]
        self.net = None
        self.load_error = None
        try:
            if device == "cpu":
                torch.set_num_threads(1)
            self.net = load_net(self.checkpoint, self.device)
        except Exception as exc:  # surfaced in the UI, not fatal to the server
            self.load_error = f"{type(exc).__name__}: {exc}"
        self.vision = VisionSession(self.net, str(self.device),
                                    os.path.basename(self.checkpoint))
        self.http_port = 8770
        self.gui = GuiSimRunner(
            self.net, SHIPPED_DECK, self.opp_deck_ids, str(self.device), self.seed,
            port=self.http_port, max_ticks=min(self.max_ticks, REGULATION_TICKS),
            speed=8.0, log=self._execution_log)
        self.state = self._idle_state(
            "Ready. Click Start AI to play a match." if self.net is not None
            else f"Checkpoint failed to load: {self.load_error}")

    # -- payloads ---------------------------------------------------------
    def _setup(self):
        return {
            "checkpoint": os.path.basename(self.checkpoint),
            "checkpoint_path": self.checkpoint,
            "epoch": self.meta.get("epoch"),
            "updates": self.meta.get("updates_completed"),
            "episodes": self.meta.get("episodes_completed"),
            "opponent": self.opp_name,
            "opponent_archetype": self.opp_archetype,
            "agent_deck": self.agent_deck,
            "opponent_deck": self.opp_deck_cards,
            "seed": self.seed,
            "device": str(self.device),
            "parameters": 1899992,
            "observation_size": 13977,
        }

    def _idle_state(self, message):
        return {
            "status": "idle" if self.net is not None else "error",
            "message": message,
            "runId": self._run_counter,
            "matchId": f"sim-{self._run_counter}" if self._run_counter else None,
            "startedAt": 0.0,
            "environment": "local-simulator",
            "targetWindow": "dashboard-canvas",
            "tick": 0,
            "maxTicks": self.max_ticks,
            "regulationTicks": REGULATION_TICKS,
            "result": None,
            "setup": self._setup(),
            "players": None,
            "units": [],
            "decision": None,
            "stats": {"decisions": 0, "deployments": 0, "rejected": 0,
                      "waits": 0, "lastLatencyMs": None,
                      "medianLatencyMs": None},
            "speed": self.speed,
        }

    def _players(self, env):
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
                        self._tower_max[(team, slot)] = max_hp
                    else:
                        # The engine reports -1 for a destroyed tower; keep the
                        # maximum captured while it was standing.
                        max_hp = self._tower_max.get((team, slot), 0.0)
                    towers.append({"slot": slot, "name": name, "x": x, "y": y,
                                   "hp": hp, "maxHp": max_hp})
                except Exception:
                    towers.append({"slot": slot, "name": name, "x": x, "y": y,
                                   "hp": 0.0,
                                   "maxHp": self._tower_max.get((team, slot), 0.0)})
            out.append({
                "team": team,
                "hand": [_card(c) for c in env.get_hand_for_team(team)],
                "elixir": float(env.get_elixir_for_team(team)),
                "towers": towers,
            })
        return out

    def _units(self, env):
        units = []
        for unit in env.get_units():
            if getattr(unit, "tower", False):
                continue  # towers are drawn from players[].towers
            units.append({"id": int(unit.id), "name": str(unit.name),
                          "team": int(unit.team), "x": float(unit.x),
                          "y": float(unit.y), "hp": float(unit.hp),
                          "building": bool(getattr(unit, "building", False)),
                          "spell": bool(getattr(unit, "spell", False))})
        return units

    def _publish(self, **fields):
        with self._cond:
            self.state = dict(self.state, **fields)

    # -- controls ---------------------------------------------------------
    def _execution_log(self, channel, text, kind="system"):
        try:
            self.vision._comment(channel, text, kind)
        except Exception:
            pass

    def _next_session(self, prefix: str) -> str:
        with self._transition_lock:
            self._session_seq += 1
            self._active_session_id = f"{prefix}-{self._session_seq}"
            return self._active_session_id

    def _stop_conflicting_workers(self, target_mode: str):
        if target_mode != "simulator":
            if not self._terminate("Mode changed", wait=True):
                return False, "Simulator is still stopping. Try again when it has stopped."
        if target_mode != "observation":
            ok, message = self.vision.stop()
            if not ok:
                return ok, message
        if target_mode != "gui_execution":
            _, message = self.gui.stop("Mode changed", close_surface=True)
            if self.gui.worker_active:
                return False, message
        return True, "ready"

    def _session_payload(self, sim_snap, vision_snap, gui_snap):
        v_status = vision_snap.get("status", "idle")
        g_running = bool(gui_snap.get("running")) or gui_snap.get("status") == "paused"
        s_running = sim_snap.get("status") in ("running", "paused")
        if self._requested_mode == "observation" and v_status in ("connecting", "live", "replay", "stopping"):
            active_mode = "observation"
            session_id = vision_snap.get("sessionId") or self._active_session_id
        elif g_running:
            active_mode = "gui_execution"
            session_id = gui_snap.get("matchId") or self._active_session_id
        elif s_running:
            active_mode = "simulator"
            session_id = sim_snap.get("matchId") or self._active_session_id
        else:
            active_mode = "idle"
            session_id = self._active_session_id

        v_video = vision_snap.get("video") or {}
        v_cap = vision_snap.get("capture") or {}
        v_det = vision_snap.get("detection") or {}
        v_pol = vision_snap.get("policy") or {}
        gui_selected = self._requested_mode == "gui_execution"
        g_stats = (gui_snap.get("stats") or {}) if gui_selected else {}
        s_stats = sim_snap.get("stats") or {}
        if self._requested_mode == "observation":
            inf_mode = "shadow" if active_mode == "observation" else "idle"
            inf_decisions = v_pol.get("decisions", 0)
            inf_lat = v_pol.get("medianLatencyMs")
        elif self._requested_mode == "gui_execution":
            inf_mode = "autonomous" if g_running else "idle"
            inf_decisions = g_stats.get("decisions", 0)
            inf_lat = g_stats.get("medianLatencyMs")
        else:
            inf_mode = "autonomous" if s_running else "idle"
            inf_decisions = s_stats.get("decisions", 0)
            inf_lat = s_stats.get("medianLatencyMs")

        return {
            "sessionId": session_id,
            "revision": self._session_seq,
            "activeMode": active_mode,
            "selectedMode": self._requested_mode,
            "viewingMode": "observation" if self._requested_mode == "observation" else "simulator",
            "transitioning": self._transitioning,
            "authorizedExternal": False,
            "modelAvailable": self.net is not None,
            "match": {"id": gui_snap.get("matchId") if self._requested_mode == "gui_execution" else
                      vision_snap.get("matchId") if self._requested_mode == "observation" else sim_snap.get("matchId"),
                      "status": gui_snap.get("status") if self._requested_mode == "gui_execution" else
                      v_status if self._requested_mode == "observation" else sim_snap.get("status"),
                      "inBattle": vision_snap.get("inMatch") if self._requested_mode == "observation" else g_running or s_running},
            "capture": {
                "status": v_status,
                "sessionId": vision_snap.get("sessionId"),
                "kind": (vision_snap.get("config") or {}).get("kind"),
                "source": v_cap.get("source"),
                "fps": v_cap.get("fps", 0.0),
                "streamFps": v_video.get("fps", 0.0),
                "frameAgeMs": v_cap.get("frameAgeMs"),
                "frames": v_video.get("frames", 0),
                "dropped": v_video.get("dropped", 0),
                "videoAvailable": bool(v_video.get("available")),
                "seq": v_video.get("seq", 0),
                "stalled": bool(v_video.get("stalled")),
                "black": bool(v_video.get("black")),
            },
            "perception": {
                "status": v_det.get("status", "idle"),
                "error": v_det.get("error"),
                "sessionId": vision_snap.get("sessionId"),
                "backend": v_det.get("backend"),
                "latencyMs": v_det.get("latencyMs"),
            },
            "inference": {
                "mode": inf_mode,
                "checkpoint": os.path.basename(self.checkpoint),
                "epoch": self.meta.get("epoch"),
                "parameters": 1899992,
                "decisions": inf_decisions,
                "medianLatencyMs": inf_lat,
                "visionLatencyMs": v_det.get("latencyMs") if active_mode == "observation" else None,
            },
            "execution": {
                "status": gui_snap.get("status", "idle") if gui_selected else "idle",
                "running": gui_selected and bool(gui_snap.get("running")),
                "dryRun": bool(gui_snap.get("dryRun", True)),
                "confirmDeployments": bool(gui_snap.get("confirmDeployments", True)),
                "pendingApproval": gui_snap.get("pendingApproval"),
                "declinedDeployments": g_stats.get("declinedDeployments", 0),
                "allowed": self.net is not None and self._requested_mode != "observation",
                "authorizedExternal": False,
                "targetWindow": gui_snap.get("targetWindow"),
                "surfaceRunning": bool((gui_snap.get("surface") or {}).get("running")),
                "calibrated": bool(gui_snap.get("calibrated")),
                "successfulActions": g_stats.get("successfulActions", 0),
                "rejectedActions": g_stats.get("rejectedActions", 0),
                "waits": g_stats.get("waits", 0),
                "lastResult": (gui_snap.get("lastDeploymentAttempt") or {}).get("execution") if gui_selected else None,
                "physicalInputEvents": g_stats.get("physicalInputEvents", 0),
                "confirmedDeployments": g_stats.get("confirmedDeployments", 0),
            },
        }

    def snapshot(self):
        with self._cond:
            snapshot = dict(self.state)
        vision_snap = self.vision.snapshot()
        snapshot["vision"] = vision_snap
        try:
            gui_snap = self.gui.snapshot()
        except Exception as exc:                            # noqa: BLE001
            gui_snap = {"status": "error", "message": f"execution unavailable: {exc}"}
        snapshot["execution"] = gui_snap
        snapshot["session"] = self._session_payload(snapshot, vision_snap, gui_snap)
        if snapshot["session"]["selectedMode"] != "simulator":
            snapshot = {**snapshot, **self._idle_state(""), "session": snapshot["session"]}
        return snapshot

    def gui_surface_snapshot(self):
        return self.gui.snapshot()

    def command(self, name, speed=None, options=None):
        name = (name or "").lower()
        if name in ("emergency", "gui_emergency"):
            self.gui.controller.emergency_stop()
        with self._transition_lock:
            return self._command(name, speed, options or {})

    def _transition(self, mode, action):
        self._transitioning = True
        try:
            ok, message = self._stop_conflicting_workers(mode)
            if not ok:
                return ok, message
            self._requested_mode = mode
            self._next_session(mode)
            return action()
        finally:
            self._transitioning = False

    def _command(self, name, speed, options):
        if name == "select_mode":
            mode = options.get("mode")
            if mode not in ("simulator", "observation"):
                return False, "Unknown viewing mode."
            if mode == self._requested_mode or (mode == "simulator" and self._requested_mode == "gui_execution"):
                return True, "view already selected"
            def select():
                if mode == "simulator":
                    with self._cond:
                        self.state = self._idle_state("Ready. Click Start AI to play a match.")
                return True, "view selected"
            return self._transition(mode, select)
        if name == "vision_config":
            return True, self.vision.set_config(options)
        if name in ("gui_start", "autonomous_start", "gui_restart"):
            if self.gui.net is None:
                return False, self.load_error or "checkpoint not loaded"
            if self.gui.worker_active and name != "gui_restart":
                return False, "GUI simulator match already active"
            ok, message = self.gui.check_prerequisites(dry_run=options.get("dryRun"))
            if not ok:
                return ok, message
            def start_gui():
                if name == "gui_restart":
                    self.gui.stop("Restarting", close_surface=True)
                ok, message = self.gui.configure(speed=options.get("speed"),
                                                 dry_run=options.get("dryRun"),
                                                 confirm=options.get("confirm"))
                if not ok:
                    return ok, message
                with self._cond:
                    self.state = self._idle_state("Local GUI match selected.")
                return self.gui.start()
            return self._transition("gui_execution", start_gui)
        if name in ("gui_pause", "gui_resume", "gui_stop", "gui_emergency"):
            if name == "gui_pause":
                return self.gui.pause()
            if name == "gui_resume":
                return self.gui.resume()
            if name == "gui_emergency":
                return self.gui.emergency()
            return self.gui.stop("Stopped", close_surface=True)
        if name == "gui_config":
            options = options or {}
            return self.gui.configure(speed=options.get("speed"),
                                     dry_run=options.get("dryRun"),
                                     confirm=options.get("confirm"))
        if name in ("surface_open", "gui_surface_open"):
            if self._requested_mode == "observation":
                return False, "Select Live Simulator to open the local test surface."
            return self.gui.open_surface()
        if name in ("surface_close", "gui_surface_close"):
            self.gui.close_surface()
            return True, "test surface closed"
        if name in ("execution_calibrate", "gui_calibrate"):
            if self._requested_mode == "observation":
                return False, "Select Live Simulator to calibrate the local test surface."
            return self.gui.calibrate()
        if name == "vision_start":
            if self.vision.snapshot().get("status") in ("connecting", "live", "replay"):
                return False, "Disconnect the current capture before changing its source."
            return self._transition("observation", lambda: self.vision.start(options))
        if name == "vision_stop":
            return self.vision.stop()
        if name == "speed":
            try:
                value = float(speed)
            except (TypeError, ValueError):
                return False, "speed must be 1, 2 or 4"
            if value not in (1.0, 2.0, 4.0):
                return False, "speed must be 1, 2 or 4"
            with self._cond:
                self.speed = value
                self._publish(speed=value, message=f"Playback speed {value:g}x")
            return True, f"speed {value:g}x"
        if self.net is None:
            return False, self.load_error or "checkpoint not loaded"

        if name in ("start", "restart", "new"):
            def start_simulator():
                if name != "start" and not self._terminate("Restarting", wait=True):
                    return False, "Simulator is still stopping."
                return self._launch(restarting=name != "start")
            return self._transition("simulator", start_simulator)
        if name == "pause":
            with self._cond:
                if not (self._run and self._run.thread and self._run.thread.is_alive()):
                    return False, "no active match"
                self._run.paused = True
                self._publish(status="paused", message="Paused at the last decision.")
            return True, "paused"
        if name == "resume":
            with self._cond:
                if not (self._run and self._run.thread and self._run.thread.is_alive()):
                    return False, "no active match"
                self._run.paused = False
                self._cond.notify_all()
                self._publish(status="running", message="Running.")
            return True, "resumed"
        if name in ("stop", "emergency"):
            label = "Stopped" if name == "stop" else "Emergency stop"
            if name == "emergency":
                self.gui.stop(label, close_surface=True)
            self._terminate(label, wait=True)
            return True, "stopped"
        if name == "execution_reset":
            self.gui.controller.reset_emergency()
            return True, "execution emergency latch cleared"
        return False, f"unknown command {name!r}"

    def _launch(self, restarting):
        with self._cond:
            if self._run and self._run.thread and self._run.thread.is_alive():
                return False, "a match is already active"
            self._run_counter += 1
            run = _Run(self._run_counter)
            self._run = run
            self._latencies = []
            self.state = self._idle_state(
                "Restarting a fresh match..." if restarting else "Match starting...")
            self.state.update(
                status="running", runId=run.id,
                matchId=f"sim-{run.id}", startedAt=time.time())
            thread = threading.Thread(target=self._worker, args=(run,),
                                      name=f"live-match-{run.id}", daemon=True)
            run.thread = thread
            thread.start()
        return True, "started"

    def _terminate(self, label, wait):
        with self._cond:
            run = self._run
            if not (run and run.thread and run.thread.is_alive()):
                return True
            run.stop.set()
            self._cond.notify_all()
            thread = run.thread
        if wait:
            thread.join(timeout=5.0)
            return not thread.is_alive()
        else:
            with self._cond:
                self._publish(status="stopped", message=f"{label}. Match halted.")
                if self.state.get("result") is None:
                    self.state["result"] = label

    # -- worker -----------------------------------------------------------
    def _worker(self, run):
        env = None
        try:
            env = CE(list(SHIPPED_DECK), list(self.opp_deck_ids), self.max_ticks)
            env.seed(self.seed)
            env.reset()
            obs = env.get_observation_for_team(0)
            # Fresh recurrent state for this match only.
            hidden = (torch.zeros(1, LSTM_HIDDEN, device=self.device),
                      torch.zeros(1, LSTM_HIDDEN, device=self.device))
            decisions = deployments = rejected = waits = 0
            done = False
            max_steps = math.ceil(self.max_ticks / SKIP)

            with self._cond:
                self.state.update(
                    status="running", message="Running. The network picks every card.",
                    tick=int(env.get_current_tick()), result=None,
                    players=self._players(env), units=self._units(env),
                    decision=None)
                self.state["stats"] = {"decisions": 0, "deployments": 0,
                                       "rejected": 0, "waits": 0,
                                       "lastLatencyMs": None,
                                       "medianLatencyMs": None}

            while not done and decisions < max_steps:
                with self._cond:
                    while not run.stop.is_set() and run.paused:
                        self._cond.wait(0.1)
                    if run.stop.is_set():
                        break
                    speed = self.speed
                step_started = time.perf_counter()

                obs_t = torch.tensor(np.asarray(obs, dtype=np.float32),
                                     device=self.device).unsqueeze(0)
                card_logits, card_embeds, spatial_map, value, hidden_next = policy_head(
                    self.net, obs_t, hidden)
                action = greedy_from_logits(self.net, obs_t, card_logits, card_embeds,
                                            spatial_map, hidden_next)
                inference_ms = (time.perf_counter() - step_started) * 1000.0

                hand = list(env.get_hand())
                index = int(action[0])
                card_id = int(hand[index]) if index < len(hand) else -1
                x, y = float(action[1]), float(action[2])
                wait = card_id == -1
                reason = ""
                if not wait:
                    info = _card(card_id)
                    if env.get_elixir_for_team(0) + 1e-6 < info["cost"]:
                        reason = "insufficient elixir"
                    elif not env.is_valid_placement(card_id, x, y, 0):
                        reason = "illegal placement"

                probs = torch.softmax(card_logits[0], dim=-1).detach().cpu().numpy()
                policy = []
                for slot, cid in enumerate(hand):
                    policy.append({
                        "slot": slot, "name": card_name(cid),
                        "cost": _card(cid)["cost"],
                        "probability": round(float(probs[slot]), 5),
                        "chosen": slot == index,
                    })
                policy.append({"slot": len(hand), "name": "Wait", "cost": 0,
                               "probability": round(float(probs[len(hand)]), 5),
                               "chosen": wait})

                previous = (env.get_last_played_tick(0, card_id)
                            if card_id != -1 else None)
                result = env.step(index, x, y, SKIP)
                accepted = (card_id != -1 and
                            env.get_last_played_tick(0, card_id) != previous)
                if wait:
                    waits += 1
                elif accepted:
                    deployments += 1
                else:
                    rejected += 1
                decisions += 1
                hidden = hidden_next
                obs = result.observation
                done = bool(result.done)
                self._latencies.append(inference_ms)
                latency = statistics.median(self._latencies[-50:])

                tick_now = int(env.get_current_tick())
                decision = {
                    "id": decisions,
                    "matchId": f"sim-{run.id}",
                    "frameId": tick_now,
                    "observationTimestamp": round(time.time(), 3),
                    "at": time.strftime("%H:%M:%S"),
                    "tick": tick_now,
                    "cardId": card_id,
                    "cardName": "Wait" if wait else card_name(card_id),
                    "x": x, "y": y, "slot": index,
                    "tile": None if wait else [round(x, 2), round(y, 2)],
                    "probability": round(float(probs[index]), 5) if index < len(probs) else 0.0,
                    "accepted": accepted,
                    "reason": "" if accepted or wait else (reason or "engine rejected"),
                    "wait": wait,
                    "stateValue": round(float(value.item()), 4),
                    "inferenceMs": round(inference_ms, 3),
                    "policy": policy,
                    "hand": [_card(c) for c in hand],
                }
                stats = {
                    "decisions": decisions, "deployments": deployments,
                    "rejected": rejected, "waits": waits,
                    "lastLatencyMs": round(inference_ms, 3),
                    "medianLatencyMs": round(float(latency), 3),
                }
                result_name = _result_name(env) if done else None
                with self._cond:
                    self.state.update(
                        tick=int(env.get_current_tick()),
                        players=self._players(env),
                        units=self._units(env),
                        decision=decision,
                        stats=stats,
                        result=result_name,
                        status="finished" if done else "running",
                        message=("Match finished: " + result_name) if done
                        else "Running. The network picks every card.",
                    )

                if done:
                    break
                # Pace in short slices so pause/stop react quickly.
                budget = max(0.0, self.interval / speed -
                             (time.perf_counter() - step_started))
                until = time.perf_counter() + budget
                while time.perf_counter() < until:
                    if run.stop.is_set():
                        break
                    with self._cond:
                        paused = run.paused
                    if paused:
                        break
                    time.sleep(max(0.0, min(0.03, until - time.perf_counter())))

            if run.stop.is_set():
                with self._cond:
                    self.state.update(status="stopped",
                                      message="Stopped. Press Start AI to play again.",
                                      result=self.state.get("result") or "Stopped")
            elif not done:
                with self._cond:
                    self.state.update(status="error",
                                      message="Decision budget exhausted before a terminal state.")
        except Exception as exc:
            traceback.print_exc()
            with self._cond:
                self.state.update(status="error",
                                  message=f"{type(exc).__name__}: {exc}")
        finally:
            with self._cond:
                if run.stop.is_set() and self.state.get("status") == "running":
                    self.state.update(status="stopped",
                                      message="Stopped. Press Start AI to play again.",
                                      result="Stopped")

    def close(self):
        try:
            self._terminate("Shutdown", wait=True)
        except Exception:
            pass
        try:
            self.vision.stop()
        except Exception:
            pass
        try:
            self.gui.close()
        except Exception:
            pass


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "RoyaleDashboard/1.0"

    def log_message(self, fmt, *args):  # quieter than the default access log
        return

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _jpeg(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _stream(self):
        """MJPEG: raw gameplay pixels pushed cleanly independent of detector latency."""
        vision = self.server.session.vision
        requested = parse_qs(urlsplit(self.path).query).get("session", [None])[0]
        current_id, status = vision.stream_state()
        session_id = requested or current_id
        if session_id != current_id or status not in ("connecting", "live", "replay"):
            self._json({"error": "capture session is unavailable"}, 404)
            return
        boundary = b"elixirmindframe"
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=" + boundary.decode())
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last_seq = None
        last_sent_at = 0.0
        self.connection.settimeout(3.0)
        try:
            while True:
                frame, seq = vision.wait_jpeg(last_seq, timeout=0.5, session_id=session_id)
                if frame is None:
                    current_id, status = vision.stream_state()
                    if current_id != session_id or status not in ("connecting", "live", "replay"):
                        break
                    continue
                now = time.perf_counter()
                if seq != last_seq or (now - last_sent_at) >= 1.0:
                    self.wfile.write(b"--" + boundary + b"\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n")
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last_seq = seq
                    last_sent_at = now
                if vision.stream_state()[1] == "replay_end":
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        finally:
            self.close_connection = True

    def _html(self, path):
        try:
            body = Path(path).read_bytes()
        except OSError as exc:
            self._json({"error": str(exc)}, 500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route in ("/", "/index.html", "/live_dashboard.html"):
            self._html(self.server.page_path)
        elif route == "/api/state":
            self._json(self.server.session.snapshot())
        elif route == "/api/health":
            self._json({"ok": True, "application": "elixirmind-live",
                        "checkpoint": os.path.basename(self.server.session.checkpoint)})
        elif route == "/api/video.jpg":
            vision = self.server.session.vision
            requested = parse_qs(urlsplit(self.path).query).get("session", [None])[0]
            frame = vision.jpeg() if not requested or vision.stream_state()[0] == requested else None
            if frame is None:
                self._json({"error": "no frame captured yet"}, 404)
            else:
                self._jpeg(frame)
        elif route == "/api/stream.mjpg":
            self._stream()
        elif route == "/api/windows":
            windows = discover_windows()
            desktop = current_desktop_name()
            warning = ""
            if not windows and desktop.lower() not in ("", "default", "unknown"):
                warning = (
                    f"Server is running on isolated desktop '{desktop}', not 'Default'. "
                    "Launch .\\play.ps1 from your regular desktop PowerShell to "
                    "discover and capture Clash Royale."
                )
            self._json({"windows": windows, "desktop": desktop, "warning": warning})
        elif route == "/api/recordings":
            self._json({"recordings": discover_recordings()})
        elif route == "/api/execution":
            self._json(self.server.session.gui.snapshot())
        elif route == "/api/execution/preview":
            self._json(self._execution_preview())
        elif route == "/api/gui_surface/state":
            self._json(self.server.session.gui_surface_snapshot())
        elif route == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json({"error": "not found"}, 404)

    def _execution_preview(self):
        from urllib.parse import parse_qs
        query = parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
        try:
            slot = int(query.get("slot", ["0"])[0])
            x = float(query.get("x", ["9"])[0])
            y = float(query.get("y", ["10"])[0])
        except ValueError:
            return {"error": "slot, x and y must be numeric"}
        cal = self.server.session.gui.controller.calibration
        if cal is None:
            return {"calibrated": False, "error": "no calibration"}
        from live.execution import client_rect
        rect = client_rect(cal.hwnd) if cal.hwnd else None
        return {"calibrated": True, "title": cal.title, "clientRect": rect,
                "card": list(cal.card_to_screen(slot, rect)),
                "target": list(cal.tile_to_screen(x, y, rect)),
                "dryRun": self.server.session.gui.controller.dry_run}

    def do_POST(self):
        route = self.path.split("?", 1)[0]
        origin = self.headers.get("Origin")
        if (self.headers.get_content_type() != "application/json" or
                origin is not None and origin != f"http://127.0.0.1:{self.server.server_port}"):
            self._json({"ok": False, "message": "Use the local dashboard URL for commands."}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 65_536:
                raise ValueError("invalid command length")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, json.JSONDecodeError):
            self._json({"ok": False, "error": "invalid JSON body"}, 400)
            return
        if route == "/api/gui_surface/register":
            ok, message = self.server.session.gui.surface.register(payload)
            self._json({"ok": ok, "message": message}, status=200 if ok else 403)
            return
        if route == "/api/gui_surface/click":
            ok, message = self.server.session.gui.surface.accept_click(payload)
            self._json({"ok": ok, "message": message}, status=200 if ok else 403)
            return
        if route == "/api/gui_surface/armed":
            ok, message = self.server.session.gui.surface.acknowledge_action(payload)
            self._json({"ok": ok, "message": message}, status=200 if ok else 403)
            return
        if route == "/api/gui_surface/approval":
            ok, message = self.server.session.gui.surface.submit_approval(payload)
            self._json({"ok": ok, "message": message}, status=200 if ok else 403)
            return
        if route == "/api/gui_surface/close":
            # Keep the handle until the child exits so a replacement cannot overlap it.
            self._json({"ok": True})
            return
        if route != "/api/command":
            self._json({"error": "not found"}, 404)
            return
        if (not isinstance(payload.get("command"), str) or
                payload.get("options") is not None and not isinstance(payload["options"], dict)):
            self._json({"ok": False, "message": "Invalid command or options."}, 400)
            return
        ok, message = self.server.session.command(
            payload.get("command"), payload.get("speed"), payload.get("options"))
        self._json({"ok": ok, "message": message,
                    "state": self.server.session.snapshot()},
                   status=200 if ok else 409)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--opp-deck", default="mirror",
                        help="'mirror' or a meta_dec.decks name")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-ticks", type=int, default=3600)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
    parser.add_argument("--page", default=DEFAULT_PAGE)
    parser.add_argument("--open", action="store_true",
                        help="open the dashboard in the default browser")
    args = parser.parse_args()

    checkpoint = os.path.abspath(args.checkpoint)
    if not os.path.isfile(checkpoint):
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if not os.path.isfile(args.page):
        raise SystemExit(f"dashboard page not found: {args.page}")

    session = LiveSession(checkpoint, args.opp_deck, args.seed, args.max_ticks,
                          args.device)
    session.http_port = args.port
    session.gui.port = args.port
    print(f"checkpoint : {checkpoint}")
    if session.net is None:
        print(f"load error : {session.load_error}")
    else:
        print(f"epoch      : {session.meta.get('epoch')}")
    print(f"opponent   : {session.opp_name}")
    print(f"device     : {args.device}")

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    server.daemon_threads = True
    server.session = session
    server.page_path = args.page
    url = f"http://{args.host}:{args.port}/"
    print(f"dashboard  : {url}")
    print("Press Ctrl+C to stop the server.")

    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        session.close()
        server.server_close()


if __name__ == "__main__":
    main()
