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
    discover_recordings,
    discover_windows,
)
from live.gui_sim import GuiSimRunner  # noqa: E402
from live.execution import load_calibration  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
TICKS_PER_SECOND = 10.0          # 1,800 ticks == a 180 s regulation match
REGULATION_TICKS = 1800
BASE_DECISION_SECONDS = 1.0      # one decision advances 10 ticks == 1 s
RESULT_NAMES = {1.0: "Blue wins", 0.5: "Draw", 0.0: "Red wins"}
DEFAULT_CHECKPOINT = os.path.join(ROOT, "integration", "checkpoints", "epoch_250.pt")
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
        self._run = None
        self._run_counter = 0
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

    def snapshot(self):
        with self._cond:
            snapshot = dict(self.state)
        snapshot["vision"] = self.vision.snapshot()
        try:
            snapshot["execution"] = self.gui.snapshot()
        except Exception as exc:                            # noqa: BLE001
            snapshot["execution"] = {"status": "error",
                                      "message": f"execution unavailable: {exc}"}
        return snapshot

    def command(self, name, speed=None, options=None):
        name = (name or "").lower()
        if name == "vision_config":
            return True, self.vision.set_config(options or {})
        if name in ("gui_start", "autonomous_start"):
            with self._cond:
                if self._run and self._run.thread and self._run.thread.is_alive():
                    return False, "stop the direct simulator before starting GUI execution"
            if self.vision.snapshot().get("status") in ("connecting", "live", "replay"):
                return False, "stop real-game observation before starting GUI execution"
            if self.gui.net is None:
                return False, self.gui.load_error if hasattr(self.gui, "load_error") else "checkpoint not loaded"
            ok, message = self.gui.start()
            if ok:
                with self._cond:
                    self._publish(status="idle", message="GUI autonomous simulator running on the local test surface.")
            return ok, message
        if name in ("gui_pause", "gui_resume", "gui_stop", "gui_emergency"):
            if name == "gui_pause":
                return self.gui.pause()
            if name == "gui_resume":
                return self.gui.resume()
            if name == "gui_emergency":
                return self.gui.emergency()
            return self.gui.stop("Stopped")
        if name == "gui_config":
            options = options or {}
            return self.gui.configure(speed=options.get("speed"),
                                     dry_run=options.get("dryRun"))
        if name in ("surface_open", "gui_surface_open"):
            return self.gui.open_surface()
        if name in ("surface_close", "gui_surface_close"):
            self.gui.close_surface()
            return True, "test surface closed"
        if name in ("execution_calibrate", "gui_calibrate"):
            return self.gui.calibrate()
        if name == "vision_start":
            self.gui.stop("Stopped by observation start")
            self._terminate("Switching to observation", wait=True)
            ok, message = self.vision.start(options or {})
            if ok:
                with self._cond:
                    self._publish(status="idle", message="Observation mode active; simulator idle.")
            return ok, message
        if name == "vision_stop":
            ok, message = self.vision.stop()
            with self._cond:
                self._publish(status="idle", message="Simulator idle. Observation stopped.")
            return ok, message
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

        if name == "start":
            if self.vision.snapshot().get("status") in ("connecting", "live", "replay"):
                return False, "stop real-game observation before starting the simulator"
            if self.gui.snapshot().get("running"):
                return False, "stop GUI execution before starting the direct simulator"
            with self._cond:
                if self._run and self._run.thread and self._run.thread.is_alive():
                    return False, "a match is already active"
            self._launch(restarting=False)
            return True, "started"
        if name in ("restart", "new"):
            self._terminate("Restarting", wait=True)
            self._launch(restarting=True)
            return True, "restarted"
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
                try:
                    self.gui.emergency()
                except Exception:
                    pass
            self._terminate(label, wait=True)
            return True, "stopped"
        if name == "execution_reset":
            self.gui.controller.reset_emergency()
            return True, "execution emergency latch cleared"
        return False, f"unknown command {name!r}"

    def _launch(self, restarting):
        with self._cond:
            self._run_counter += 1
            run = _Run(self._run_counter)
            self._run = run
            self._latencies = []
            self.state = self._idle_state(
                "Restarting a fresh match..." if restarting else "Match starting...")
            self.state.update(status="running", runId=run.id)
            thread = threading.Thread(target=self._worker, args=(run,),
                                      name=f"live-match-{run.id}", daemon=True)
            run.thread = thread
            thread.start()

    def _terminate(self, label, wait):
        with self._cond:
            run = self._run
            if not (run and run.thread and run.thread.is_alive()):
                return
            run.stop.set()
            self._cond.notify_all()
            thread = run.thread
        if wait:
            thread.join(timeout=5.0)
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

                decision = {
                    "tick": int(env.get_current_tick()),
                    "cardId": card_id,
                    "cardName": "Wait" if wait else card_name(card_id),
                    "x": x, "y": y, "slot": index,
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
                    time.sleep(min(0.03, until - time.perf_counter()))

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
        """MJPEG: raw gameplay pixels, independent of detector latency."""
        boundary = b"elixirmindframe"
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=" + boundary.decode())
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last = None
        try:
            while True:
                frame = self.server.session.vision.jpeg()
                if frame is not None and frame is not last:
                    self.wfile.write(b"--" + boundary + b"\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n")
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    last = frame
                time.sleep(1.0 / 30.0)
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
            self._json({"ok": True, "checkpoint": self.server.session.checkpoint})
        elif route == "/api/video.jpg":
            frame = self.server.session.vision.jpeg()
            if frame is None:
                self._json({"error": "no frame captured yet"}, 404)
            else:
                self._jpeg(frame)
        elif route == "/api/stream.mjpg":
            self._stream()
        elif route == "/api/windows":
            self._json({"windows": discover_windows()})
        elif route == "/api/recordings":
            self._json({"recordings": discover_recordings()})
        elif route == "/api/execution":
            self._json(self.server.session.gui.snapshot())
        elif route == "/api/execution/preview":
            self._json(self._execution_preview())
        elif route == "/api/gui_surface/state":
            self._json(self.server.session.gui.snapshot())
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
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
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
        if route == "/api/gui_surface/close":
            # The surface owns its process; nothing to cancel here.  Drop the
            # stale calibration target so no later action can click it.
            self.server.session.gui.surface.process = None
            self._json({"ok": True})
            return
        if route != "/api/command":
            self._json({"error": "not found"}, 404)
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
    parser.add_argument("--host", default="127.0.0.1")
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
        session.command("stop")
        try:
            session.gui.close_surface()
        except Exception:
            pass
        server.server_close()


if __name__ == "__main__":
    main()
