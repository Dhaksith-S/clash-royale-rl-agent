"""Read-only real-game observation for the ELIXIRMIND dashboard.

This module owns the observation side of the application:

    Windows.Graphics.Capture / recorded frames
        -> latest-frame JPEG (MJPEG for the browser)
        -> PBatch or original unit detector (background, rate limited)
        -> CRBAB readers + adapter.GameState
        -> opponent tracker + 13,977-float observation
        -> epoch-250 shadow decision

It never sends input to the official game.  There is deliberately no actuator
import here; clicking cards and placing units against the live game is outside
this module's contract.  The trained policy is used in shadow mode only.

The capture thread and the perception thread are separate.  Video stays smooth
when a detector call takes half a second; the detector always consumes the
newest frame and obsolete frames are dropped.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import math
import queue
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "perception", ROOT / "python_ai", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import python_ai  # noqa: E402,F401

import clash_royale_env  # noqa: E402
from capture.frames import RecordingSource  # noqa: E402
from capture.window import WindowSource  # noqa: E402
from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH  # noqa: E402
from clashroyalebuildabot.detectors.detector import Detector  # noqa: E402
from contracts import Phase  # noqa: E402
from live.adapter import build_game_state  # noqa: E402
from live.mvp_loop import DECK  # noqa: E402
from live.opponent_cycle import OpponentCycle  # noqa: E402
from live.opponent_state import OpponentStateEstimator  # noqa: E402
from python_ai.models.perception_encoder import OBSERVATION_SIZE, SPATIAL_SIZE, encode  # noqa: E402
from python_ai.models.policy_io import LSTM_HIDDEN  # noqa: E402
from python_ai.search.search import greedy_from_logits, policy_head  # noqa: E402
from live.execution import validate_live_decision  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
SHIPPED_DECK = list(__import__("python_ai.deck", fromlist=["SHIPPED_DECK"]).SHIPPED_DECK)

# Only windows that plausibly render Clash Royale are listed.  The dashboard
# must not invite the operator to capture unrelated desktop applications.
WINDOW_HINTS = ("clash royale", "bluestacks", "ldplayer", "mumu", "nox",
                "genymotion", "google play games", "android")
RECORDING_ROOTS = (ROOT / "integration" / "battle_validation", ROOT / "runs")
MAX_COMMENTARY = 14


def card_info(card_id):
    try:
        info = clash_royale_env.get_card_info(int(card_id))
        return {"id": int(card_id), "name": str(info["name"]),
                "cost": float(info.get("cost", 0))}
    except Exception:
        return {"id": int(card_id), "name": f"card {card_id}", "cost": 0.0}


def discover_windows():
    """Visible top-level windows related to game rendering, with client size."""
    user32 = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if not length:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if not title:
            return True
        if not any(hint in title.lower() for hint in WINDOW_HINTS):
            return True
        rect = ctypes.wintypes.RECT()
        try:
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            width, height = rect.right - rect.left, rect.bottom - rect.top
        except Exception:
            width = height = 0
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        found.append({"title": title, "width": int(width), "height": int(height),
                      "pid": int(pid.value)})
        return True

    user32.EnumWindows(callback, 0)
    found.sort(key=lambda row: ("clash" not in row["title"].lower(), row["title"]))
    return found


def discover_recordings():
    """Directories written by the existing recorder (they contain manifest.json)."""
    rows = []
    for root in RECORDING_ROOTS:
        if not root.is_dir():
            continue
        for manifest in sorted(root.rglob("manifest.json")):
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
                frames = data.get("frames") or []
                if not frames:
                    continue
                rows.append({
                    "path": str(manifest.parent),
                    "label": str(manifest.parent.relative_to(ROOT)).replace("\\", "/"),
                    "frames": len(frames),
                    "fps": round(float(data.get("achieved_fps") or 0), 1),
                    "width": int(frames[0].get("width") or 0) or None,
                    "height": int(frames[0].get("height") or 0) or None,
                })
            except Exception:
                continue
    rows.sort(key=lambda row: row["path"], reverse=True)
    return rows[:40]


class _Tracks:
    """Nearest-neighbour identity for flicker-free boxes on real frames."""

    def __init__(self):
        self._next = 1
        self._tracks = {}

    def update(self, units, now):
        for track in self._tracks.values():
            track["matched"] = False
        for unit in units:
            best, best_dist = None, 0.13
            for track_id, track in self._tracks.items():
                if track["team"] != unit["team"] or track["name"] != unit["name"]:
                    continue
                dist = math.hypot(track["nx"] - unit["nx"], track["ny"] - unit["ny"])
                if dist < best_dist:
                    best, best_dist = track_id, dist
            if best is None:
                best = self._next
                self._next += 1
                self._tracks[best] = {"id": best, "team": unit["team"],
                                      "name": unit["name"], "nx": unit["nx"],
                                      "ny": unit["ny"], "missed": 0,
                                      "matched": True, "last_seen": now}
            else:
                track = self._tracks[best]
                track.update(nx=unit["nx"], ny=unit["ny"], missed=0,
                             matched=True, last_seen=now)
            unit["trackId"] = best
        for track_id, track in list(self._tracks.items()):
            if not track["matched"]:
                track["missed"] += 1
                if track["missed"] > 2:
                    del self._tracks[track_id]
        return units


class VisionSession:
    """One read-only observation session.  Safe to query from HTTP threads."""

    def __init__(self, net=None, device="cpu", checkpoint="epoch_250.pt"):
        self.net = net
        self.device = torch.device(device)
        self.checkpoint = checkpoint
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads = []
        self._capture_done = threading.Event()
        self._source = None
        self._frame_queue = queue.Queue(maxsize=1)
        self._latest_frame = None
        self._latest_jpeg = None
        self._jpeg_seq = 0
        self._pending_detection = 0
        self._status = "idle"
        self._message = "Real-game observation is off."
        self._config = {
            "kind": "window",
            "window": "",
            "recording": "",
            "detector": "pbatch",
            "detectionFps": 2.0,
            "videoFps": 30.0,
            "playbackSpeed": 2.0,
            "videoWidth": 0,
            "loop": False,
        }
        self._config_path = ROOT / "runs" / "elixirmind_vision_config.json"
        try:
            if self._config_path.is_file():
                saved = json.loads(self._config_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    self._config.update({k: saved[k] for k in self._config
                                         if k in saved})
        except Exception:
            pass

        self._screen = "unknown"
        self._in_match = False
        self._match_t0 = None
        self._capture_stamps = deque(maxlen=90)
        self._detect_stamps = deque(maxlen=40)
        self._detect_latencies = deque(maxlen=40)
        self._capture_latencies = deque(maxlen=60)
        self._frame_count = 0
        self._drop_count = 0
        self._detections = 0
        self._unsupported = []
        self._units = []
        self._tracks = _Tracks()
        self._tower_prev = {}
        self._commentary = deque(maxlen=MAX_COMMENTARY)
        self._decisions = deque(maxlen=24)
        self._decision_count = 0
        self._policy_latencies = deque(maxlen=80)
        self._decision = None
        self._hidden = None
        self._last_decision_at = 0.0
        self._opponent = None
        self._cycle = OpponentCycle()
        self._towers = []
        self._hand = []
        self._elixir = 0.0
        self._timer = {"secondsRemaining": 180.0, "elapsed": 0.0, "estimated": True}
        self._observation = self._empty_observation()
        self._reference = None
        self._actual_backend = "—"
        self._result = None
        self._video_width = 0
        self._video_height = 0
        self._started_at = None
        self._last_frame_epoch = None
        self._last_wall_ms = None
        self._black_frames = 0
        self._black = False
        self._stalled_since = None

    # ------------------------------------------------------------------ state
    def _empty_observation(self):
        return {
            "size": OBSERVATION_SIZE, "finite": False, "nonzero": 0,
            "spatialNonzero": 0, "handIdentified": 0, "towerMeasured": 0,
            "oodFraction": None, "referenceSnapshots": 0,
            "checks": [], "flags": [],
        }

    def snapshot(self):
        with self._lock:
            now = time.perf_counter()
            frame_age = None
            if self._latest_frame is not None:
                frame_age = (now - self._latest_frame[0]) * 1000.0
            stalled = bool(frame_age is not None and frame_age > 2500
                           and self._status in ("live", "replay"))
            last_frame_at = None
            if self._last_frame_epoch is not None:
                last_frame_at = time.strftime(
                    "%H:%M:%S", time.localtime(self._last_frame_epoch))
                last_frame_at += f".{int((self._last_frame_epoch % 1) * 1000):03d}"
            return {
                "status": self._status,
                "message": self._message,
                "mode": "observation" if self._status not in ("idle",) else "idle",
                "config": dict(self._config),
                "screen": self._screen,
                "inMatch": self._in_match,
                "result": self._result,
                "video": {
                    "available": self._latest_jpeg is not None,
                    "width": self._video_width, "height": self._video_height,
                    "fps": round(self._fps(self._capture_stamps), 1),
                    "frameAgeMs": round(frame_age, 1) if frame_age is not None else None,
                    "frames": self._frame_count, "dropped": self._drop_count,
                    "seq": self._jpeg_seq, "stalled": stalled,
                    "black": self._black, "lastFrameAt": last_frame_at,
                    "wallTimeMs": self._last_wall_ms,
                    "fpsTarget": float(self._config.get("videoFps") or 30),
                },
                "capture": {
                    "latencyMs": round(self._median(self._capture_latencies), 1)
                    if self._capture_latencies else None,
                    "fps": round(self._fps(self._capture_stamps), 1),
                    "source": self._source_label(),
                },
                "detection": {
                    "backend": self._actual_backend,
                    "fps": round(self._fps(self._detect_stamps), 1),
                    "latencyMs": round(self._median(self._detect_latencies), 1)
                    if self._detect_latencies else None,
                    "count": self._detections,
                    "unsupported": list(self._unsupported)[:8],
                },
                "units": list(self._units),
                "towers": list(self._towers),
                "hand": list(self._hand),
                "elixir": self._elixir,
                "timer": dict(self._timer),
                "observation": dict(self._observation),
                "decision": dict(self._decision) if self._decision else None,
                "policy": {
                    "decisions": self._decision_count,
                    "lastLatencyMs": round(self._policy_latencies[-1], 2)
                    if self._policy_latencies else None,
                    "medianLatencyMs": round(self._median(self._policy_latencies), 2)
                    if self._policy_latencies else None,
                },
                "decisionHistory": list(self._decisions)[-8:],
                "commentary": list(self._commentary)[-10:],
                "startedAt": self._started_at,
            }

    def _source_label(self):
        if self._config["kind"] == "recording":
            return self._config.get("recording") or "recording"
        return self._config.get("window") or "window"

    @staticmethod
    def _fps(stamps):
        if len(stamps) < 2:
            return 0.0
        span = stamps[-1] - stamps[0]
        return (len(stamps) - 1) / span if span > 0 else 0.0

    @staticmethod
    def _median(values):
        return float(statistics.median(values)) if values else 0.0

    def jpeg(self):
        with self._lock:
            return self._latest_jpeg

    def config(self):
        with self._lock:
            return dict(self._config)

    def set_config(self, options):
        with self._lock:
            for key in self._config:
                if key in options:
                    self._config[key] = options[key]
            try:
                self._config_path.parent.mkdir(parents=True, exist_ok=True)
                self._config_path.write_text(
                    json.dumps(self._config, indent=2), encoding="utf-8")
            except Exception:
                pass
            return dict(self._config)

    # ---------------------------------------------------------------- control
    def start(self, options=None):
        if options:
            self.set_config(options)
        with self._lock:
            if any(thread.is_alive() for thread in self._threads):
                return False, "observation is already running"
            if self.net is None:
                return False, "checkpoint is not loaded; shadow inference unavailable"
            config = dict(self._config)
            self._stop = threading.Event()
            self._status = "connecting"
            self._message = "Opening the capture source…"
            self._capture_done.clear()
            self._units = []
            self._towers = []
            self._hand = []
            self._decision = None
            self._observation = self._empty_observation()
            self._decisions.clear()
            self._decision_count = 0
            self._policy_latencies.clear()
            self._commentary.clear()
            self._latest_jpeg = None
            self._latest_frame = None
            self._video_width = self._video_height = 0
            self._capture_stamps.clear()
            self._detect_stamps.clear()
            self._detect_latencies.clear()
            self._capture_latencies.clear()
            self._comment("session",
                          "Observation session opening. No game input will be sent.",
                          "system")
            thread = threading.Thread(target=self._run, args=(config,),
                                      name="vision-capture", daemon=True)
            self._threads = [thread]
            thread.start()
        return True, "observation starting"

    def stop(self):
        self._stop.set()
        source = self._source
        if source is not None:
            try:
                source.close()
            except Exception:
                pass
        for thread in list(self._threads):
            if thread is not threading.current_thread():
                thread.join(timeout=2.5)
        with self._lock:
            self._threads = []
            self._status = "stopped"
            self._message = "Observation stopped. No input was ever sent."
            self._comment("session", "Observation stopped. No input was sent.", "system")
        return True, "observation stopped"

    # ------------------------------------------------------------------- run
    def _run(self, config):
        try:
            if config["kind"] == "recording":
                path = Path(config.get("recording") or "")
                if not path.is_absolute():
                    path = ROOT / path
                if not (path / "manifest.json").is_file():
                    raise FileNotFoundError(f"no manifest.json in {path}")
                source = RecordingSource(path)
                self._source_label_text = str(path)
            else:
                title = (config.get("window") or "").strip()
                if not title:
                    candidates = discover_windows()
                    if not candidates:
                        raise RuntimeError(
                            "No Clash Royale / emulator window found. Open the game "
                            "or choose a recorded battle instead.")
                    title = candidates[0]["title"]
                    with self._lock:
                        self._config["window"] = title
                source = WindowSource(title)
                self._source_label_text = title
            self._source = source
            if self._stop.is_set():
                source.close()
                return

            detector = self._make_detector(config.get("detector") or "pbatch")
            self._reference = self._reference_stats()
            with self._lock:
                self._status = "live" if config["kind"] == "window" else "replay"
                self._message = ("Capturing the game read-only." if config["kind"] == "window"
                                 else "Replaying the recorded battle read-only.")
                self._started_at = time.time()
                self._actual_backend = getattr(self, "_backend_name", "original")

            capture = threading.Thread(target=self._capture_loop,
                                       args=(source, config), name="vision-video",
                                       daemon=True)
            capture.start()
            self._threads.append(capture)
            self._perception_loop(detector, config)
            self._stop.set()
            capture.join(timeout=2.0)
            with self._lock:
                if self._status not in ("error", "stopped"):
                    self._status = "replay_end" if config["kind"] == "recording" else "stopped"
                    self._message = ("Recording finished. Last board retained."
                                     if config["kind"] == "recording"
                                     else "Capture stopped.")
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._status = "error"
                    detail = str(exc).strip() or type(exc).__name__
                    self._message = f"Capture unavailable: {detail}"
                    self._comment("error", self._message, "system")
            try:
                if self._source is not None:
                    self._source.close()
            except Exception:
                pass

    def _make_detector(self, backend):
        unit_detector = None
        name = "original"
        if backend in ("pbatch", "auto"):
            try:
                from live.pbatch_tiles import PBatchTileDetector
                unit_detector = PBatchTileDetector(threads=2)
                name = "pbatch"
            except Exception as exc:
                if backend == "pbatch":
                    raise RuntimeError(f"PBatch detector unavailable: {exc}") from exc
        detector = Detector(DECK, onnx_cpu_threads=2, unit_detector=unit_detector)
        self._backend_name = name
        return detector

    def _capture_loop(self, source, config):
        video_fps = max(1.0, float(config.get("videoFps") or 30))
        min_interval = 1.0 / video_fps
        last_encode = 0.0
        speed = max(0.25, float(config.get("playbackSpeed") or 1.0))
        try:
            if isinstance(source, RecordingSource):
                rows = source.rows
                while not self._stop.is_set():
                    start_wall = time.perf_counter()
                    t0 = float(rows[0]["wall_time_ms"])
                    for row in rows:
                        if self._stop.is_set():
                            return
                        target = start_wall + (float(row["wall_time_ms"]) - t0) / 1000.0 / speed
                        delay = target - time.perf_counter()
                        if delay > 0 and self._stop.wait(min(delay, 0.25)):
                            return
                        image = cv2.imread(str(source.directory / row["file"]), cv2.IMREAD_COLOR)
                        if image is None:
                            continue
                        captured_at = time.perf_counter()
                        self._publish_frame(image, captured_at, row["wall_time_ms"])
                        if captured_at - last_encode >= min_interval:
                            self._encode(image, config)
                            last_encode = captured_at
                    if not config.get("loop"):
                        return
                return

            empty_since = None
            while not self._stop.is_set():
                frame = source.read_new(timeout_s=1.0)
                if frame is None:
                    if getattr(source, "closed", False):
                        with self._lock:
                            self._status = "error"
                            self._message = ("The game window closed or stopped rendering. "
                                             "Reopen it and connect again.")
                            self._comment("capture", self._message, "system")
                        break
                    now = time.perf_counter()
                    if empty_since is None:
                        empty_since = now
                    waited = now - empty_since
                    if waited > 2.5:
                        with self._lock:
                            self._message = ("No new game frames for "
                                             f"{waited:.0f}s. The window may be minimized "
                                             "or occluded; restore it to resume.")
                            self._stalled_since = empty_since
                    continue
                empty_since = None
                captured_at = frame.captured_at or time.perf_counter()
                self._publish_frame(frame.image, captured_at, frame.wall_time_ms)
                with self._lock:
                    if self._stalled_since is not None and not self._black:
                        self._stalled_since = None
                        self._message = "Capturing the game read-only."
                if time.perf_counter() - last_encode >= min_interval:
                    self._encode(frame.image, config)
                    last_encode = time.perf_counter()
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._status = "error"
                    self._message = f"Capture failed: {type(exc).__name__}: {exc}"
                    self._comment("error", self._message, "system")
            self._stop.set()
        finally:
            self._capture_done.set()

    def _publish_frame(self, image, captured_at, wall_time_ms):
        # WGC can deliver an all-black surface for a minimized surface on some
        # drivers. Treat five consecutive black frames as a visible fault rather
        # than silently streaming black video.
        try:
            mean = float(image[::8, ::8, :3].mean())
        except Exception:
            mean = 255.0
        with self._lock:
            self._frame_count += 1
            self._video_height, self._video_width = image.shape[:2]
            self._capture_stamps.append(time.perf_counter())
            self._capture_latencies.append((time.perf_counter() - captured_at) * 1000.0)
            self._latest_frame = (captured_at, image, wall_time_ms)
            self._last_frame_epoch = time.time()
            self._last_wall_ms = wall_time_ms
            if mean < 6.0:
                self._black_frames += 1
            else:
                self._black_frames = 0
                if self._black:
                    self._black = False
                    self._message = "Capturing the game read-only."
            if self._black_frames >= 5 and not self._black:
                self._black = True
                self._message = ("The selected window is delivering black frames. "
                                 "Restore it from the taskbar, keep it rendering, "
                                 "then reconnect. The dashboard itself is never captured.")
        try:
            self._frame_queue.put_nowait((captured_at, image, wall_time_ms))
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
                self._drop_count += 1
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait((captured_at, image, wall_time_ms))
            except queue.Full:
                pass

    def _encode(self, image, config):
        width = int(config.get("videoWidth") or 0)
        frame = image
        if width and image.shape[1] > width:
            scale = width / float(image.shape[1])
            frame = cv2.resize(image, (width, max(1, int(round(image.shape[0] * scale)))),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self._lock:
                self._latest_jpeg = encoded.tobytes()
                self._jpeg_seq += 1

    # -------------------------------------------------------------- perception
    def _perception_loop(self, detector, config):
        period = 1.0 / max(0.25, float(config.get("detectionFps") or 2.0))
        last = 0.0
        while not self._stop.is_set():
            try:
                item = self._frame_queue.get(timeout=0.3)
            except queue.Empty:
                if self._capture_done.is_set():
                    break
                continue
            now = time.perf_counter()
            if now - last < period:
                continue
            last = now
            captured_at, image, wall_ms = item
            self._process_frame(detector, image, wall_ms, captured_at)

    def _process_frame(self, detector, image, wall_ms, captured_at):
        started = time.perf_counter()
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        native = Image.fromarray(rgb)
        small = native.resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
        screen = detector.screen_detector.run(small)
        screen_name = screen.name
        state = None
        gs = None
        report = None
        unsupported = []
        if screen_name in ("in_game", "end_of_game", "bypass_end_of_game"):
            state = detector.run(small, screen=screen)
            unsupported = list(getattr(detector.unit_detector, "last_unsupported", ()))[:10]
        detect_ms = (time.perf_counter() - started) * 1000.0

        with self._lock:
            self._screen = screen_name
            self._detections = len(state.allies) + len(state.enemies) if state else 0
            self._unsupported = unsupported
            self._detect_stamps.append(time.perf_counter())
            self._detect_latencies.append(detect_ms)
            if screen_name == "end_of_game":
                self._result = "Result screen detected"
                if self._in_match:
                    self._in_match = False
                    self._comment("match", "Result screen detected.", "observed")
            elif screen_name == "lobby":
                self._result = None

        if state is None or screen_name not in ("in_game", "end_of_game"):
            with self._lock:
                self._units = []
                self._hand = []
                if self._in_match:
                    self._in_match = False
                    self._comment("match", "Battle left; observation paused until the arena returns.",
                                  "system")
            return

        in_game = screen_name == "in_game"
        if in_game and not self._in_match:
            self._begin_match(wall_ms)
        if in_game:
            elapsed = max(0.0, (wall_ms - self._match_t0) / 1000.0) if self._match_t0 is not None else 0.0
            tick = int(round(elapsed * 10))
            phase = self._phase(elapsed)
            gs, report = build_game_state(
                state, rgb, np.asarray(small), seconds_elapsed=elapsed,
                phase=phase, frame_index=int(wall_ms), wall_time_ms=wall_ms)
            estimate = None
            try:
                if self._opponent is None:
                    self._opponent = OpponentStateEstimator()
                    self._opponent.reset()
                estimate = self._opponent.update(gs.units, tick=tick,
                                                 frame_index=int(wall_ms),
                                                 wall_time_ms=wall_ms, phase=phase)
                self._cycle.record_new(estimate.new_deployments)
                for event in estimate.new_deployments:
                    self._comment("units", self._deployment_text(event), "observed")
            except Exception as exc:
                self._comment("tracker", f"Opponent tracker unavailable: {exc}", "system")

            raw = self._raw_units(state)
            now = time.perf_counter()
            raw = self._tracks.update(raw, now)
            self._update_units(raw, gs)
            towers = self._tower_payload(gs)
            hand = [card_info(cid) for cid in gs.my_hand if cid is not None]
            timer = {"secondsRemaining": max(0.0, 180.0 - elapsed),
                     "elapsed": elapsed, "estimated": True}
            observation = self._observation_payload(gs, raw)
            with self._lock:
                self._in_match = True
                self._towers = towers
                self._hand = hand
                self._elixir = float(gs.my_elixir)
                self._timer = timer
                self._observation = observation
                self._check_tower_delta(towers)
                if unsupported:
                    names = ", ".join(sorted({row.get("name", "?") for row in unsupported})[:3])
                    self._comment("vision", f"Unsupported detector classes present: {names}.",
                                  "unknown")
            self._maybe_decide(gs, now)
            if self._decision is not None:
                age_ms = round((now - captured_at) * 1000.0, 1)
                with self._lock:
                    self._decision["captureAgeMs"] = age_ms
                    valid, reasons = validate_live_decision(
                        self._decision, gs, observation=self._observation,
                        in_match=self._in_match, screen=self._screen,
                        match_age_ms=age_ms)
                    self._decision["valid"] = valid
                    self._decision["validation"] = reasons or ["validated observation"]
                    self._decision["executionAllowed"] = False
                    self._decision["executionStatus"] = (
                        "read-only: official input disabled; authorized target required")

    def _begin_match(self, wall_ms):
        with self._lock:
            self._match_t0 = wall_ms
            self._in_match = True
            self._tower_prev = {}
            self._hidden = (torch.zeros(1, LSTM_HIDDEN), torch.zeros(1, LSTM_HIDDEN))
            self._last_decision_at = 0.0
            self._decision = None
            self._opponent = OpponentStateEstimator()
            self._opponent.reset()
            self._cycle.reset()
            self._result = None
            self._comment("match", "Battle arena detected. LSTM state reset for this match.",
                          "system")

    def _raw_units(self, state):
        out = []
        for team, units in ((0, state.allies), (1, state.enemies)):
            for unit in units:
                pos = unit.position
                nx = ny = None
                bbox = getattr(pos, "bbox", None)
                foot = getattr(pos, "foot", None)
                if foot:
                    nx = float(foot[0]) / SCREENSHOT_WIDTH
                    ny = float(foot[1]) / SCREENSHOT_HEIGHT
                    x0 = y0 = None
                elif bbox:
                    x0, y0, x1, y1 = bbox
                    nx = ((x0 + x1) / 2.0) / SCREENSHOT_WIDTH
                    ny = ((y0 + y1) / 2.0) / SCREENSHOT_HEIGHT
                    x0, y0 = x0 / SCREENSHOT_WIDTH, y0 / SCREENSHOT_HEIGHT
                else:
                    x0 = y0 = None
                if nx is None or ny is None:
                    nx = (pos.tile_x + 0.5) / 18.0
                    ny = 1.0 - (pos.tile_y + 0.5) / 32.0
                out.append({
                    "name": unit.unit.name, "team": int(team),
                    "tileX": int(pos.tile_x), "tileY": int(pos.tile_y),
                    "nx": round(float(nx), 5), "ny": round(float(ny), 5),
                    "confidence": round(float(pos.conf), 3),
                    "bbox": None if x0 is None else {
                        "x": round(float(x0), 5), "y": round(float(y0), 5),
                        "w": round(float((bbox[2] - bbox[0]) / SCREENSHOT_WIDTH), 5),
                        "h": round(float((bbox[3] - bbox[1]) / SCREENSHOT_HEIGHT), 5),
                    },
                })
        return out

    def _update_units(self, raw, gs):
        by_tile = {}
        for unit in getattr(gs, "units", ()):
            by_tile[(unit.team, unit.tile_x, unit.tile_y)] = unit
        for unit in raw:
            match = by_tile.get((unit["team"], unit["tileX"] + 0, unit["tileY"] + 1))
            if match is None:
                # adapter mirrors the detector row; try both variants.
                match = by_tile.get((unit["team"], unit["tileX"], unit["tileY"]))
            unit["hpFraction"] = round(float(match.hp_fraction), 3) if match else None
            unit["hpMeasured"] = bool(match.hp_measured) if match else False
            unit["mappedCardId"] = int(match.card_sim_id) if match else None
        with self._lock:
            known = {(unit["team"], unit["name"]) for unit in raw}
            previous = {(unit["team"], unit["name"]) for unit in self._units}
            for team, name in known - previous:
                self._comment("units", f"{self._team(team)} {self._pretty(name)} detected.",
                              "observed")
            self._units = raw

    def _tower_payload(self, gs):
        names = (
            (0, "King", "own_king"), (0, "Left Princess", "own_princess_left"),
            (0, "Right Princess", "own_princess_right"),
            (1, "King", "opp_king"), (1, "Left Princess", "opp_princess_left"),
            (1, "Right Princess", "opp_princess_right"),
        )
        out = []
        for team, label, key in names:
            tower = getattr(gs, key)
            out.append({
                "team": team, "name": label,
                "hpFraction": round(0.0 if tower.destroyed else float(tower.hp_fraction), 3),
                "measured": bool(tower.hp_measured),
                "destroyed": bool(tower.destroyed),
            })
        return out

    def _observation_payload(self, gs, raw):
        obs = encode(gs, opponent_plays=self._cycle.plays)
        finite = bool(np.isfinite(obs).all())
        nonzero = int(np.count_nonzero(obs))
        hand_ids = [int(c) for c in gs.my_hand if c is not None and int(c) >= 0]
        tower_measured = sum(1 for key in ("own_king", "own_princess_left",
                                           "own_princess_right", "opp_king",
                                           "opp_princess_left", "opp_princess_right")
                             if getattr(gs, key).hp_measured)
        unknown = sum(1 for c in gs.my_hand if c is None or int(c) < 0)
        flags = []
        if not finite:
            flags.append("non_finite_observation")
        if unknown:
            flags.append(f"{unknown}_unknown_hand_slot(s)")
        if self._unsupported:
            flags.append("unsupported_detected_classes")
        if tower_measured < 6:
            flags.append(f"{6 - tower_measured}_tower_hp_unmeasured")
        if self._observation.get("oodFraction") is not None:
            pass
        checks = [
            {"name": "Observation length", "ok": obs.size == OBSERVATION_SIZE,
             "detail": f"{obs.size:,} / {OBSERVATION_SIZE:,} floats"},
            {"name": "Finite values", "ok": finite,
             "detail": "all values finite" if finite else "non-finite value present"},
            {"name": "Hand identified", "ok": unknown == 0,
             "detail": f"{len(hand_ids)}/4 slots identified"},
            {"name": "Tower HP coverage", "ok": tower_measured == 6,
             "detail": f"{tower_measured}/6 measured from screen"},
            {"name": "Detector support", "ok": not self._unsupported,
             "detail": "all classes supported" if not self._unsupported else
                       f"{len(self._unsupported)} unsupported"},
            {"name": "Fresh frame", "ok": True, "detail": "detection just completed"},
        ]
        ood = self._ood_score(obs)
        if ood is not None and ood > 0.20:
            flags.append("observation_distribution_shift")
        return {
            "size": int(obs.size), "finite": finite, "nonzero": nonzero,
            "spatialNonzero": int(np.count_nonzero(obs[:SPATIAL_SIZE])),
            "handIdentified": len(hand_ids), "towerMeasured": tower_measured,
            "unknownHandSlots": unknown,
            "oodFraction": None if ood is None else round(float(ood), 4),
            "referenceSnapshots": 0 if self._reference is None else self._reference["n"],
            "checks": checks, "flags": flags,
            "values": {
                "elixir": round(float(gs.my_elixir), 2),
                "seconds": round(float(gs.seconds_elapsed), 2),
                "handCosts": [round(float(card_info(c)["cost"]), 1)
                              for c in gs.my_hand if c is not None and int(c) >= 0],
            },
        }

    def _reference_stats(self):
        """A small, honest simulator reference for gross OOD comparison."""
        if self._reference is not None:
            return self._reference
        try:
            rng = np.random.default_rng(0)
            env = CE(SHIPPED_DECK, SHIPPED_DECK, 3600)
            env.seed(1)
            env.reset()
            samples = []
            for step in range(12):
                samples.append(np.asarray(env.get_observation_for_team(0), np.float32))
                hand = list(env.get_hand())
                played = False
                for _attempt in range(24):
                    slot = int(rng.integers(0, len(hand)))
                    x = float(rng.uniform(2, 15)); y = float(rng.uniform(2, 13))
                    if env.is_valid_placement(int(hand[slot]), x, y, 0):
                        env.step(slot, x, y, 10)
                        played = True
                        break
                if not played:
                    env.step(len(hand), 0.0, 0.0, 10)
            arr = np.stack(samples)
            mean = arr.mean(axis=0)
            std = np.maximum(arr.std(axis=0), 0.03)
            self._reference = {"n": len(samples), "mean": mean, "std": std}
        except Exception:
            self._reference = {"n": 0, "mean": None, "std": None}
        return self._reference

    def _ood_score(self, obs):
        ref = self._reference
        if not ref or ref.get("mean") is None:
            return None
        z = np.abs((obs - ref["mean"]) / ref["std"])
        return float(np.mean(z > 6.0))

    def _maybe_decide(self, gs, now):
        if self.net is None:
            return
        with self._lock:
            if now - self._last_decision_at < 1.0:
                return
            self._last_decision_at = now
            hidden = self._hidden
        if hidden is None:
            hidden = (torch.zeros(1, LSTM_HIDDEN), torch.zeros(1, LSTM_HIDDEN))
        obs = encode(gs, opponent_plays=self._cycle.plays)
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        started = time.perf_counter()
        try:
            with torch.no_grad():
                card_logits, card_embeds, spatial_map, value, hidden_next = policy_head(
                    self.net, obs_t, hidden)
                slot, x, y, place_logits = greedy_from_logits(
                    self.net, obs_t, card_logits, card_embeds, spatial_map, hidden_next)
            inference_ms = (time.perf_counter() - started) * 1000.0
            probs = torch.softmax(card_logits[0], dim=-1).detach().cpu().numpy()
            hand = list(gs.my_hand)
            hand_cards = [card_info(c) if c is not None and int(c) >= 0 else
                          {"id": -1, "name": "Unknown", "cost": 0}
                          for c in hand]
            policy = []
            for index, card in enumerate(hand_cards):
                policy.append({"slot": index, "name": card["name"],
                               "cost": card["cost"],
                               "probability": round(float(probs[index]), 5),
                               "chosen": index == slot})
            policy.append({"slot": len(hand_cards), "name": "Wait", "cost": 0,
                           "probability": round(float(probs[len(hand_cards)]), 5),
                           "chosen": slot >= len(hand_cards)})
            wait = slot >= len(hand_cards)
            chosen_id = (-1 if wait or slot >= len(hand) or hand[slot] is None
                         else int(hand[slot]))
            decision = {
                "id": self._decision_count + 1,
                "at": time.strftime("%H:%M:%S"),
                "tick": int(round(gs.seconds_elapsed * 10)),
                "cardName": "Wait" if wait else card_info(chosen_id)["name"],
                "cardId": None if wait or chosen_id < 0 else chosen_id,
                "x": round(float(x), 2), "y": round(float(y), 2),
                "slot": None if wait else slot,
                "wait": wait,
                "stateValue": round(float(value.item()), 4),
                "inferenceMs": round(inference_ms, 3),
                "probability": round(float(probs[slot]), 5) if slot < len(probs) else 0.0,
                "policy": policy, "hand": hand_cards,
                "shadow": True, "executionAllowed": False,
                "executionStatus": "read-only: official input disabled",
            }
            with self._lock:
                self._hidden = hidden_next
                self._decision = decision
                self._decision_count += 1
                self._policy_latencies.append(inference_ms)
                self._decisions.append(decision)
                if wait:
                    self._comment("policy", "Shadow policy selected Wait.", "policy")
                else:
                    self._comment(
                        "policy",
                        f"Shadow policy selected {decision['cardName']} "
                        f"({decision['probability'] * 100:.1f}%) at "
                        f"({decision['x']:.0f}, {decision['y']:.0f}).",
                        "policy")
        except Exception as exc:
            with self._lock:
                self._comment("policy", f"Shadow inference failed: {exc}", "unknown")

    # ------------------------------------------------------------- commentary
    def _comment(self, channel, text, kind="system"):
        item = {"at": time.strftime("%H:%M:%S"), "text": text,
                "kind": kind, "channel": channel}
        if self._commentary and self._commentary[-1]["text"] == text:
            return
        self._commentary.append(item)

    @staticmethod
    def _team(team):
        return "Friendly" if team == 0 else "Enemy"

    @staticmethod
    def _pretty(name):
        return str(name).replace("_", " ").title()

    def _deployment_text(self, event):
        side = "Friendly" if event.team == 0 else "Enemy"
        lane = "left lane" if event.tile_x < 9 else "right lane"
        return f"{side} {self._pretty(event.card_real_name)} deployment detected, {lane}."

    def _check_tower_delta(self, towers):
        for tower in towers:
            key = (tower["team"], tower["name"])
            previous = self._tower_prev.get(key)
            if previous is None:
                self._tower_prev[key] = tower["hpFraction"]
                continue
            if tower["hpFraction"] <= previous - 0.03:
                self._comment("towers",
                              f"{self._team(tower['team'])} {tower['name']} tower "
                              f"health {round(tower['hpFraction'] * 100)}%.",
                              "observed")
                self._tower_prev[key] = tower["hpFraction"]
            elif tower["hpFraction"] < previous:
                self._tower_prev[key] = tower["hpFraction"]

    @staticmethod
    def _phase(elapsed):
        if elapsed >= 180:
            return Phase.OVERTIME
        if elapsed >= 120:
            return Phase.DOUBLE
        return Phase.SINGLE
