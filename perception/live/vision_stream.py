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
import os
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
from capture.window_process import WindowCaptureProcess  # noqa: E402
from clashroyalebuildabot.constants import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH  # noqa: E402
from clashroyalebuildabot.detectors.detector import Detector  # noqa: E402
from clashroyalebuildabot.namespaces import State  # noqa: E402
from contracts import Phase  # noqa: E402
from live.adapter import build_game_state  # noqa: E402
from live.clock_ocr import MatchClockTracker  # noqa: E402
from live.deck_hand import CardEmbedderHandDetector, DeckHandDetector  # noqa: E402
from live.match_state import MatchState  # noqa: E402
from live.mvp_loop import DECK  # noqa: E402
from python_ai.deck import SHIPPED_DECK  # noqa: E402
from live.opponent_cycle import OpponentCycle  # noqa: E402
from live.opponent_state import OpponentStateEstimator  # noqa: E402
from live.tower_hp import TEMPLATE_FRAME_SIZE, TowerHpTracker  # noqa: E402
from python_ai.models.perception_encoder import OBSERVATION_SIZE, SPATIAL_SIZE, card_table, encode  # noqa: E402
from python_ai.models.policy_io import LSTM_HIDDEN  # noqa: E402
from python_ai.search.search import greedy_from_logits, policy_head  # noqa: E402
from live.execution import validate_live_decision  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
SHIPPED_DECK = list(__import__("python_ai.deck", fromlist=["SHIPPED_DECK"]).SHIPPED_DECK)

# Only windows that plausibly render Clash Royale are listed.  The dashboard
# itself and browsers are explicitly excluded so self-capture cannot occur.
WINDOW_HINTS = ("clash royale", "bluestacks", "ldplayer", "mumu", "nox",
                "genymotion", "google play games", "android")
EXCLUDED_WINDOW_HINTS = (
    "elixirmind",
    "microsoft edge",
    "google chrome",
    "mozilla firefox",
    "brave",
    "opera",
    "visual studio",
    "antigravity",
    "powershell",
    "command prompt",
    "windows terminal",
)
RECORDING_ROOTS = (ROOT / "integration" / "battle_validation", ROOT / "runs")
MAX_COMMENTARY = 14


def is_excluded_window_title(title: str) -> bool:
    low = (title or "").strip().lower()
    if not low:
        return True
    return any(bad in low for bad in EXCLUDED_WINDOW_HINTS)


def card_info(card_id):
    try:
        info = clash_royale_env.get_card_info(int(card_id))
        return {"id": int(card_id), "name": str(info["name"]),
                "cost": float(info.get("cost", 0))}
    except Exception:
        return {"id": int(card_id), "name": f"card {card_id}", "cost": 0.0}


def current_desktop_name() -> str:
    """Return the active Win32 desktop name for this thread (e.g. 'Default')."""
    if not hasattr(ctypes, "windll"):
        return "unknown"
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        h_desk = user32.GetThreadDesktop(kernel32.GetCurrentThreadId())
        if not h_desk:
            return "unknown"
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_ulong(0)
        if user32.GetUserObjectInformationW(h_desk, 2, buf, 512, ctypes.byref(needed)):
            return buf.value or "unknown"
    except Exception:
        pass
    return "unknown"


def discover_windows():
    """Visible top-level windows related to game rendering, excluding browsers and this UI."""
    user32 = ctypes.windll.user32
    self_pid = os.getpid()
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
        if not title or is_excluded_window_title(title):
            return True
        if not any(hint in title.lower() for hint in WINDOW_HINTS):
            return True
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) == self_pid:
            return True
        minimized = bool(user32.IsIconic(hwnd))
        rect = ctypes.wintypes.RECT()
        try:
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            width, height = rect.right - rect.left, rect.bottom - rect.top
        except Exception:
            width = height = 0
        if not minimized and (width < 200 or height < 240):
            return True
        found.append({"title": title, "hwnd": int(hwnd), "width": int(width),
                      "height": int(height), "pid": int(pid.value),
                      "minimized": minimized})
        return True

    user32.EnumWindows(callback, 0)
    found.sort(key=lambda row: (
        row["minimized"],
        not row["title"].lower().startswith("clash royale"),
        "clash" not in row["title"].lower(),
        row["title"],
    ))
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
        self._frame_cond = threading.Condition()
        self._jpeg_cond = threading.Condition()
        self._stop = threading.Event()
        self._threads = []
        self._capture_done = threading.Event()
        self._source = None
        self._target_hwnd = None
        self._session_seq = 0
        self._session_id = "obs-0"
        self._frame_seq = 0
        self._latest_frame = None
        self._latest_captured_at = None
        self._latest_jpeg = None
        self._jpeg_seq = 0
        self._stream_stamps = deque(maxlen=90)
        self._jpeg_captured_at = None
        self._detector_cache = None
        self._perception_status = "idle"
        self._perception_error = None
        self._stage_ms = {name: deque(maxlen=40) for name in (
            "preprocessing", "onnx", "postprocessing", "hud", "tracking", "reconstruction", "observationAge")}
        self._match_id = None
        self._match_counter = 0
        self._pending_detection = 0
        self._status = "idle"
        self._message = "Real-game observation is off."
        self._config = {
            "kind": "window",
            "window": "",
            "recording": "",
            "detector": "auto",
            "detectionFps": 5.0,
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
                    if float(self._config.get("detectionFps") or 0.0) <= 2.0:
                        self._config["detectionFps"] = 5.0
                    if is_excluded_window_title(self._config.get("window", "")):
                        self._config["window"] = ""
        except Exception:
            pass

        self._active_config = None
        self._screen = "unknown"
        self._in_match = False
        self._match_state = None
        self._tower_hp = None
        self._clock_tracker = MatchClockTracker()
        self._trained_deck = {int(c) for c in SHIPPED_DECK}
        self._card_detector = None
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
        self._hand_backend = "crbab"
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
        self._minimized = False
        self._window_idle = False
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
            config = self._active_config or self._config
            frame_age = None
            if self._latest_captured_at is not None:
                frame_age = (now - self._latest_captured_at) * 1000.0
            with self._jpeg_cond:
                jpeg_avail = self._status != "error" and self._latest_jpeg is not None
                jpeg_seq = self._jpeg_seq
                stream_fps = self._fps(self._stream_stamps)
                stream_age = (now - self._jpeg_captured_at) * 1000 if self._jpeg_captured_at is not None else None
            stalled = bool(
                self._status in ("live", "replay")
                and (self._minimized or self._black or (
                    frame_age is not None and frame_age > 3500 and not self._window_idle))
            )
            last_frame_at = None
            if self._last_frame_epoch is not None:
                last_frame_at = time.strftime(
                    "%H:%M:%S", time.localtime(self._last_frame_epoch))
                last_frame_at += f".{int((self._last_frame_epoch % 1) * 1000):03d}"
            env_kind = ("recorded-replay-analysis"
                        if config.get("kind") == "recording"
                        else "official-game-read-only")
            stale = bool(
                self._status == "live"
                and frame_age is not None and frame_age > 2000.0
                and not self._window_idle and not self._minimized
            )
            return {
                "sessionId": self._session_id,
                "matchId": self._match_id,
                "status": self._status,
                "message": self._message,
                "mode": "observation" if self._status not in ("idle", "stopped", "error") else "idle",
                "environment": env_kind,
                "executionTarget": "none (read-only observation)",
                "config": dict(config),
                "screen": self._screen,
                "inMatch": self._in_match,
                "result": self._result,
                "video": {
                    "available": jpeg_avail,
                    "width": self._video_width, "height": self._video_height,
                    "fps": round(stream_fps, 1),
                    "frameAgeMs": round(stream_age, 1) if stream_age is not None else None,
                    "frames": self._frame_count, "dropped": self._drop_count,
                    "seq": jpeg_seq, "stalled": stalled,
                    "stale": stale,
                    "ended": self._status == "replay_end",
                    "minimized": self._minimized,
                    "windowIdle": self._window_idle,
                    "black": self._black, "lastFrameAt": last_frame_at,
                    "wallTimeMs": self._last_wall_ms,
                    "fpsTarget": float(config.get("videoFps") or 30),
                },
                "capture": {
                    "latencyMs": round(self._median(self._capture_latencies), 1)
                    if self._capture_latencies else None,
                    "fps": round(self._fps(self._capture_stamps), 1),
                    "frameAgeMs": round(frame_age, 1) if frame_age is not None else None,
                    "source": self._source_label(),
                },
                "detection": {
                    "backend": self._actual_backend,
                    "handBackend": self._hand_backend,
                    "fps": round(self._fps(self._detect_stamps), 1),
                    "latencyMs": round(self._median(self._detect_latencies), 1)
                    if self._detect_latencies else None,
                    "count": self._detections,
                    "unsupported": list(self._unsupported)[:8],
                    "status": self._perception_status,
                    "error": self._perception_error,
                    "stageMedianMs": {name: round(self._median(samples), 2) if samples else None
                                      for name, samples in self._stage_ms.items()},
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
        config = self._active_config or self._config
        if config["kind"] == "recording":
            return config.get("recording") or "recording"
        return config.get("window") or "window"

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
        with self._jpeg_cond:
            return self._latest_jpeg if self._status != "error" else None

    def stream_state(self):
        with self._lock:
            return self._session_id, self._status

    def _wake_streams(self):
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()

    def wait_jpeg(self, last_seq: int | None = None, timeout: float = 0.5, *, session_id=None):
        """Wait for a newer encoded JPEG, or return current after timeout."""
        deadline = time.perf_counter() + timeout
        with self._jpeg_cond:
            while not self._stop.is_set():
                if self._status == "error" or (session_id is not None and session_id != self._session_id):
                    return None, self._jpeg_seq
                if self._latest_jpeg is not None and (
                        last_seq is None or self._jpeg_seq != last_seq):
                    return self._latest_jpeg, self._jpeg_seq
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return self._latest_jpeg, self._jpeg_seq
                self._jpeg_cond.wait(min(0.1, remaining))
            if self._status != "replay_end":
                return None, self._jpeg_seq
            return self._latest_jpeg, self._jpeg_seq

    def config(self):
        with self._lock:
            return dict(self._config)

    def set_config(self, options):
        with self._lock:
            for key in self._config:
                if key in options:
                    val = options[key]
                    self._config[key] = val
            try:
                self._config_path.parent.mkdir(parents=True, exist_ok=True)
                self._config_path.write_text(
                    json.dumps(self._config, indent=2), encoding="utf-8")
            except Exception:
                pass
            return dict(self._config)

    # ---------------------------------------------------------------- control
    def start(self, options=None):
        options = options or {}
        with self._lock:
            if any(thread.is_alive() for thread in self._threads):
                return False, "observation is already running"
            config = {key: options.get(key, value) for key, value in self._config.items()}
            if config["kind"] not in ("window", "recording") or config["detector"] not in ("auto", "original", "pbatch"):
                return False, "Select a valid source kind and detector."
            if config["kind"] == "window" and config.get("window") and is_excluded_window_title(str(config["window"])):
                return False, "Select a game window from Refresh Sources."
            try:
                config["windowHwnd"] = int(options["windowHwnd"]) if options.get("windowHwnd") else None
                for key, bounds in {"detectionFps": (0.25, 15), "videoFps": (1, 60),
                                    "playbackSpeed": (0.25, 8), "videoWidth": (0, 1920)}.items():
                    config[key] = float(config[key])
                    if not bounds[0] <= config[key] <= bounds[1]:
                        return False, f"{key} is outside the supported range."
            except (TypeError, ValueError, OverflowError):
                return False, "Capture settings include an invalid numeric value."
            self.set_config({key: config[key] for key in self._config})
            self._active_config = config
            self._stop = threading.Event()
            self._session_seq += 1
            self._session_id = f"obs-{self._session_seq}"
            self._match_id = None
            self._match_counter = 0
            self._status = "connecting"
            self._perception_status = "starting"
            self._perception_error = None
            self._message = "Opening the capture source…"
            self._capture_done.clear()
            self._target_hwnd = None
            self._frame_seq = 0
            self._latest_captured_at = None
            self._screen = "unknown"
            self._in_match = False
            self._match_state = None
            self._tower_hp = None
            self._clock_tracker.reset()
            self._match_t0 = None
            self._opponent = None
            self._cycle.reset()
            self._tracks = _Tracks()
            self._tower_prev = {}
            self._result = None
            self._minimized = False
            self._window_idle = False
            self._black = False
            self._black_frames = 0
            self._stalled_since = None
            self._units = []
            self._towers = []
            self._hand = []
            self._elixir = 0.0
            self._timer = {"secondsRemaining": 180.0, "elapsed": 0.0, "estimated": True}
            self._decision = None
            self._hidden = None
            self._observation = self._empty_observation()
            self._decisions.clear()
            self._decision_count = 0
            self._policy_latencies.clear()
            self._commentary.clear()
            with self._jpeg_cond:
                self._latest_jpeg = None
                self._jpeg_seq += 1
                self._stream_stamps.clear()
                self._jpeg_captured_at = None
            with self._frame_cond:
                self._latest_frame = None
            self._latest_captured_at = None
            self._video_width = self._video_height = 0
            self._capture_stamps.clear()
            self._detect_stamps.clear()
            self._detect_latencies.clear()
            for samples in self._stage_ms.values():
                samples.clear()
            self._started_at = None
            self._last_frame_epoch = None
            self._last_wall_ms = None
            self._actual_backend = "—"
            self._hand_backend = "—"
            self._capture_latencies.clear()
            self._frame_count = 0
            self._drop_count = 0
            self._detections = 0
            self._unsupported = []
            self._comment("session",
                          "Observation session opening. No game input will be sent.",
                          "system")
            thread = threading.Thread(target=self._run, args=(config,),
                                      name="vision-capture", daemon=True)
            self._threads = [thread]
            thread.start()
        return True, "observation starting"

    def stop(self):
        with self._lock:
            if not self._threads and self._status in ("idle", "stopped"):
                return True, "observation already idle"
        self._stop.set()
        self._wake_streams()
        with self._lock:
            supervisor = self._threads[0] if self._threads else None
        if supervisor is not None and supervisor is not threading.current_thread():
            supervisor.join(timeout=4.0)
        with self._jpeg_cond:
            self._latest_jpeg = None
            self._jpeg_seq += 1
            self._stream_stamps.clear()
            self._jpeg_captured_at = None
            self._jpeg_cond.notify_all()
        with self._frame_cond:
            self._latest_frame = None
            self._frame_cond.notify_all()
        with self._lock:
            if any(thread.is_alive() for thread in self._threads):
                self._status = "stopping"
                self._message = "Waiting for the capture and perception workers to exit."
                return False, self._message
            self._source = None
            self._active_config = None
            self._target_hwnd = None
            self._threads = []
            self._status = "stopped"
            self._perception_status = "idle"
            self._perception_error = None
            self._match_id = None
            self._in_match = False
            self._screen = "unknown"
            self._minimized = False
            self._window_idle = False
            self._latest_captured_at = None
            self._video_width = self._video_height = 0
            self._units = []
            self._towers = []
            self._hand = []
            self._elixir = 0.0
            self._decision = None
            self._hidden = None
            self._decision_count = 0
            self._decisions.clear()
            self._policy_latencies.clear()
            self._detect_latencies.clear()
            self._detect_stamps.clear()
            self._capture_stamps.clear()
            self._capture_latencies.clear()
            self._observation = self._empty_observation()
            self._result = None
            self._detections = 0
            self._unsupported = []
            self._frame_count = self._drop_count = 0
            self._last_frame_epoch = self._last_wall_ms = None
            self._timer = {"secondsRemaining": None, "elapsed": None, "estimated": True}
            for samples in self._stage_ms.values():
                samples.clear()
            self._commentary.clear()
            self._message = "Observation stopped. No input was ever sent."
            self._comment("session", "Observation stopped. No input was sent.", "system")
        return True, "observation stopped"

    # ------------------------------------------------------------------- run
    def _resolve_window_target(self, requested_title: str, requested_hwnd=None) -> tuple[str, int | None]:
        candidates = discover_windows()
        title = (requested_title or "").strip()
        if requested_hwnd:
            candidates = [row for row in candidates if row["hwnd"] == requested_hwnd]
            if not candidates:
                raise RuntimeError("Selected game window closed. Refresh Sources and select it again.")
        if title:
            if is_excluded_window_title(title):
                raise RuntimeError(
                    "Refusing to capture the dashboard or browser window. "
                    "Select the Clash Royale game window instead.")
            matches = [row for row in candidates if row["title"].casefold() == title.casefold()]
            if len(matches) == 1:
                row = matches[0]
                if row.get("minimized"):
                    raise TimeoutError("The selected game window is minimized. Restore it and reconnect.")
                return row["title"], int(row["hwnd"])
            if matches:
                raise RuntimeError("Several windows share that title. Refresh Sources and select a specific window.")
            raise RuntimeError(
                f"Game window {title!r} not found. Refresh sources or open Clash Royale.")
        if not candidates:
            desktop = current_desktop_name()
            if desktop.casefold() not in ("default", "unknown", ""):
                raise RuntimeError(f"Capture unavailable on desktop {desktop!r}. Launch play.ps1 from regular Windows PowerShell.")
            raise RuntimeError(
                "No Clash Royale / emulator window found. Open the game "
                "or choose a recorded battle instead.")
        chosen = candidates[0]
        if chosen.get("minimized"):
            raise TimeoutError(
                f"Window {chosen['title']!r} is minimized. Restore it from the taskbar and reconnect.")
        return chosen["title"], int(chosen["hwnd"])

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
                self._target_hwnd = None
            else:
                title, hwnd = self._resolve_window_target(config.get("window") or "", config.get("windowHwnd"))
                config["window"] = title
                source = WindowCaptureProcess(title, hwnd)
                self._source_label_text = title
                self._target_hwnd = hwnd
            self._source = source
            if self._stop.is_set():
                source.close()
                return

            match_state = MatchState()
            match_state.on_change(self._on_match_change)
            self._match_state = match_state
            try:
                self._tower_hp = TowerHpTracker()
            except Exception:
                self._tower_hp = None

            with self._lock:
                self._status = "live" if config["kind"] == "window" else "replay"
                self._message = ("Capturing the game read-only." if config["kind"] == "window"
                                 else "Replaying the recorded battle read-only.")
                self._started_at = time.time()

            capture = threading.Thread(target=self._capture_loop,
                                       args=(source, config), name="vision-video",
                                       daemon=True)
            encoder = threading.Thread(target=self._encode_loop,
                                       args=(config,), name="vision-encode",
                                       daemon=True)
            def start_video():
                with self._lock:
                    self._threads.extend([capture, encoder])
                    capture.start()
                    encoder.start()

            if config["kind"] == "window":
                start_video()
            try:
                backend = config.get("detector") or "auto"
                if self._detector_cache and self._detector_cache[0] == backend:
                    _, detector, self._backend_name, self._hand_backend = self._detector_cache
                    self._card_detector = detector.card_detector
                else:
                    detector = self._make_detector(backend)
                    self._warmup_pipeline(detector)
                    self._detector_cache = (backend, detector, self._backend_name, self._hand_backend)
                self._reference = self._reference_stats()
                with self._lock:
                    self._actual_backend = self._backend_name
                    self._perception_status = "running"
            except Exception as exc:
                detector = None
                with self._lock:
                    self._perception_status = "error"
                    self._perception_error = str(exc)
                    self._comment("perception", f"Perception unavailable: {exc}", "system")
            if config["kind"] == "recording":
                start_video()
            if detector is not None:
                try:
                    self._perception_loop(detector, config)
                except Exception as exc:
                    with self._lock:
                        self._perception_status = "error"
                        self._perception_error = str(exc)
                        self._decision = None
                    detector = None
            if detector is None:
                while not self._stop.is_set() and not self._capture_done.wait(0.25):
                    pass
            self._stop.set()
            self._wake_streams()
            capture.join(timeout=2.0)
            encoder.join(timeout=2.0)
            with self._lock:
                if self._status not in ("error", "stopped"):
                    self._status = "replay_end" if config["kind"] == "recording" else "stopped"
                    self._message = ("Recording finished. Last board retained."
                                     if config["kind"] == "recording"
                                     else "Capture stopped.")
                if self._perception_status != "error":
                    self._perception_status = "stopped"
            self._wake_streams()
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._status = "error"
                    detail = str(exc).strip() or type(exc).__name__
                    self._message = f"Capture unavailable: {detail}"
                    self._comment("error", self._message, "system")
                self._wake_streams()
        finally:
            self._stop.set()
            self._wake_streams()
            if self._source is not None:
                self._source.close()

    def _on_match_change(self, in_match: bool):
        if in_match:
            wall_ms = self._last_wall_ms if self._last_wall_ms is not None else 0.0
            self._begin_match(wall_ms)
            if self._tower_hp is not None:
                self._tower_hp.reset()
            self._clock_tracker.reset()
        else:
            with self._lock:
                self._in_match = False
                self._hidden = None
                self._decision = None
                self._units = []
                self._hand = []
                if self._tower_hp is not None:
                    self._tower_hp.reset()
                self._clock_tracker.reset()
                self._comment("match", "Battle ended; LSTM state reset.", "system")

    def _warmup_pipeline(self, detector):
        try:
            card_table()
        except Exception:
            pass
        try:
            if hasattr(detector.unit_detector, "warmup"):
                detector.unit_detector.warmup()
            if hasattr(detector.card_detector, "warmup"):
                detector.card_detector.warmup()
            if self._tower_hp is None:
                try:
                    self._tower_hp = TowerHpTracker()
                except Exception:
                    self._tower_hp = None
            if self._opponent is None:
                self._opponent = OpponentStateEstimator()
                self._opponent.reset()
            if self.net is not None:
                dummy_obs = torch.zeros(1, OBSERVATION_SIZE, dtype=torch.float32,
                                        device=self.device)
                dummy_h = (torch.zeros(1, LSTM_HIDDEN, device=self.device),
                           torch.zeros(1, LSTM_HIDDEN, device=self.device))
                with torch.no_grad():
                    cl, ce, sm, _, hn = policy_head(self.net, dummy_obs, dummy_h)
                    greedy_from_logits(self.net, dummy_obs, cl, ce, sm, hn)
        except Exception:
            pass

    def _make_detector(self, backend):
        unit_detector = None
        name = "original"
        ort_threads = min(4, max(2, (os.cpu_count() or 4) // 3))
        if backend in ("pbatch", "auto"):
            try:
                from live.pbatch_tiles import PBatchTileDetector
                unit_detector = PBatchTileDetector(threads=ort_threads)
                name = "pbatch"
            except Exception as exc:
                if backend == "pbatch":
                    raise RuntimeError(f"PBatch detector unavailable: {exc}") from exc
        detector = Detector(DECK, onnx_cpu_threads=ort_threads, unit_detector=unit_detector)
        try:
            detector.card_detector = CardEmbedderHandDetector(threads=min(2, ort_threads))
            self._hand_backend = "card_embedder"
        except Exception:
            try:
                detector.card_detector = DeckHandDetector(list(DECK))
                self._hand_backend = "deck_pool"
            except Exception:
                self._hand_backend = "crbab"
        self._card_detector = detector.card_detector
        self._backend_name = name
        return detector

    def _capture_loop(self, source, config):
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
                        if delay > 0 and self._stop.wait(delay):
                            return
                        image = cv2.imread(str(source.directory / row["file"]), cv2.IMREAD_COLOR)
                        if image is None:
                            continue
                        captured_at = time.perf_counter()
                        self._publish_frame(image, captured_at, row["wall_time_ms"])
                    if not config.get("loop"):
                        return
                return

            last_paint = time.perf_counter()
            while not self._stop.is_set():
                frame = source.read_new(timeout_s=0.05)
                if frame is None:
                    if getattr(source, "closed", False) or not getattr(source, "window_exists", True):
                        with self._lock:
                            self._status = "error"
                            self._message = ("The game window closed or stopped rendering. "
                                             "Reopen it and connect again.")
                            self._comment("capture", self._message, "system")
                        self._wake_streams()
                        break
                    if getattr(source, "is_minimized", False):
                        with self._lock:
                            if not self._minimized:
                                self._minimized = True
                                self._window_idle = False
                                self._message = ("The game window is minimized. Restore it from "
                                                 "the taskbar to resume capture.")
                                self._comment("capture", self._message, "system")
                        continue
                    waited = time.perf_counter() - last_paint
                    if waited > 1.5:
                        with self._lock:
                            self._minimized = False
                            if not self._window_idle:
                                self._window_idle = True
                            if waited > 2.5 and not self._black:
                                self._message = ("Capturing the game read-only (window idle — "
                                                 "waiting for game repaint).")
                    continue
                last_paint = time.perf_counter()
                captured_at = frame.captured_at or last_paint
                self._publish_frame(frame.image, captured_at, frame.wall_time_ms)
                with self._lock:
                    self._minimized = False
                    self._window_idle = False
                    if self._stalled_since is not None and not self._black:
                        self._stalled_since = None
                    if not self._black:
                        self._message = "Capturing the game read-only."
        except Exception as exc:
            if not self._stop.is_set():
                with self._lock:
                    self._status = "error"
                    self._message = f"Capture failed: {type(exc).__name__}: {exc}"
                    self._comment("error", self._message, "system")
                self._wake_streams()
            self._stop.set()
        finally:
            self._capture_done.set()
            self._wake_streams()

    def _publish_frame(self, image, captured_at, wall_time_ms):
        # WGC can deliver an all-black surface for a minimized surface on some
        # drivers. Treat five consecutive black frames as a visible fault rather
        # than silently streaming black video.
        try:
            mean = float(image[::8, ::8, :3].mean())
        except Exception:
            mean = 255.0
        now = time.perf_counter()
        with self._lock:
            self._frame_count += 1
            seq = self._frame_seq + 1
            self._frame_seq = seq
            self._video_height, self._video_width = image.shape[:2]
            self._capture_stamps.append(now)
            self._capture_latencies.append((now - captured_at) * 1000.0)
            self._latest_captured_at = captured_at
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
        with self._frame_cond:
            self._latest_frame = (captured_at, image, wall_time_ms, seq)
            self._frame_cond.notify_all()

    def _encode_loop(self, config):
        video_fps = max(1.0, float(config.get("videoFps") or 30))
        min_interval = 1.0 / video_fps
        last_seq = 0
        last_encode = 0.0
        while not self._stop.is_set():
            image = None
            seq = last_seq
            with self._frame_cond:
                while not self._stop.is_set():
                    latest = self._latest_frame
                    now = time.perf_counter()
                    if latest is not None and latest[3] != last_seq:
                        elapsed = now - last_encode
                        if elapsed >= min_interval:
                            captured_at, image = latest[:2]
                            seq = latest[3]
                            break
                        self._frame_cond.wait(min_interval - elapsed)
                        continue
                    if self._capture_done.is_set():
                        return
                    self._frame_cond.wait(0.25)
            if self._stop.is_set():
                return
            if image is not None:
                last_encode = time.perf_counter()
                self._encode(image, config, captured_at)
                last_seq = seq

    def _encode(self, image, config, captured_at=None):
        width = int(config.get("videoWidth") or 0)
        target_w = width if width > 0 else 720
        frame = image
        if image.shape[1] > target_w:
            scale = target_w / float(image.shape[1])
            frame = cv2.resize(image, (target_w, max(1, int(round(image.shape[0] * scale)))),
                               interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok:
            with self._jpeg_cond:
                self._latest_jpeg = encoded.tobytes()
                self._jpeg_seq += 1
                now = time.perf_counter()
                self._jpeg_captured_at = now if captured_at is None else captured_at
                self._stream_stamps.append(now)
                self._jpeg_cond.notify_all()

    # -------------------------------------------------------------- perception
    def _perception_loop(self, detector, config):
        period = 1.0 / max(0.25, float(config.get("detectionFps") or 2.0))
        last_started = 0.0
        last_seq = 0
        while not self._stop.is_set():
            item = None
            with self._frame_cond:
                while not self._stop.is_set():
                    latest = self._latest_frame
                    now = time.perf_counter()
                    if latest is not None and latest[3] != last_seq:
                        since = now - last_started
                        if since >= period:
                            item = latest
                            break
                        self._frame_cond.wait(min(0.2, period - since))
                        continue
                    if self._capture_done.is_set():
                        return
                    self._frame_cond.wait(0.25)
            if item is None or self._stop.is_set():
                return
            last_started = time.perf_counter()
            captured_at, image, wall_ms, seq = item
            last_seq = seq
            self._process_frame(detector, image, wall_ms, captured_at, seq)

    def _process_frame(self, detector, image, wall_ms, captured_at, frame_seq=0):
        started = time.perf_counter()
        small_bgr = cv2.resize(image, (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT),
                               interpolation=cv2.INTER_AREA)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
        small_pil = Image.fromarray(small_rgb)
        screen = detector.screen_detector.run(small_pil)
        preprocess_done = time.perf_counter()
        screen_name = screen.name
        state = None
        unsupported = []
        unit_stage = {}
        if screen_name == "in_game":
            if hasattr(detector.card_detector, "warmup"):
                cards, ready = detector.card_detector.run(small_rgb)
            else:
                cards, ready = detector.card_detector.run(small_pil)
            unit_started = time.perf_counter()
            if hasattr(detector.unit_detector, "warmup"):
                allies, enemies = detector.unit_detector.run(small_rgb)
            else:
                allies, enemies = detector.unit_detector.run(small_pil)
            unit_ms = (time.perf_counter() - unit_started) * 1000
            unit_stage = getattr(detector.unit_detector, "last_timings", {})
            numbers = detector.number_detector.run(small_pil)
            state = State(allies, enemies, numbers, cards, ready, screen)
            unsupported = list(getattr(detector.unit_detector, "last_unsupported", ()))[:10]
        detect_ms = (time.perf_counter() - started) * 1000.0

        prev_in_match = self._in_match
        in_match = (self._match_state.update(screen_name, wall_time_ms=wall_ms)
                    if self._match_state is not None
                    else (screen_name == "in_game"))

        with self._lock:
            self._screen = screen_name
            self._detections = len(state.allies) + len(state.enemies) if state else 0
            self._unsupported = unsupported
            self._detect_stamps.append(time.perf_counter())
            self._stage_ms["preprocessing"].append((preprocess_done - started) * 1000)
            if state is not None:
                self._detect_latencies.append(detect_ms)
                self._stage_ms["hud"].append(max(0, detect_ms - (preprocess_done - started) * 1000 - unit_ms))
                for name, value in unit_stage.items():
                    self._stage_ms[name].append(value)
            if screen_name in ("end_of_game", "bypass_end_of_game"):
                self._result = "Result screen detected"
                if prev_in_match and not in_match:
                    self._comment("match", "Result screen detected.", "observed")
            elif screen_name == "lobby":
                self._result = None

        if not in_match or state is None:
            with self._lock:
                self._units = []
                self._hand = []
                self._decision = None
                if screen_name == "lobby":
                    self._towers = []
                    self._elixir = 0.0
                    self._timer = {"secondsRemaining": None, "elapsed": None, "estimated": True}
                    self._observation = self._empty_observation()
            return

        reconstruction_started = time.perf_counter()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        fallback_elapsed = max(0.0, (wall_ms - self._match_t0) / 1000.0) if self._match_t0 is not None else 0.0
        timer = self._clock_tracker.update(image, wall_ms, fallback_elapsed=fallback_elapsed)
        elapsed = float(timer["elapsed"])
        tick = int(round(elapsed * 10))
        phase = self._phase(elapsed)
        gs, _report = build_game_state(
            state, rgb, small_rgb, seconds_elapsed=elapsed,
            phase=phase, frame_index=int(wall_ms), wall_time_ms=wall_ms,
            tower_hp=self._tower_hp)
        if self._tower_hp is not None and rgb.shape[:2] != (TEMPLATE_FRAME_SIZE[1], TEMPLATE_FRAME_SIZE[0]):
            aspect = rgb.shape[1] / max(1.0, rgb.shape[0])
            if 0.48 <= aspect <= 0.65:
                tower_rgb = cv2.resize(rgb, TEMPLATE_FRAME_SIZE, interpolation=cv2.INTER_AREA)
                fallback = {k: getattr(gs, k) for k in self._tower_hp.boxes}
                gs = replace(gs, **self._tower_hp.read(tower_rgb, fallback))

        tracking_started = time.perf_counter()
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
        tracking_done = time.perf_counter()
        towers = self._tower_payload(gs)
        hand = self._hand_payload(gs)
        obs_vec = encode(gs, opponent_plays=self._cycle.plays)
        observation = self._observation_payload(gs, raw, obs=obs_vec)
        with self._lock:
            self._stage_ms["tracking"].append((tracking_done - tracking_started) * 1000)
            self._stage_ms["reconstruction"].append((tracking_started - reconstruction_started + time.perf_counter() - tracking_done) * 1000)
            self._stage_ms["observationAge"].append((time.perf_counter() - captured_at) * 1000)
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
        self._maybe_decide(gs, now, obs=obs_vec, frame_seq=frame_seq,
                           captured_at=captured_at, vision_ms=detect_ms, hand_cards=hand)

    def _begin_match(self, wall_ms):
        with self._lock:
            self._match_t0 = wall_ms
            self._clock_tracker.reset()
            self._in_match = True
            self._tower_prev = {}
            self._hidden = None
            self._last_decision_at = 0.0
            self._decision = None
            self._match_counter += 1
            self._match_id = f"{self._session_id}-match-{self._match_counter}"
            self._decision_count = 0
            self._decisions.clear()
            self._policy_latencies.clear()
            self._tracks = _Tracks()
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

    def _hand_payload(self, gs):
        reads = getattr(self._card_detector, "last_reads", None) or ()
        hand = []
        for idx, cid in enumerate(gs.my_hand):
            read = reads[idx + 1] if len(reads) > idx + 1 else None
            raw_name = read.card.name if read is not None else ""
            score = round(float(read.score), 3) if read is not None else None
            if cid is not None and int(cid) >= 0:
                info = dict(card_info(int(cid)))
                in_deck = int(cid) in self._trained_deck
                info["inDeck"] = in_deck
                info["supported"] = in_deck
                info["detectedName"] = raw_name or info["name"]
                if score is not None:
                    info["score"] = score
                hand.append(info)
            elif raw_name and raw_name != "blank":
                hand.append({
                    "id": -1,
                    "name": self._pretty(raw_name),
                    "cost": int(getattr(read.card, "cost", 0) or 0) if read is not None else 0,
                    "inDeck": False,
                    "supported": False,
                    "detectedName": raw_name,
                    "score": score,
                })
            else:
                hand.append({
                    "id": -1,
                    "name": "Empty / Cycling" if raw_name == "blank" else "Unknown",
                    "cost": 0,
                    "inDeck": False,
                    "supported": False,
                    "detectedName": raw_name or "blank",
                    "score": score,
                })
        return hand

    def _observation_payload(self, gs, raw, obs=None):
        if obs is None:
            obs = encode(gs, opponent_plays=self._cycle.plays)
        finite = bool(np.isfinite(obs).all())
        nonzero = int(np.count_nonzero(obs))
        hand_ids = [int(c) for c in gs.my_hand if c is not None and int(c) >= 0]
        off_deck = sum(1 for c in hand_ids if c not in self._trained_deck)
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
        if off_deck:
            flags.append(f"{off_deck}_off_deck_card(s)")
        if self._unsupported:
            flags.append("unsupported_detected_classes")
        if tower_measured < 6:
            flags.append(f"{6 - tower_measured}_tower_hp_unmeasured")
        checks = [
            {"name": "Observation length", "ok": obs.size == OBSERVATION_SIZE,
             "detail": f"{obs.size:,} / {OBSERVATION_SIZE:,} floats"},
            {"name": "Finite values", "ok": finite,
             "detail": "all values finite" if finite else "non-finite value present"},
            {"name": "Hand identified", "ok": unknown == 0,
             "detail": f"{len(hand_ids)}/4 slots identified"},
            {"name": "Trained deck match", "ok": off_deck == 0,
             "detail": "matches checkpoint deck" if off_deck == 0
             else f"{off_deck}/4 off-deck card(s) — shadow only"},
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
            "handIdentified": len(hand_ids), "offDeckSlots": off_deck,
            "towerMeasured": tower_measured,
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

    def _maybe_decide(self, gs, now, *, obs=None, frame_seq=0, captured_at=None, vision_ms=None, hand_cards=None):
        if self.net is None:
            return
        with self._lock:
            if now - self._last_decision_at < 0.25:
                return
            self._last_decision_at = now
            hidden = self._hidden
        if hidden is None:
            hidden = tuple(torch.zeros(1, LSTM_HIDDEN, device=self.device) for _ in range(2))
        if obs is None:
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
            if hand_cards is None:
                hand_cards = self._hand_payload(gs)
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
            chosen_name = "Wait" if wait else (hand_cards[slot]["name"] if slot < len(hand_cards) else "Unknown")
            decision = {
                "id": self._decision_count + 1,
                "sessionId": self._session_id,
                "frameId": int(frame_seq),
                "observationTimestamp": round(float(gs.wall_time_ms), 1),
                "at": time.strftime("%H:%M:%S"),
                "tick": int(round(gs.seconds_elapsed * 10)),
                "cardName": chosen_name,
                "cardId": None if wait or chosen_id < 0 else chosen_id,
                "x": round(float(x), 2), "y": round(float(y), 2),
                "tile": None if wait else [round(float(x), 2), round(float(y), 2)],
                "slot": None if wait else slot,
                "wait": wait,
                "stateValue": round(float(value.item()), 4),
                "inferenceMs": round(inference_ms, 3),
                "visionMs": round(float(vision_ms), 2) if vision_ms is not None else None,
                "totalMs": round((float(vision_ms) if vision_ms is not None else 0.0) + inference_ms, 2),
                "probability": round(float(probs[slot]), 5) if slot < len(probs) else 0.0,
                "policy": policy, "hand": hand_cards,
                "shadow": True, "executionAllowed": False,
                "executionStatus": "read-only: official input disabled",
            }
            with self._lock:
                age_ms = (time.perf_counter() - captured_at) * 1000 if captured_at is not None else None
                valid, reasons = validate_live_decision(
                    decision, gs, observation=self._observation, in_match=self._in_match,
                    screen=self._screen, match_age_ms=age_ms)
                decision.update(captureAgeMs=round(age_ms, 1) if age_ms is not None else None,
                                valid=valid, validation=reasons, matchId=self._match_id)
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
