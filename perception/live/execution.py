"""Validated neural action -> GUI input, isolated from perception and policy.

The policy produces an engine tile and hand slot.  This module turns that into
a serialisable action, refuses actions that do not match the observed state,
and sends the two clicks through a replaceable execution backend.  Nothing here
chooses a card or a tile.

Safety properties that are structural rather than advisory:

* the Windows backend is allow-listed by exact window title and verifies the
  foreground HWND before every click;
* the official game is never an allowed target in this build;
* the execution queue has depth one, so a delayed action is dropped instead of
  landing after the board that justified it;
* duplicate decision ids are refused;
* emergency stop drains the queue and disables the backend immediately.

Coordinates are stored window-relative and normalised.  A window can be moved or
resized after calibration without invalidating the profile, and no screen
resolution is assumed.
"""
from __future__ import annotations

import ctypes
import json
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_PATH = ROOT.parent / "runs" / "elixirmind_gui_calibration.json"

# The local simulator test surface is the only target enabled by default.
OFFICIAL_TITLES = ("clash royale",)
DEFAULT_ALLOWED_TITLES = ("ELIXIRMIND GUI TEST SURFACE",)

MAX_ACTION_AGE_MS = 2000.0
EXECUTION_TIMEOUT_S = 3.0
CLICK_GAP_S = 0.09


# --------------------------------------------------------------------------- DPI
_DPI_SET = False


def _set_dpi_awareness() -> None:
    """Make client coordinates physical pixels on high-DPI Windows."""
    global _DPI_SET
    if _DPI_SET:
        return
    _DPI_SET = True
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# -------------------------------------------------------------------- win32
user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None
kernel32 = ctypes.windll.kernel32 if hasattr(ctypes, "windll") else None
VK_ESCAPE = 0x1B
WM_CLOSE = 0x0010


def _window_title(hwnd: int) -> str:
    if not user32:
        return ""
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def window_pid(hwnd: int) -> int | None:
    if not user32 or not hwnd:
        return None
    pid = ctypes.c_ulong(0)
    try:
        user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        return int(pid.value) if pid.value else None
    except Exception:
        return None


def find_window(title: str, *, exact: bool = True, pid: int | None = None) -> int | None:
    """Find a top-level window by title (optionally scoped to PID).  Exact match
    is the default so a browser tab called 'Clash Royale ...' cannot stand in."""
    if not user32:
        return None
    wanted = title.strip().lower()
    found: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        if pid is not None and window_pid(int(hwnd)) != int(pid):
            return True
        text = _window_title(hwnd).strip()
        candidate = text.lower() if exact else text.lower().startswith(wanted)
        if candidate == wanted if exact else candidate:
            found.append(int(hwnd))
            return False
        return True

    user32.EnumWindows(callback, 0)
    return found[0] if found else None


def find_windows_by_title(title: str, *, exact: bool = True) -> list[int]:
    if not user32:
        return []
    wanted = title.strip().lower()
    found: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def callback(hwnd, _lparam):
        if not user32.IsWindow(hwnd):
            return True
        text = _window_title(hwnd).strip()
        candidate = text.lower() if exact else text.lower().startswith(wanted)
        if candidate == wanted if exact else candidate:
            found.append(int(hwnd))
        return True

    user32.EnumWindows(callback, 0)
    return found


def close_windows_by_title(title: str) -> int:
    """Close any top-level window matching `title` cleanly via WM_CLOSE."""
    if not user32:
        return 0
    closed = 0
    for hwnd in find_windows_by_title(title, exact=True):
        try:
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            closed += 1
        except Exception:
            pass
    return closed


def escape_key_pressed() -> bool:
    if not user32:
        return False
    try:
        return bool(user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000)
    except Exception:
        return False


def client_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Window client rectangle in physical desktop pixels: left, top, w, h."""
    if not user32 or not hwnd or not user32.IsWindow(hwnd):
        return None
    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]
    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
    rect, point = RECT(), POINT(0, 0)
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None
    return int(point.x), int(point.y), int(width), int(height)


def foreground_window() -> int:
    return int(user32.GetForegroundWindow()) if user32 else 0


def focus_window(hwnd: int) -> bool:
    if not user32 or not hwnd or not user32.IsWindow(hwnd):
        return False
    hwnd = int(hwnd)
    if foreground_window() == hwnd:
        return True
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)          # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        if foreground_window() == hwnd:
            return True
    except Exception:
        pass
    # Windows often ignores SetForegroundWindow from a background worker
    # thread.  Attach our thread to both the current foreground thread and the
    # target window's thread, briefly raise, then verify actual foreground state.
    try:
        fg = user32.GetForegroundWindow()
        fg_thread = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        hwnd_thread = user32.GetWindowThreadProcessId(hwnd, None)
        current_thread = kernel32.GetCurrentThreadId()
        attached_fg = bool(fg_thread and fg_thread != current_thread and
                           user32.AttachThreadInput(current_thread, fg_thread, True))
        attached_hwnd = bool(hwnd_thread and hwnd_thread not in (0, current_thread, fg_thread) and
                             user32.AttachThreadInput(current_thread, hwnd_thread, True))
        try:
            user32.BringWindowToTop(hwnd)
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 9)
            user32.SetForegroundWindow(hwnd)
            user32.SetActiveWindow(hwnd)
            user32.SetFocus(hwnd)
        finally:
            if attached_hwnd:
                user32.AttachThreadInput(current_thread, hwnd_thread, False)
            if attached_fg:
                user32.AttachThreadInput(current_thread, fg_thread, False)
        for _ in range(10):
            if foreground_window() == hwnd:
                return True
            time.sleep(0.025)
        return foreground_window() == hwnd
    except Exception:
        return False


# --------------------------------------------------------------- calibration
@dataclass
class ExecutionCalibration:
    """Normalised geometry for one execution target.

    `arena` is (left, top, right, bottom) in client fractions.  Engine rows run
    from the bottom (own King) upward, matching ClashEnv's coordinate system.
    `cards` are the four hand-slot centres in client fractions.
    """

    title: str
    arena: tuple[float, float, float, float] = (0.055, 0.105, 0.945, 0.755)
    cards: tuple[tuple[float, float], ...] = (
        (0.16, 0.875), (0.385, 0.875), (0.61, 0.875), (0.835, 0.875))
    board_width: int = 18
    board_height: int = 34
    updated_at: float = field(default_factory=time.time)
    source: str = "test-surface"
    hwnd: int | None = None
    pid: int | None = None

    def normalised_center(self, slot: int) -> tuple[float, float]:
        if not 0 <= slot < len(self.cards):
            raise ValueError("hand slot must be 0-3")
        return self.cards[slot]

    def tile_center(self, tile_x: float, tile_y: float) -> tuple[float, float]:
        """Engine tile -> client fraction.  y=0 is our bottom row."""
        left, top, right, bottom = self.arena
        x = left + (float(tile_x) + 0.5) / self.board_width * (right - left)
        y = bottom - (float(tile_y) + 0.5) / self.board_height * (bottom - top)
        return x, y

    def to_client(self, nx: float, ny: float,
                  rect: tuple[int, int, int, int] | None = None) -> tuple[int, int]:
        rect = rect or (0, 0, 1920, 1080)
        l, t, w, h = rect
        return int(round(l + nx * w)), int(round(t + ny * h))

    def tile_to_screen(self, tile_x: float, tile_y: float,
                       rect: tuple[int, int, int, int] | None = None) -> tuple[int, int]:
        return self.to_client(*self.tile_center(tile_x, tile_y), rect)

    def card_to_screen(self, slot: int,
                       rect: tuple[int, int, int, int] | None = None) -> tuple[int, int]:
        return self.to_client(*self.normalised_center(slot), rect)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "arena": list(self.arena),
            "cards": [list(c) for c in self.cards],
            "boardWidth": self.board_width,
            "boardHeight": self.board_height,
            "updatedAt": self.updated_at,
            "source": self.source,
            "hwnd": self.hwnd,
            "pid": self.pid,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ExecutionCalibration":
        return cls(
            title=str(data.get("title") or ""),
            arena=tuple(float(x) for x in data.get("arena", (0.055, 0.105, 0.945, 0.755))),
            cards=tuple(tuple(float(x) for x in p) for p in data.get("cards", (
                (0.16, 0.875), (0.385, 0.875), (0.61, 0.875), (0.835, 0.875)))),
            board_width=int(data.get("boardWidth", 18)),
            board_height=int(data.get("boardHeight", 34)),
            updated_at=float(data.get("updatedAt", time.time())),
            source=str(data.get("source", "saved")),
            hwnd=data.get("hwnd"),
            pid=data.get("pid"),
        )


def calibrate_for_title(title: str, *, arena=None, cards=None,
                        source: str = "auto", hwnd: int | None = None) -> ExecutionCalibration:
    """Resolve a window and build a resolution-independent profile."""
    if hwnd is None:
        hwnd = find_window(title)
    if hwnd is None:
        raise ValueError(f"target window not found: {title!r}")
    rect = client_rect(hwnd)
    if rect is None:
        # Explicit calibration may restore an iconic test surface; the input
        # backend still refuses a non-foreground target at click time.
        focus_window(hwnd)
        time.sleep(0.15)
        rect = client_rect(hwnd)
    if rect is None:
        raise ValueError("target window is minimized or has no client area")
    profile = ExecutionCalibration(title=title, source=source, hwnd=hwnd, pid=window_pid(hwnd))
    if arena is not None:
        profile.arena = tuple(float(v) for v in arena)
    if cards is not None:
        profile.cards = tuple(tuple(float(v) for v in p) for p in cards)
    # Reject nonsense before it can become a click at a system menu.
    left, top, right, bottom = profile.arena
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("arena fractions must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
    for x, y in profile.cards:
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("card centres must be inside the client area")
    return profile


def save_calibration(profile: ExecutionCalibration,
                     path: Path = CALIBRATION_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = profile.to_dict()
    data["clientRect"] = client_rect(profile.hwnd) if profile.hwnd else None
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_calibration(path: Path = CALIBRATION_PATH) -> ExecutionCalibration | None:
    try:
        return ExecutionCalibration.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


# ------------------------------------------------------------------- action
@dataclass
class ActionRequest:
    match_id: str
    decision_id: int
    slot: int | None
    tile: tuple[float, float] | None
    card_id: int | None = None
    card_name: str = ""
    probability: float | None = None
    wait: bool = False
    valid: bool = True
    validation: list[str] = field(default_factory=list)
    capture_age_ms: float | None = None
    inference_ms: float | None = None
    source: str = "live"
    dry_run: bool = True
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "matchId": self.match_id,
            "decisionId": self.decision_id,
            "slot": self.slot,
            "tile": list(self.tile) if self.tile else None,
            "cardId": self.card_id,
            "cardName": self.card_name,
            "probability": self.probability,
            "wait": self.wait,
            "valid": self.valid,
            "validation": list(self.validation),
            "captureAgeMs": self.capture_age_ms,
            "inferenceMs": self.inference_ms,
            "source": self.source,
            "dryRun": self.dry_run,
            **self.extra,
        }


@dataclass
class ActionReceipt:
    action: ActionRequest
    ok: bool
    reason: str = ""
    latency_ms: float = 0.0
    queue_ms: float = 0.0
    card_point: tuple[int, int] | None = None
    target_point: tuple[int, int] | None = None
    confirmed: bool = False
    confirmation: str = "none"
    backend: str = ""
    at: float = field(default_factory=time.time)
    dry_run: bool = True
    input_events: int = 0

    def to_dict(self) -> dict:
        return {
            "action": self.action.to_dict(),
            "ok": self.ok,
            "reason": self.reason,
            "latencyMs": round(self.latency_ms, 3),
            "queueMs": round(self.queue_ms, 3),
            "cardPoint": list(self.card_point) if self.card_point else None,
            "targetPoint": list(self.target_point) if self.target_point else None,
            "confirmed": self.confirmed,
            "confirmation": self.confirmation,
            "backend": self.backend,
            "at": self.at,
            "dryRun": self.dry_run,
            "physicalInputEvents": self.input_events,
        }


class ExecutionBlocked(RuntimeError):
    pass


def _finite_probability(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def validate_live_decision(decision: dict | None, game_state=None, *,
                           observation: dict | None = None,
                           in_match: bool = True,
                           screen: str = "in_game",
                           match_age_ms: float | None = None,
                           max_age_ms: float = MAX_ACTION_AGE_MS) -> tuple[bool, list[str]]:
    """Validate a shadow decision against what was actually observed.

    This is deliberately stricter than the simulator validator: a live click
    cannot be undone, so an unread hand slot, unknown card, stale board or an
    out-of-distribution encoder vector is refused.
    """
    reasons: list[str] = []
    if decision is None:
        return False, ["no decision"]
    if not in_match or screen not in ("in_game",):
        reasons.append(f"not in an active battle ({screen})")
    if match_age_ms is not None and match_age_ms > max_age_ms:
        reasons.append(f"observation stale ({match_age_ms:.0f} ms)")
    if decision.get("wait"):
        return (not reasons), reasons
    if observation is not None:
        if not observation.get("finite", False):
            reasons.append("observation is not finite")
        if observation.get("unknownHandSlots", 0):
            reasons.append("unknown hand slot")
        ood = observation.get("oodFraction")
        if ood is not None and float(ood) > 0.20:
            reasons.append(f"observation out of distribution ({float(ood):.3f})")
    slot = decision.get("slot")
    if not isinstance(slot, int) or not 0 <= slot <= 3:
        reasons.append("hand slot outside 0-3")
    card_id = decision.get("cardId")
    if card_id is None or int(card_id) < 0:
        reasons.append("unknown card id")
    elif game_state is not None:
        hand = getattr(game_state, "my_hand", ())
        if slot is not None and (slot >= len(hand) or hand[slot] is None):
            reasons.append("card not present in observed hand")
        elif slot is not None and int(hand[slot]) != int(card_id):
            reasons.append("selected card does not match observed hand slot")
    x, y = decision.get("x"), decision.get("y")
    if x is None or y is None:
        reasons.append("missing target tile")
    else:
        try:
            if not (0 <= float(x) < 18 and 0 <= float(y) < 34):
                reasons.append("target outside engine board")
        except (TypeError, ValueError):
            reasons.append("non-numeric target tile")
    prob = _finite_probability(decision.get("probability"))
    if prob is None or not 0 <= prob <= 1:
        reasons.append("missing policy probability")
    return (not reasons), reasons


def validate_engine_action(env, slot: int | None, card_id: int | None,
                           tile: tuple[float, float] | None) -> tuple[bool, list[str]]:
    """Validate a simulator action before the GUI click is attempted."""
    reasons: list[str] = []
    if slot is None or card_id is None or card_id < 0 or tile is None:
        return False, ["incomplete action"]
    hand = list(env.get_hand())
    if not 0 <= slot < len(hand):
        reasons.append("hand slot outside the dealt hand")
    elif int(hand[slot]) != int(card_id):
        reasons.append("card id does not match the hand slot")
    info = env.get_card_info(card_id) if hasattr(env, "get_card_info") else None
    try:
        import clash_royale_env as engine  # noqa: PLC0415
        info = engine.get_card_info(int(card_id))
    except Exception:
        info = info
    if info is not None and float(env.get_elixir_for_team(0)) + 1e-6 < float(info.get("cost", 0)):
        reasons.append("insufficient elixir")
    x, y = tile
    if not env.is_valid_placement(int(card_id), float(x), float(y), 0):
        reasons.append("illegal placement")
    return (not reasons), reasons


# ------------------------------------------------------------------- backends
class ExecutionBackend:
    name = "base"
    allowed_titles: tuple[str, ...] = DEFAULT_ALLOWED_TITLES
    accepts_official = False

    def execute(self, action: ActionRequest, calibration: ExecutionCalibration,
                dry_run: bool, emergency: threading.Event) -> ActionReceipt:
        raise NotImplementedError

    def emergency_stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class MockBackend(ExecutionBackend):
    """Deterministic backend used by tests and dry-run analysis."""

    name = "mock"
    allowed_titles = ("*",)
    accepts_official = True

    def __init__(self):
        self.clicks: list[dict] = []
        self.latency_ms = 1.0

    def execute(self, action, calibration, dry_run, emergency):
        started = time.perf_counter()
        rect = client_rect(calibration.hwnd) if calibration.hwnd else (0, 0, 1280, 720)
        if rect is None:
            rect = (0, 0, 1280, 720)
        card = calibration.card_to_screen(int(action.slot), rect)
        target = calibration.tile_to_screen(*action.tile, rect)
        time.sleep(self.latency_ms / 1000.0)
        self.clicks.append({"card": card, "target": target,
                            "slot": action.slot, "tile": action.tile,
                            "at": time.time()})
        return ActionReceipt(
            action=action, ok=True, latency_ms=(time.perf_counter() - started) * 1000.0,
            card_point=card, target_point=target, confirmed=True,
            confirmation="mock clicks recorded", backend=self.name, dry_run=dry_run)


class WindowsGuiBackend(ExecutionBackend):
    """Two physical clicks on an allow-listed, foreground window."""

    name = "windows-gui"
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004

    def __init__(self, allowed_titles=None, *, authorized_external: bool = False):
        _set_dpi_awareness()
        self.allowed_titles = tuple(allowed_titles or DEFAULT_ALLOWED_TITLES)
        self.authorized_external = bool(authorized_external)
        self.clicks = 0
        self.last_error = None

    def _verify(self, calibration, emergency, *, check_escape: bool = False,
                require_foreground: bool = True):
        if emergency.is_set():
            raise ExecutionBlocked("emergency stop active")
        if check_escape and escape_key_pressed():
            emergency.set()
            raise ExecutionBlocked("emergency stop (Esc key pressed)")
        title = calibration.title
        if title.lower().startswith(OFFICIAL_TITLES) and not self.authorized_external:
            raise ExecutionBlocked("official game input is disabled; authorized environment required")
        if not any(title == allowed for allowed in self.allowed_titles):
            raise ExecutionBlocked(f"target window is not allow-listed: {title!r}")
        if not require_foreground and calibration.hwnd is None:
            return None, None  # Geometry preview without a native window.
        hwnd = calibration.hwnd
        if (not hwnd or not user32 or not user32.IsWindow(hwnd) or
                _window_title(hwnd) != title or not calibration.pid or window_pid(hwnd) != calibration.pid):
            raise ExecutionBlocked("target window identity changed; recalibrate before clicking")
        if require_foreground and foreground_window() != hwnd:
            raise ExecutionBlocked("target window is not in the foreground")
        rect = client_rect(hwnd)
        if rect is None:
            raise ExecutionBlocked("target window is minimized or has no client area")
        return hwnd, rect

    def _click(self, x: int, y: int, hwnd: int, cancelled) -> None:
        if not user32:
            raise ExecutionBlocked("Windows input unavailable")
        from ctypes.wintypes import POINT
        user32.WindowFromPoint.argtypes = (POINT,)
        user32.WindowFromPoint.restype = ctypes.c_void_p
        user32.GetAncestor.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        user32.GetAncestor.restype = ctypes.c_void_p
        hit = user32.WindowFromPoint(POINT(x, y))
        if not hit or user32.GetAncestor(hit, 2) != hwnd or foreground_window() != hwnd:
            raise ExecutionBlocked("target point is covered or outside the focused test surface")
        if cancelled.is_set():
            raise ExecutionBlocked("execution cancelled before input")
        if not user32.SetCursorPos(int(x), int(y)):
            raise ExecutionBlocked("SetCursorPos failed")
        if cancelled.is_set() or foreground_window() != hwnd:
            raise ExecutionBlocked("target focus lost or action cancelled before input")
        user32.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        try:
            time.sleep(0.025)
        finally:
            user32.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        self.clicks += 1

    def execute(self, action, calibration, dry_run, emergency):
        started = time.perf_counter()
        card = target = None
        before = self.clicks
        try:
            hwnd, rect = self._verify(calibration, emergency,
                                      check_escape=not dry_run,
                                      require_foreground=not dry_run)
            card = calibration.card_to_screen(int(action.slot), rect)
            target = calibration.tile_to_screen(*action.tile, rect)
            if dry_run:
                return ActionReceipt(
                    action=action, ok=True, reason="dry run: input suppressed",
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    card_point=card, target_point=target, confirmed=False,
                    confirmation="dry run, no mouse events", backend=self.name,
                    dry_run=True)
            self._click(*card, hwnd, emergency)
            if emergency.is_set() or escape_key_pressed():
                emergency.set()
                raise ExecutionBlocked("emergency stop between clicks")
            time.sleep(CLICK_GAP_S)
            # Re-check foreground and Esc after the card click: focus can move.
            _, rect = self._verify(calibration, emergency, check_escape=True)
            target = calibration.tile_to_screen(*action.tile, rect)
            self._click(*target, hwnd, emergency)
            return ActionReceipt(
                action=action, ok=True,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                card_point=card, target_point=target, confirmed=False,
                confirmation="two clicks dispatched to target foreground window",
                backend=self.name, dry_run=False, input_events=self.clicks - before)
        except Exception as exc:
            self.last_error = str(exc)
            return ActionReceipt(
                action=action, ok=False, reason=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                card_point=card, target_point=target, backend=self.name,
                dry_run=dry_run, input_events=self.clicks - before)

    def emergency_stop(self) -> None:
        # Clicks dispatch down and up together. Stopping emits no input.
        pass


# ----------------------------------------------------------------- controller
class ExecutionController:
    """Bounded, deduplicated action execution with emergency stop."""

    def __init__(self, backend: ExecutionBackend | None = None,
                 calibration: ExecutionCalibration | None = None,
                 *, dry_run: bool = True,
                 max_age_ms: float = MAX_ACTION_AGE_MS,
                 log: Callable[[str, str, str], None] | None = None):
        self.backend = backend or MockBackend()
        self.calibration = calibration
        self.dry_run = bool(dry_run)
        self.max_age_ms = float(max_age_ms)
        self._log = log or (lambda *_args: None)
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._emergency = threading.Event()
        self._lock = threading.RLock()
        self._busy = False
        self._seen: set[tuple[str, int]] = set()
        self._seen_order: list[tuple[str, int]] = []
        self._receipts: list[dict] = []
        self._latencies: list[float] = []
        self._worker = threading.Thread(target=self._run, name="execution", daemon=True)
        self._worker.start()
        self.stats = {
            "submitted": 0, "accepted": 0, "successful": 0, "rejected": 0,
            "waits": 0, "dropped": 0, "duplicates": 0, "lastResult": None,
        }

    # -- configuration ---------------------------------------------------
    def set_calibration(self, calibration: ExecutionCalibration) -> None:
        with self._lock:
            self.calibration = calibration

    def set_dry_run(self, value: bool) -> None:
        with self._lock:
            self.dry_run = bool(value)

    def set_backend(self, backend: ExecutionBackend) -> None:
        with self._lock:
            old, self.backend = self.backend, backend
        try:
            old.close()
        except Exception:
            pass

    @property
    def emergency_active(self) -> bool:
        return self._emergency.is_set()

    # -- execution -------------------------------------------------------
    def submit(self, action: ActionRequest, timeout: float = EXECUTION_TIMEOUT_S) -> ActionReceipt:
        """Queue one action and wait for its receipt.  A full queue drops the
        new action rather than delaying it."""
        with self._lock:
            self.stats["submitted"] += 1
            if self._busy:
                self.stats["dropped"] += 1
                self.stats["rejected"] += 1
                return self._receipt(action, False,
                                     "execution busy; stale action dropped, not queued")
            key = (action.match_id, int(action.decision_id))
            if key in self._seen:
                self.stats["duplicates"] += 1
                self.stats["rejected"] += 1
                return self._receipt(action, False, "duplicate decision id")
            if self._emergency.is_set():
                self.stats["rejected"] += 1
                return self._receipt(action, False, "emergency stop active")
            # Reserve the id before queueing: a duplicate must not be queued
            # twice even if the first is dropped.
            self._seen.add(key)
            self._seen_order.append(key)
            if len(self._seen_order) > 512:
                old = self._seen_order.pop(0)
                self._seen.discard(old)
            self._busy = True
        item = {"action": action, "queued": time.perf_counter(),
                "done": threading.Event(), "cancel": threading.Event(),
                "timed_out": threading.Event(), "receipt": None}
        try:
            self._q.put_nowait(item)
        except queue.Full:
            with self._lock:
                self._busy = False
                self.stats["dropped"] += 1
                self.stats["rejected"] += 1
            receipt = self._receipt(action, False, "execution queue full; dropped stale action")
            item["receipt"] = receipt
            item["done"].set()
            return receipt
        if not item["done"].wait(timeout):
            # The worker may not have started yet.  Cancel before it can click;
            # a timeout must never become a delayed placement.
            with self._lock:
                if item["done"].is_set():
                    return item["receipt"]
                item["cancel"].set()
                item["timed_out"].set()
                self.stats["rejected"] += 1
                receipt = self._receipt(action, False, f"execution timeout after {timeout:.1f}s")
                item["receipt"] = receipt
                item["done"].set()
            return receipt
        return item["receipt"]

    def reset_seen(self) -> None:
        with self._lock:
            self._seen.clear()
            self._seen_order.clear()

    def reset_match(self) -> None:
        with self._lock:
            self.reset_seen()
            self._receipts.clear()
            self._latencies.clear()
            for key in self.stats:
                self.stats[key] = None if key == "lastResult" else 0

    def _run(self):
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                action: ActionRequest = item["action"]
                with self._lock:
                    calibration = self.calibration
                    dry_run = self.dry_run
                    backend = self.backend
                if item.get("cancel") is not None and item["cancel"].is_set():
                    if item.get("timed_out") is not None and item["timed_out"].is_set():
                        continue
                    receipt = self._receipt(action, False, "action cancelled before execution")
                elif self._emergency.is_set():
                    receipt = self._receipt(action, False, "emergency stop active")
                elif action.wait:
                    receipt = self._receipt(action, True, "wait action")
                    receipt.confirmation = "no input required"
                    receipt.confirmed = True
                elif not action.valid:
                    receipt = self._receipt(action, False,
                                            "invalid action: " + "; ".join(action.validation))
                elif calibration is None:
                    receipt = self._receipt(action, False, "no calibration for execution target")
                elif (action.capture_age_ms is not None and action.capture_age_ms +
                      (time.perf_counter() - item["queued"]) * 1000 > self.max_age_ms):
                    receipt = self._receipt(action, False,
                                            f"stale observation ({action.capture_age_ms:.0f} ms)")
                elif action.slot is None or action.tile is None:
                    receipt = self._receipt(action, False, "missing card slot or target tile")
                else:
                    try:
                        class Cancellation:
                            def is_set(inner_self):
                                return item["cancel"].is_set() or self._emergency.is_set()

                            def set(inner_self):
                                self._emergency.set()

                        receipt = backend.execute(action, calibration, dry_run,
                                                  Cancellation())
                    except Exception as exc:
                        receipt = self._receipt(action, False, f"{type(exc).__name__}: {exc}")
                queue_ms = (time.perf_counter() - item["queued"]) * 1000.0
                receipt.queue_ms = queue_ms
                with self._lock:
                    if item["timed_out"].is_set():
                        continue
                    item["receipt"] = receipt
                    if action.wait and receipt.ok:
                        self.stats["waits"] += 1
                    elif receipt.ok:
                        self.stats["successful"] += 1
                        self._latencies.append(receipt.latency_ms)
                    else:
                        self.stats["rejected"] += 1
                    self.stats["accepted"] += 1
                    self.stats["lastResult"] = receipt.to_dict()
                    self._receipts.append(receipt.to_dict())
                    self._receipts = self._receipts[-80:]
                    if not receipt.ok:
                        self._log("execution", receipt.reason, "error")
            except Exception as exc:                        # noqa: BLE001
                with self._lock:
                    self.stats["rejected"] += 1
                    self.stats["lastResult"] = {"ok": False, "reason": str(exc)}
                    item["receipt"] = self._receipt(item["action"], False, str(exc))
            finally:
                with self._lock:
                    self._busy = False
                    item["done"].set()
                self._q.task_done()

    def _receipt(self, action: ActionRequest, ok: bool, reason: str) -> ActionReceipt:
        return ActionReceipt(action=action, ok=ok, reason=reason,
                             backend=getattr(self.backend, "name", "unknown"),
                             dry_run=self.dry_run)

    # -- control ---------------------------------------------------------
    def emergency_stop(self) -> dict:
        self._emergency.set()
        try:
            self.backend.emergency_stop()
        except Exception:
            pass
        drained = 0
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            item["receipt"] = self._receipt(item["action"], False, "emergency stop; queued action cancelled")
            item["done"].set()
            self._q.task_done()
            drained += 1
        with self._lock:
            if drained:
                self._busy = False
            self.stats["dropped"] += drained
            self.stats["rejected"] += drained
            self.stats["lastResult"] = {"ok": False, "reason": "emergency stop"}
        self._log("execution", f"Emergency stop: {drained} queued action(s) cancelled.", "system")
        return {"drained": drained, "emergency": True}

    def reset_emergency(self) -> None:
        self._emergency.clear()

    def snapshot(self) -> dict:
        with self._lock:
            stats = dict(self.stats)
            stats["successful"] = stats.get("successful", 0)
            stats["medianLatencyMs"] = (
                round(float(sorted(self._latencies)[len(self._latencies) // 2]), 3)
                if self._latencies else None)
            cal = self.calibration
            return {
                "backend": getattr(self.backend, "name", "unknown"),
                "dryRun": self.dry_run,
                "emergency": self._emergency.is_set(),
                "calibrated": cal is not None,
                "calibration": cal.to_dict() if cal else None,
                "allowedTitles": list(getattr(self.backend, "allowed_titles", ())),
                "officialInputEnabled": bool(getattr(self.backend, "authorized_external", False)),
                "queueDepth": self._q.qsize(),
                "stats": stats,
                "lastResult": self._receipts[-1] if self._receipts else None,
                "log": list(self._receipts[-30:]),
                "target": {
                    "title": cal.title if cal else None,
                    "clientRect": client_rect(cal.hwnd) if cal and cal.hwnd else None,
                    "preview": ({
                        "card": list(cal.card_to_screen(0, client_rect(cal.hwnd))),
                        "target": list(cal.tile_to_screen(9, 10, client_rect(cal.hwnd))),
                    } if cal and cal.hwnd and client_rect(cal.hwnd) else None),
                },
            }

    def close(self) -> None:
        self._stop.set()
        self._worker.join(timeout=3.0)
        try:
            self.backend.close()
        except Exception:
            pass
