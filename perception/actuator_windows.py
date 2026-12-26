"""Click calibrated game points in a Google Play Games / emulator window on Windows 11."""
from __future__ import annotations

import argparse
import ctypes
import queue
import threading
from ctypes import wintypes
from pathlib import Path

from calib.gpg import game_crop_profile
from calib.homography import homography_from_profile, load_profile
from capture.window import WindowSource
from live.actuator import ActuationError, TAP_GAP_S, Tap, engine_row_is_tappable

# Frame-sampled desktop games and emulators often drop zero-duration clicks.
# Holding the button briefly between LEFTDOWN and LEFTUP matches real input.
CLICK_HOLD_S = 0.04

# Win32 constants.
_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_GA_ROOT = 2
_VK_ESCAPE = 0x1B
_INPUT_MOUSE = 0
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class Input(ctypes.Structure):
    # MOUSEINPUT has the size and alignment of the Win32 INPUT union.
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


def list_visible_windows() -> list[str]:
    """Return sorted titles of visible top-level windows on Windows."""
    user = ctypes.WinDLL("user32", use_last_error=True)
    titles: list[str] = []
    enum_proc_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user.IsWindowVisible.argtypes = (wintypes.HWND,)
    user.IsWindowVisible.restype = wintypes.BOOL
    user.GetWindowTextLengthW.argtypes = (wintypes.HWND,)
    user.GetWindowTextLengthW.restype = ctypes.c_int
    user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.GetWindowTextW.restype = ctypes.c_int
    user.EnumWindows.argtypes = (enum_proc_t, wintypes.LPARAM)
    user.EnumWindows.restype = wintypes.BOOL

    def _collect(hwnd, _lparam):
        if not user.IsWindowVisible(hwnd):
            return True
        length = user.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user.GetWindowTextW(hwnd, buf, length + 1)
        text = buf.value.strip()
        if text:
            titles.append(text)
        return True

    user.EnumWindows(enum_proc_t(_collect), 0)
    return sorted(set(titles))


class Win32Window:
    def __init__(self, title: str, *, hold_s: float = CLICK_HOLD_S):
        if hold_s < 0:
            raise ValueError(f"hold_s must be non-negative, got {hold_s}")
        self.hold_s = hold_s
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.dwm = ctypes.WinDLL("dwmapi")
        self.user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user.FindWindowW.restype = wintypes.HWND
        self.user.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.IsIconic.argtypes = (wintypes.HWND,)
        self.user.IsIconic.restype = wintypes.BOOL
        self.user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.WindowFromPoint.argtypes = (wintypes.POINT,)
        self.user.WindowFromPoint.restype = wintypes.HWND
        self.user.SetCursorPos.argtypes = (ctypes.c_int, ctypes.c_int)
        self.user.SetCursorPos.restype = wintypes.BOOL
        self.user.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
        self.user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        self.user.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        self.user.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
        self.user.SendInput.restype = wintypes.UINT
        self.dwm.DwmGetWindowAttribute.argtypes = (
            wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
        self.dwm.DwmGetWindowAttribute.restype = ctypes.c_long
        self.hwnd = self.user.FindWindowW(None, title)
        if not self.hwnd:
            raise ActuationError(
                f"no Windows window with exact title {title!r}; "
                "run with --list-windows to inspect visible window titles")
        if self.user.IsIconic(self.hwnd):
            raise ActuationError(
                f"window {title!r} is minimized; restore it before running live capture or input")

    def surface_origin(self, size: tuple[int, int]) -> tuple[int, int]:
        """Match the WGC surface to physical window bounds before any click."""
        if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
            raise ActuationError(f"invalid WGC surface size: {size!r}")
        outer, frame = wintypes.RECT(), wintypes.RECT()
        previous = self.user.SetThreadDpiAwarenessContext(
            ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))
        if not previous:
            raise ActuationError("could not switch to physical DPI coordinates")
        try:
            outer_ok = self.user.GetWindowRect(self.hwnd, ctypes.byref(outer))
            frame_ok = self.dwm.DwmGetWindowAttribute(
                self.hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS,
                ctypes.byref(frame), ctypes.sizeof(frame)) == 0
        finally:
            self.user.SetThreadDpiAwarenessContext(previous)
        bounds = [rect for ok, rect in ((outer_ok, outer), (frame_ok, frame)) if ok]
        origins = {(rect.left, rect.top) for rect in bounds
                   if (rect.right - rect.left, rect.bottom - rect.top) == size}
        if len(origins) != 1:
            dimensions = [(r.right - r.left, r.bottom - r.top) for r in bounds]
            raise ActuationError(f"WGC surface {size} does not match unambiguous "
                                 f"Win32 bounds {dimensions}; capture may be resizing")
        return origins.pop()

    def esc_pressed(self) -> bool:
        return bool(self.user.GetAsyncKeyState(_VK_ESCAPE) & 0x8000)

    def _send_mouse_flag(self, dw_flags: int) -> int:
        event = Input(_INPUT_MOUSE, MouseInput(dwFlags=dw_flags))
        return int(self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(Input)))

    def _send_input_error(self, phase: str) -> ActuationError:
        err = ctypes.get_last_error()
        hint = ("; ERROR_ACCESS_DENIED (5) usually means the game window is running as "
                "Administrator while Python is not (UIPI blocks SendInput)"
                if err == 5 else "")
        return ActuationError(f"SendInput inserted 0/1 mouse {phase} events (Win32 error {err}){hint}")

    def click(self, point: Tap, stop: threading.Event) -> bool:
        """Send a press, optional abortable hold, and guaranteed release to the foreground window."""
        if stop.is_set() or self.esc_pressed():
            stop.set()
            return False
        previous = self.user.SetThreadDpiAwarenessContext(
            ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2))
        if not previous:
            raise ActuationError("could not switch to physical DPI coordinates")
        button_down = False
        try:
            hit = self.user.WindowFromPoint(wintypes.POINT(point.x, point.y))
            if (self.user.GetForegroundWindow() != self.hwnd
                    or not hit or self.user.GetAncestor(hit, _GA_ROOT) != self.hwnd):
                raise ActuationError("the game window is not foreground at the click point")
            if not self.user.SetCursorPos(point.x, point.y):
                raise ActuationError(f"SetCursorPos failed ({ctypes.get_last_error()})")
            if stop.is_set() or self.esc_pressed():
                stop.set()
                return False
            if self._send_mouse_flag(_MOUSEEVENTF_LEFTDOWN) != 1:
                raise self._send_input_error("down")
            button_down = True
            if self.hold_s > 0:
                if stop.wait(self.hold_s) or self.esc_pressed():
                    stop.set()
            return not stop.is_set()
        finally:
            try:
                if button_down:
                    if self._send_mouse_flag(_MOUSEEVENTF_LEFTUP) != 1:
                        raise self._send_input_error("up")
            finally:
                self.user.SetThreadDpiAwarenessContext(previous)


class WindowsActuator:
    backend = "Windows SendInput"

    def __init__(self, title: str, source: WindowSource, *, dry_run: bool = True,
                 calibration: Path | None = None, hold_s: float = CLICK_HOLD_S,
                 tap_gap_s: float = TAP_GAP_S, async_clicks: bool = True,
                 window: Win32Window | None = None):
        if hold_s < 0 or tap_gap_s < 0:
            raise ValueError("hold_s and tap_gap_s must be non-negative")
        self.window = window if window is not None else Win32Window(title, hold_s=hold_s)
        self.source = source
        self.dry_run = dry_run
        self.hold_s = hold_s
        self.tap_gap_s = tap_gap_s
        self.async_clicks = async_clicks
        self.profile = load_profile(calibration) if calibration else None
        self._mapping_size: tuple[int, int] | None = None
        self._mapping = None
        self._rois: dict[str, tuple[int, int, int, int]] = {}
        self._lock = threading.Lock()
        self._taps: list[Tap] = []
        self.last_queued = False
        self.errors = self.dropped = 0
        self.last_error: Exception | None = None
        self.stopped = threading.Event()
        self._watcher = threading.Thread(target=self._watch_esc, daemon=True,
                                         name="windows-actuator-esc")
        self._watcher.start()
        self._queue: queue.Queue[tuple[int, int, int, Tap, Tap] | None] | None = None
        self._worker: threading.Thread | None = None
        self._busy = False
        if not self.dry_run and self.async_clicks:
            self._queue = queue.Queue(maxsize=1)
            self._worker = threading.Thread(target=self._click_loop, daemon=True,
                                            name="windows-actuator-clicks")
            self._worker.start()

    @property
    def taps(self) -> list[Tap]:
        with self._lock:
            return list(self._taps)

    def _record_tap(self, tap: Tap) -> None:
        with self._lock:
            self._taps.append(tap)

    def _record_error(self, exc: Exception) -> None:
        with self._lock:
            self.errors += 1
            self.last_error = exc
        print(f"  Windows placement refused: {exc}", flush=True)

    def _watch_esc(self):
        while not self.stopped.wait(0.01):
            if self.window.esc_pressed():
                self.stopped.set()

    def _click_loop(self) -> None:
        assert self._queue is not None
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            with self._lock:
                self._busy = True
            try:
                slot, x, y, card, target = item
                self._execute_pair(slot, x, y, card, target)
            except (RuntimeError, ValueError, KeyError) as exc:
                self._record_error(exc)
            finally:
                with self._lock:
                    self._busy = False
                self._queue.task_done()

    def _execute_pair(self, slot: int, x: int, y: int, card: Tap, target: Tap) -> bool:
        if not self.window.click(card, self.stopped):
            return False
        self._record_tap(card)
        if self.stopped.wait(self.tap_gap_s) or self.window.esc_pressed():
            self.stopped.set()
            return False
        if self.points(slot, x, y) != (card, target):
            raise ActuationError("window geometry changed between card and tile clicks")
        if not self.window.click(target, self.stopped):
            return False
        self._record_tap(target)
        return True

    def points(self, slot: int, x: int, y: int) -> tuple[Tap, Tap]:
        if not 0 <= slot < 4 or not 0 <= x < 18 or not engine_row_is_tappable(y):
            raise ActuationError(f"invalid hand slot or arena tile: {slot}, ({x}, {y})")
        surface, (left, top, width, height) = self.source.capture_geometry()
        origin_x, origin_y = self.window.surface_origin(surface)
        size = (width, height)
        with self._lock:
            if self._mapping_size != size:
                profile = self.profile or game_crop_profile(size)
                self._mapping = homography_from_profile(profile, (height, width))
                self._rois = profile.rois
                self._mapping_size = size
            mapping = self._mapping
            rois = self._rois
        card_x, card_y, card_w, card_h = rois[f"hand_slot_{slot}"]
        tile_x, tile_y = mapping.tile_to_screen([[x, y]])[0]
        crop_points = ((card_x + card_w / 2, card_y + card_h / 2), (tile_x, tile_y))
        if any(not (0 <= px < width and 0 <= py < height) for px, py in crop_points):
            raise ActuationError("calibration mapped a click outside the game rectangle")
        card, target = (Tap(origin_x + left + round(px), origin_y + top + round(py))
                        for px, py in crop_points)
        return card, target

    def play(self, slot: int, x: int, y: int) -> tuple[Tap, Tap]:
        self.last_queued = False
        try:
            card, target = self.points(slot, x, y)
            if self.dry_run:
                print(f"  Windows dry run: card slot {slot} screen ({card.x}, {card.y}), "
                      f"tile ({x}, {y}) screen ({target.x}, {target.y})", flush=True)
                self._record_tap(card)
                self._record_tap(target)
                self.last_queued = True
                return card, target
            if self.stopped.is_set() or self.window.esc_pressed():
                self.stopped.set()
                return card, target
            if self._queue is not None:
                with self._lock:
                    busy = self._busy
                if busy:
                    with self._lock:
                        self.dropped += 1
                    return card, target
                try:
                    self._queue.put_nowait((slot, x, y, card, target))
                    self.last_queued = True
                except queue.Full:
                    with self._lock:
                        self.dropped += 1
            elif self._execute_pair(slot, x, y, card, target):
                self.last_queued = True
            return card, target
        except (RuntimeError, ValueError, KeyError) as exc:
            self._record_error(exc)
            return Tap(0, 0), Tap(0, 0)

    def flush(self, timeout_s: float = 2.0) -> None:
        if self._queue is not None:
            done = threading.Event()

            def _wait():
                self._queue.join()
                done.set()

            waiter = threading.Thread(target=_wait, daemon=True)
            waiter.start()
            done.wait(timeout=timeout_s)

    def close(self):
        self.stopped.set()
        if self._queue is not None and self._worker is not None:
            while True:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=0.5)
        self._watcher.join(timeout=0.1)


def main():
    parser = argparse.ArgumentParser(
        description="Inspect Windows window titles or print calibrated card/tile coordinates without clicking.")
    parser.add_argument("--list-windows", action="store_true",
                        help="list visible top-level window titles and exit")
    parser.add_argument("--window", help="exact title of the game window")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--tile", type=int, nargs=2, default=(8, 10), metavar=("X", "Y"))
    args = parser.parse_args()
    if args.list_windows:
        for title in list_visible_windows():
            print(title)
        return
    if not args.window:
        parser.error("--window is required unless --list-windows is set")
    source = WindowSource(args.window)
    try:
        actuator = WindowsActuator(args.window, source, calibration=args.calibration)
        try:
            actuator.play(args.slot, *args.tile)
            if actuator.errors:
                raise SystemExit(1)
        finally:
            actuator.close()
    finally:
        source.close()


if __name__ == "__main__":
    main()
