"""Click calibrated game points in a Google Play Games window."""
from __future__ import annotations

import argparse
import ctypes
import threading
from ctypes import wintypes
from pathlib import Path

from calib.gpg import game_crop_profile
from calib.homography import homography_from_profile, load_profile
from capture.window import WindowSource
from live.actuator import ActuationError, TAP_GAP_S, Tap, engine_row_is_tappable


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class Input(ctypes.Structure):
    # MOUSEINPUT has the size and alignment of the Win32 INPUT union.
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


class Win32Window:
    def __init__(self, title: str):
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.dwm = ctypes.WinDLL("dwmapi")
        self.user.FindWindowW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR)
        self.user.FindWindowW.restype = wintypes.HWND
        self.user.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.WindowFromPoint.argtypes = (wintypes.POINT,)
        self.user.WindowFromPoint.restype = wintypes.HWND
        self.user.SetThreadDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
        self.user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        self.user.GetAsyncKeyState.argtypes = (ctypes.c_int,)
        self.user.GetAsyncKeyState.restype = ctypes.c_short
        self.user.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int)
        self.user.SendInput.restype = wintypes.UINT
        self.dwm.DwmGetWindowAttribute.argtypes = (
            wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
        self.hwnd = self.user.FindWindowW(None, title)
        if not self.hwnd:
            raise ActuationError(f"no Windows window with exact title {title!r}")

    def surface_origin(self, size: tuple[int, int]) -> tuple[int, int]:
        """Match the WGC surface to physical window bounds before any click."""
        outer, frame = wintypes.RECT(), wintypes.RECT()
        previous = self.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not previous:
            raise ActuationError("could not switch to physical DPI coordinates")
        try:
            outer_ok = self.user.GetWindowRect(self.hwnd, ctypes.byref(outer))
            frame_ok = self.dwm.DwmGetWindowAttribute(
                self.hwnd, 9, ctypes.byref(frame), ctypes.sizeof(frame)) == 0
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
        return bool(self.user.GetAsyncKeyState(0x1B) & 0x8000)

    def click(self, point: Tap, stop: threading.Event) -> bool:
        """Send a complete press/release pair only to the visible foreground window."""
        if stop.is_set() or self.esc_pressed():
            stop.set()
            return False
        previous = self.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not previous:
            raise ActuationError("could not switch to physical DPI coordinates")
        try:
            hit = self.user.WindowFromPoint(wintypes.POINT(point.x, point.y))
            if (self.user.GetForegroundWindow() != self.hwnd
                    or not hit or self.user.GetAncestor(hit, 2) != self.hwnd):
                raise ActuationError("the game window is not foreground at the click point")
            if not self.user.SetCursorPos(point.x, point.y):
                raise ActuationError(f"SetCursorPos failed ({ctypes.get_last_error()})")
            if stop.is_set() or self.esc_pressed():
                stop.set()
                return False
            events = (Input * 2)(
                Input(0, MouseInput(dwFlags=0x0002)),
                Input(0, MouseInput(dwFlags=0x0004)),
            )
            sent = self.user.SendInput(2, events, ctypes.sizeof(Input))
            if sent != 2:
                if sent == 1:
                    # A partial insert may have left the button down.
                    self.user.SendInput(1, ctypes.byref(events[1]), ctypes.sizeof(Input))
                raise ActuationError(f"SendInput inserted {sent}/2 mouse events")
        finally:
            self.user.SetThreadDpiAwarenessContext(previous)
        return True


class WindowsActuator:
    backend = "Windows SendInput"

    def __init__(self, title: str, source: WindowSource, *, dry_run: bool = True,
                 calibration: Path | None = None):
        self.window = Win32Window(title)
        self.source = source
        self.dry_run = dry_run
        self.profile = load_profile(calibration) if calibration else None
        self._mapping_size = None
        self._mapping = None
        self._rois = {}
        self.taps: list[Tap] = []
        self.last_queued = False
        self.errors = self.dropped = 0
        self.last_error = None
        self.stopped = threading.Event()
        self._watcher = threading.Thread(target=self._watch_esc, daemon=True,
                                         name="windows-actuator-esc")
        self._watcher.start()

    def _watch_esc(self):
        while not self.stopped.wait(0.01):
            if self.window.esc_pressed():
                self.stopped.set()

    def points(self, slot: int, x: int, y: int) -> tuple[Tap, Tap]:
        if not 0 <= slot < 4 or not 0 <= x < 18 or not engine_row_is_tappable(y):
            raise ActuationError(f"invalid hand slot or arena tile: {slot}, ({x}, {y})")
        surface, (left, top, width, height) = self.source.capture_geometry()
        origin_x, origin_y = self.window.surface_origin(surface)
        size = (width, height)
        if self._mapping_size != size:
            profile = self.profile or game_crop_profile(size)
            self._mapping = homography_from_profile(profile, (height, width))
            self._rois = profile.rois
            self._mapping_size = size
        card_x, card_y, card_w, card_h = self._rois[f"hand_slot_{slot}"]
        tile_x, tile_y = self._mapping.tile_to_screen([[x, y]])[0]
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
                self.last_queued = True
            elif self.window.click(card, self.stopped):
                self.taps.append(card)
                if (not self.stopped.wait(TAP_GAP_S)
                        and self.points(slot, x, y) == (card, target)
                        and self.window.click(target, self.stopped)):
                    self.taps.append(target)
                    self.last_queued = True
            return card, target
        except (RuntimeError, ValueError, KeyError) as exc:
            self.errors += 1
            self.last_error = exc
            print(f"  Windows placement refused: {exc}", flush=True)
            return Tap(0, 0), Tap(0, 0)

    def close(self):
        self.stopped.set()
        self._watcher.join(timeout=0.1)


def main():
    parser = argparse.ArgumentParser(description="Print Windows card and tile coordinates without clicking.")
    parser.add_argument("--window", required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--slot", type=int, default=0)
    parser.add_argument("--tile", type=int, nargs=2, default=(8, 10), metavar=("X", "Y"))
    args = parser.parse_args()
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
