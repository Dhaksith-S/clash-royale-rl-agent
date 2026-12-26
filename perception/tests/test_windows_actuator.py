"""Unit tests for perception/actuator_windows.py using fake Win32 and WGC objects."""
from __future__ import annotations

import threading
import time
import types
from pathlib import Path
import sys

import pytest

_PERCEPTION = Path(__file__).resolve().parents[1]
if str(_PERCEPTION) not in sys.path:
    sys.path.insert(0, str(_PERCEPTION))

import actuator_windows as aw  # noqa: E402
from live.actuator import ActuationError, Tap  # noqa: E402


class FakeMapping:
    def __init__(self, point=(250.0, 400.0)):
        self.point = point

    def tile_to_screen(self, tiles):
        tx, ty = tiles[0]
        return [(self.point[0] + tx, self.point[1] + ty)]


class FakeProfile:
    def __init__(self, width=549, height=976):
        self.frame_width = width
        self.frame_height = height
        self.rois = {
            f"hand_slot_{i}": (50 + i * 100, 800, 80, 100) for i in range(4)
        }


class FakeSource:
    def __init__(self, surface=(1920, 1020), rect=(665, 44, 549, 976)):
        self.surface = surface
        self.rect = rect

    def capture_geometry(self):
        return self.surface, self.rect


class FakeWindow:
    def __init__(self, origin=(0, 0), *, esc=False, click_delay=0.0, click_ok=True):
        self.origin = origin
        self.esc = esc
        self.click_delay = click_delay
        self.click_ok = click_ok
        self.clicked: list[Tap] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def surface_origin(self, size):
        if size[0] <= 0 or size[1] <= 0:
            raise ActuationError("invalid size")
        return self.origin

    def esc_pressed(self):
        return self.esc

    def click(self, point, stop):
        if stop.is_set() or self.esc:
            stop.set()
            return False
        self.started.set()
        self.release.wait(timeout=2.0)
        if self.click_delay:
            if stop.wait(self.click_delay):
                return False
        if not self.click_ok:
            raise ActuationError("click blocked")
        self.clicked.append(point)
        return True


@pytest.fixture(autouse=True)
def _stub_calibration(monkeypatch):
    monkeypatch.setattr(aw, "game_crop_profile", lambda size: FakeProfile(*size))
    monkeypatch.setattr(
        aw, "homography_from_profile",
        lambda profile, shape: FakeMapping((100.0, 200.0)),
    )


def test_dry_run_records_without_clicking():
    win = FakeWindow()
    act = aw.WindowsActuator("Clash Royale", FakeSource(), window=win)
    try:
        card, target = act.play(1, 5, 8)
        assert act.dry_run is True
        assert act.last_queued is True
        assert act.errors == 0
        assert win.clicked == []
        assert act.taps == [card, target]
        assert (card.x, card.y) == (665 + 190, 44 + 850)
        assert (target.x, target.y) == (665 + 105, 44 + 208)
    finally:
        act.close()


def test_async_live_click_pair_runs_off_thread():
    win = FakeWindow()
    act = aw.WindowsActuator(
        "Clash Royale", FakeSource(), dry_run=False,
        hold_s=0.0, tap_gap_s=0.01, async_clicks=True, window=win,
    )
    try:
        card, target = act.play(0, 4, 10)
        assert act.last_queued is True
        act.flush(timeout_s=2.0)
        assert win.clicked == [card, target]
        assert act.taps == [card, target]
        assert act.errors == 0
    finally:
        act.close()


def test_async_drops_when_worker_busy():
    win = FakeWindow()
    win.release.clear()
    act = aw.WindowsActuator(
        "Clash Royale", FakeSource(), dry_run=False,
        hold_s=0.0, tap_gap_s=0.0, async_clicks=True, window=win,
    )
    try:
        act.play(0, 4, 10)
        assert win.started.wait(timeout=1.0)
        act.play(1, 5, 10)
        assert act.last_queued is False
        assert act.dropped == 1
        win.release.set()
        act.flush(timeout_s=2.0)
        assert len(win.clicked) == 2
    finally:
        win.release.set()
        act.close()


def test_refuses_second_click_when_window_moves_during_gap():
    src = FakeSource()
    win = FakeWindow()
    act = aw.WindowsActuator(
        "Clash Royale", src, dry_run=False,
        hold_s=0.0, tap_gap_s=0.02, async_clicks=False, window=win,
    )
    try:
        def move_window():
            time.sleep(0.005)
            win.origin = (20, 10)

        mover = threading.Thread(target=move_window)
        mover.start()
        act.play(0, 4, 10)
        mover.join()
        assert len(win.clicked) == 1
        assert act.errors == 1
        assert "geometry changed" in str(act.last_error)
    finally:
        act.close()


def test_esc_prevents_clicks():
    win = FakeWindow(esc=True)
    act = aw.WindowsActuator(
        "Clash Royale", FakeSource(), dry_run=False,
        hold_s=0.0, tap_gap_s=0.0, async_clicks=False, window=win,
    )
    try:
        act.play(0, 4, 10)
        assert act.stopped.is_set()
        assert act.last_queued is False
        assert win.clicked == []
    finally:
        act.close()


def test_invalid_slot_or_tile_refused():
    win = FakeWindow()
    act = aw.WindowsActuator("Clash Royale", FakeSource(), window=win)
    try:
        assert act.play(4, 5, 8) == (Tap(0, 0), Tap(0, 0))
        assert act.errors == 1
        assert act.play(0, 18, 8) == (Tap(0, 0), Tap(0, 0))
        assert act.errors == 2
        assert act.play(0, 5, 0) == (Tap(0, 0), Tap(0, 0))
        assert act.errors == 3
    finally:
        act.close()


def test_click_holds_and_always_releases_on_esc():
    sent_flags: list[int] = []
    win = object.__new__(aw.Win32Window)
    win.hold_s = 0.2
    win.hwnd = 123
    win.user = types.SimpleNamespace(
        SetThreadDpiAwarenessContext=lambda _ctx: 1,
        WindowFromPoint=lambda _pt: 456,
        GetForegroundWindow=lambda: 123,
        GetAncestor=lambda _hit, _flags: 123,
        SetCursorPos=lambda _x, _y: True,
        GetAsyncKeyState=lambda _vk: 0,
    )
    win.esc_pressed = lambda: False

    def fake_send(flag):
        sent_flags.append(flag)
        return 1

    win._send_mouse_flag = fake_send
    stop = threading.Event()
    stopper = threading.Timer(0.02, stop.set)
    stopper.start()
    try:
        assert win.click(Tap(100, 200), stop) is False
    finally:
        stopper.cancel()
    assert sent_flags == [aw._MOUSEEVENTF_LEFTDOWN, aw._MOUSEEVENTF_LEFTUP]
