"""Regression tests for capture filtering, stream sync, GUI execution, and dashboard lifecycle."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "submission" / "checkpoints" / "epoch_250.pt"
RECORDING = ROOT / "integration" / "battle_validation" / "battle_20261204_235352_049" / "raw"


def test_window_title_exclusion_blocks_browsers_and_dashboard():
    from live.vision_stream import is_excluded_window_title

    assert is_excluded_window_title("")
    assert is_excluded_window_title("ELIXIRMIND LIVE — Neural Clash Royale Spectator - Personal 2 - Microsoft Edge")
    assert is_excluded_window_title("ELIXIRMIND GUI TEST SURFACE")
    assert is_excluded_window_title("Clash Royale - Google Chrome")
    assert is_excluded_window_title("Windows PowerShell")

    assert not is_excluded_window_title("Clash Royale - Example Player")
    assert not is_excluded_window_title("Clash Royale")
    assert not is_excluded_window_title("BlueStacks App Player")


def test_pbatch_accepts_ndarray_matching_pil_and_warmup():
    from live.pbatch_tiles import MODEL_DIR, PBatchTileDetector

    if not (MODEL_DIR / "units_tiles.onnx").is_file():
        pytest.skip("pbatch ONNX weights missing")
    detector = PBatchTileDetector(threads=4)
    assert detector.sess.get_providers() == ["CPUExecutionProvider"]
    detector.warmup()

    arr = np.zeros((652, 368, 3), dtype=np.uint8)
    arr[100:180, 120:170] = (180, 120, 90)
    pil_img = Image.fromarray(arr)
    allies_pil, enemies_pil = detector.run(pil_img)
    allies_np, enemies_np = detector.run(arr)
    assert len(allies_pil) == len(allies_np)
    assert len(enemies_pil) == len(enemies_np)
    for a, b in zip(allies_pil + enemies_pil, allies_np + enemies_np):
        assert a.unit.name == b.unit.name
        assert abs(a.position.conf - b.position.conf) < 1e-4


def test_execution_controller_safety_dedup_timeout_and_emergency():
    from live.execution import (
        ActionRequest,
        ExecutionCalibration,
        ExecutionController,
        MockBackend,
        WindowsGuiBackend,
    )

    backend = WindowsGuiBackend()
    emergency = threading.Event()
    cal_official = ExecutionCalibration(title="Clash Royale - Example Player")
    receipt = backend.execute(
        ActionRequest("m1", 1, 0, (9.0, 10.0), card_id=1),
        cal_official, dry_run=False, emergency=emergency)
    assert not receipt.ok
    assert "disabled" in receipt.reason.lower()

    mock = MockBackend()
    ctrl = ExecutionController(backend=mock, dry_run=False)
    try:
        ctrl.set_calibration(ExecutionCalibration(title="ELIXIRMIND GUI TEST SURFACE"))
        r1 = ctrl.submit(ActionRequest("m1", 1, 0, (9.0, 10.0), card_id=1, card_name="Knight"))
        assert r1.ok and r1.confirmed
        assert len(mock.clicks) == 2 or len(mock.clicks) == 1

        # Duplicate ID must be rejected
        dup = ctrl.submit(ActionRequest("m1", 1, 0, (9.0, 10.0), card_id=1))
        assert not dup.ok
        assert "duplicate" in dup.reason.lower()

        ctrl.reset_seen()
        r2 = ctrl.submit(ActionRequest("m1", 1, 1, (9.0, 10.0), card_id=2))
        assert r2.ok

        ctrl.emergency_stop()
        assert ctrl.emergency_active
        blocked = ctrl.submit(ActionRequest("m1", 2, 0, (9.0, 10.0), card_id=1))
        assert not blocked.ok
        assert "emergency" in blocked.reason.lower()
    finally:
        ctrl.close()


def test_execution_controller_timeout_no_double_reject():
    from live.execution import (
        ActionRequest,
        ActionReceipt,
        ExecutionBackend,
        ExecutionCalibration,
        ExecutionController,
    )

    class SlowBackend(ExecutionBackend):
        name = "slow"
        allowed_titles = ("*",)

        def execute(self, action, calibration, dry_run, emergency):
            time.sleep(0.25)
            return ActionReceipt(action=action, ok=True, backend=self.name)

    ctrl = ExecutionController(backend=SlowBackend(), dry_run=False)
    try:
        ctrl.set_calibration(ExecutionCalibration(title="ELIXIRMIND GUI TEST SURFACE"))
        r = ctrl.submit(ActionRequest("m-to", 1, 0, (9.0, 10.0)), timeout=0.05)
        assert not r.ok
        assert "timeout" in r.reason.lower()
        time.sleep(0.35)
        assert ctrl.stats["rejected"] == 1
        assert not ctrl._busy
    finally:
        ctrl.close()


def test_gui_surface_fifo_click_matching():
    from live.gui_sim import GuiSurface

    surface = GuiSurface("tok123")
    mark = surface.click_mark()
    ok1, _ = surface.accept_click({"token": "bad", "x": 10, "y": 10, "slot": 0})
    assert not ok1
    assert surface.accept_click({"token": "tok123", "x": 90, "y": 800, "slot": 2, "tile": None})[0]
    assert surface.accept_click({"token": "tok123", "x": 280, "y": 420, "slot": None, "tile": [9, 12]})[0]
    ok, msg, clicks = surface.wait_for_clicks(mark, 2, (9, 12), timeout=0.5)
    assert ok, msg
    assert len(clicks) == 2

    # The receipt cursor must still work after the bounded deque wraps.
    for _ in range(surface.clicks.maxlen + 1):
        assert surface.accept_click({"token": "tok123", "x": 1, "y": 1, "slot": 0})[0]
    mark = surface.click_mark()
    assert surface.accept_click({"token": "tok123", "x": 1, "y": 1, "slot": 2})[0]
    assert surface.accept_click({"token": "tok123", "x": 1, "y": 1, "tile": [9, 12]})[0]
    assert surface.wait_for_clicks(mark, 2, (9, 12), timeout=0.1)[0]


def test_gui_surface_deployment_approval_roundtrip():
    import types
    from live.execution import ActionRequest
    from live.gui_sim import GuiSurface

    surface = GuiSurface("tok123")
    # Pretend the launched surface is still open; no Tk process is needed here.
    surface.process = types.SimpleNamespace(poll=lambda: None)
    request = ActionRequest("m-1", 3, 0, (9.0, 10.0))
    stop = threading.Event()

    assert not surface.submit_approval({"token": "bad", "approve": True})[0]
    assert not surface.submit_approval({"token": "tok123", "approve": "yes"})[0]
    # An answer for a different decision must not authorise this one.
    assert surface.submit_approval({"token": "tok123", "matchId": "m-1",
                                    "decisionId": 2, "approve": False})[0]
    assert not surface.wait_for_approval(request, stop, timeout=0.1)
    # A yes is single-use and must name this match and decision id.
    assert surface.submit_approval({"token": "tok123", "matchId": "m-1",
                                    "decisionId": 3, "approve": True})[0]
    assert surface.wait_for_approval(request, stop, timeout=0.5)
    assert not surface.wait_for_approval(request, stop, timeout=0.1)
    # A stop request reads as "no" even with a fresh yes waiting.
    assert surface.submit_approval({"token": "tok123", "matchId": "m-1",
                                    "decisionId": 3, "approve": True})[0]
    stop.set()
    assert not surface.wait_for_approval(request, stop, timeout=0.5)


def test_gui_sim_invalid_actions_advance_ticks_and_complete_match(engine):
    import sys
    sys.path.insert(0, str(ROOT / "python_ai"))
    from python_ai.deck import SHIPPED_DECK
    from python_ai.models.policy_io import load_net
    from live.execution import ExecutionCalibration, MockBackend
    from live.gui_sim import GuiSimRunner
    import live.gui_sim as gui_sim

    if not CKPT.is_file():
        pytest.skip("epoch_250.pt missing")

    net = load_net(str(CKPT), "cpu")
    runner = GuiSimRunner(net, SHIPPED_DECK, SHIPPED_DECK, "cpu", seed=7, port=8779, max_ticks=300, speed=8.0)
    mock = MockBackend()
    runner.controller.set_backend(mock)
    runner.controller.set_dry_run(True)
    runner.controller.set_calibration(ExecutionCalibration(title=gui_sim.TITLE))

    # Even if validate_engine_action rejects some plays, ticks must advance and reach finished.
    calls = {"n": 0}
    orig_validate = gui_sim.validate_engine_action

    def force_invalid_first_two(env, slot, card_id, tile):
        calls["n"] += 1
        if calls["n"] <= 3:
            return False, ["synthetic rejection test"]
        return orig_validate(env, slot, card_id, tile)

    gui_sim.validate_engine_action = force_invalid_first_two
    try:
        with runner._cond:
            run = {"id": 99, "stop": threading.Event(), "paused": False, "thread": None}
            runner._run = run
        runner._worker(run)
        snap = runner.snapshot()
        assert snap["status"] == "finished", snap.get("message")
        assert snap["tick"] >= 300
        assert snap["stats"]["rejected"] >= 3
        assert snap["decision"]["frameId"] == snap["tick"]
    finally:
        gui_sim.validate_engine_action = orig_validate
        runner.close()


def test_vision_session_recorded_replay_and_stop_cleanup(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "python_ai"))
    from python_ai.models.policy_io import load_net
    from live.vision_stream import VisionSession
    import torch

    if not CKPT.is_file() or not (RECORDING / "manifest.json").is_file():
        pytest.skip("checkpoint or battle fixture missing")

    torch.set_num_threads(1)  # LiveSession uses the same CPU policy budget.
    net = load_net(str(CKPT), "cpu")
    vs = VisionSession(net, "cpu", "epoch_250.pt")
    vs._config_path = tmp_path / "vision_cfg.json"
    try:
        ok, msg = vs.start({
            "kind": "recording",
            "recording": str(RECORDING),
            "detector": "pbatch",
            "detectionFps": 5,
            "videoFps": 30,
            "playbackSpeed": 4.0,
            "loop": False,
        })
        assert ok, msg
        deadline = time.time() + 30.0
        snap = None
        while time.time() < deadline:
            frame, seq = vs.wait_jpeg(None, timeout=0.25)
            snap = vs.snapshot()
            if frame is not None and snap.get("policy", {}).get("decisions", 0) >= 2:
                break
            time.sleep(0.1)
        assert vs.jpeg() is not None
        assert snap["detection"]["backend"] == "pbatch"
        assert snap["observation"]["finite"] is True, (snap["message"], snap["detection"])
        assert snap["observation"]["size"] == 13977
        assert snap["decision"]["frameId"] >= 1
        assert snap["decision"]["visionMs"] is not None

        vs.stop()
        assert vs.jpeg() is None
        stopped = vs.snapshot()
        assert stopped["status"] == "stopped"
        assert not stopped["inMatch"]
        assert stopped["units"] == []
        assert stopped["decision"] is None
        assert stopped["policy"]["decisions"] == 0
        assert stopped["decisionHistory"] == []
    finally:
        vs.stop()


def test_live_dashboard_session_direct_match_completes(engine):
    import sys
    sys.path.insert(0, str(ROOT / "python_ai"))
    from python_ai.tools.live_dashboard import LiveSession

    if not CKPT.is_file():
        pytest.skip("epoch_250.pt missing")

    session = LiveSession(str(CKPT), opp_deck="mirror", seed=7, max_ticks=300, device="cpu", interval=0.01)
    try:
        ok, msg = session.command("start")
        assert ok, msg
        deadline = time.time() + 15.0
        snap = None
        while time.time() < deadline:
            snap = session.snapshot()
            if snap["status"] in ("finished", "error"):
                break
            time.sleep(0.05)
        assert snap is not None
        assert snap["status"] == "finished", snap.get("message")
        assert snap["tick"] >= 300
        assert snap["decision"]["frameId"] == snap["tick"]
        assert snap["decision"]["observationTimestamp"] is not None
        surf = session.gui_surface_snapshot()
        assert surf["matchId"] is None
        assert not surf["surface"]["running"]
    finally:
        session.close()


def test_wgc_worker_captures_real_hwnd_window():
    import subprocess
    import sys
    from capture.window_process import WindowCaptureProcess
    from live.execution import find_window
    from live.vision_stream import current_desktop_name

    desk = current_desktop_name()
    assert desk and desk != ""
    if desk.lower() != "default":
        pytest.skip(f"WGC GraphicsCaptureItem requires WinSta0\\\\Default desktop (running on {desk!r})")

    title = "Clash Royale WGC SelfTest Window"
    code = (
        "import tkinter as tk\n"
        "r = tk.Tk()\n"
        f"r.title({title!r})\n"
        "r.geometry('420x740+60+40')\n"
        "c = tk.Canvas(r, bg='#1e6091', highlightthickness=0)\n"
        "c.pack(fill='both', expand=True)\n"
        "rect = c.create_rectangle(40, 80, 380, 640, fill='#52b788', outline='#ffd166', width=4)\n"
        "def pulse(n=0):\n"
        "    c.itemconfigure(rect, fill='#74c69d' if n % 2 else '#52b788')\n"
        "    r.after(80, pulse, n + 1)\n"
        "r.after(50, pulse)\n"
        "r.after(12000, r.destroy)\n"
        "r.mainloop()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])
    try:
        hwnd = None
        for _ in range(30):
            hwnd = find_window(title)
            if hwnd:
                break
            time.sleep(0.1)
        if not hwnd:
            pytest.skip("Tk window handle unavailable in this session")
        try:
            src = WindowCaptureProcess(title, hwnd)
        except Exception as exc:
            if "GraphicsCaptureItem" in str(exc) or "no frame" in str(exc) or isinstance(exc, TimeoutError):
                pytest.skip(f"WGC unavailable in this desktop session: {exc}")
            raise
        try:
            frame = src.read_new(timeout_s=1.5)
            assert frame is not None
            assert frame.image.shape[0] > 200 and frame.image.shape[1] > 200
            assert float(frame.image.mean()) > 10.0
        finally:
            src.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:
            proc.kill()


def test_card_embedder_recognizes_real_hand_and_blank_without_substitution():
    from live.deck_hand import (
        DEFAULT_EMBEDDER_BANK,
        DEFAULT_EMBEDDER_MODEL,
        CardEmbedderHandDetector,
    )

    if not (DEFAULT_EMBEDDER_MODEL.is_file() and DEFAULT_EMBEDDER_BANK.is_file()):
        pytest.skip("card_embedder ONNX or embedding bank missing")
    f100 = RECORDING / "f00100.png"
    f150 = RECORDING / "f00150.png"
    if not (f100.is_file() and f150.is_file()):
        pytest.skip("battle validation raw frames missing")

    det = CardEmbedderHandDetector(threads=2)
    det.warmup()
    cards100, _ready100 = det.run(Image.open(f100).convert("RGB"))
    names100 = [c.name for c in cards100]
    assert names100[1:] == ["hog_rider", "ice_spirit", "knight", "fireball"]
    assert names100[0] == "firecracker"
    assert min(r.score for r in det.last_reads) >= 0.80

    cards150, _ready150 = det.run(Image.open(f150).convert("RGB"))
    names150 = [c.name for c in cards150]
    assert names150[0] == "cannon"
    assert names150[1] == "hog_rider"
    assert names150[2] == "ice_spirit"
    assert names150[3] == "blank"
    assert names150[4] == "fireball"


def test_clock_ocr_tracks_midmatch_time_without_wall_drift():
    import cv2
    from live.clock_ocr import CLOCK_TEMPLATES_DIR, ClockOcrReader, MatchClockTracker

    if not (CLOCK_TEMPLATES_DIR / "digits.json").is_file():
        pytest.skip("clock_digits templates missing")
    f100 = RECORDING / "f00100.png"
    f300 = RECORDING / "f00300.png"
    f600 = RECORDING / "f00600.png"
    if not (f100.is_file() and f300.is_file() and f600.is_file()):
        pytest.skip("battle validation raw frames missing")

    reader = ClockOcrReader()
    assert reader.available
    r100 = reader.read(cv2.imread(str(f100)))
    r300 = reader.read(cv2.imread(str(f300)))
    r600 = reader.read(cv2.imread(str(f600)))
    assert r100 is not None and r100.text == "2:54" and r100.seconds_remaining == 174
    assert r300 is not None and r300.text == "2:28" and r300.seconds_remaining == 148
    assert r600 is not None and r600.text == "1:51" and r600.seconds_remaining == 111

    tracker = MatchClockTracker(reader)
    # Attach mid-match at f00300 (wall_ms=0): must anchor at 2:28 (148s), NOT 3:00 (180s).
    mid = tracker.update(cv2.imread(str(f300)), wall_ms=0.0, fallback_elapsed=0.0)
    assert mid["ocrText"] == "2:28"
    assert mid["secondsRemaining"] == 148.0
    assert mid["estimated"] is False

    # Occluded frame advances cleanly by wall delta from anchored 2:28.
    blank_img = np.zeros((912, 513, 3), dtype=np.uint8)
    est = tracker.update(blank_img, wall_ms=2500.0, fallback_elapsed=2.5)
    assert est["estimated"] is True
    assert abs(est["secondsRemaining"] - 145.5) < 0.1


def test_mode_change_stops_previous_session_without_opening_tk_for_dry_run(engine, tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "python_ai"))
    from python_ai.tools.live_dashboard import LiveSession

    if not CKPT.is_file():
        pytest.skip("epoch_250.pt missing")

    session = LiveSession(str(CKPT), opp_deck="mirror", seed=7, max_ticks=60, device="cpu", interval=0.01)
    session.vision._config_path = tmp_path / "vision_cfg.json"
    assert session.command("select_mode", options={"mode": "observation"})[0]
    # Model the state of an active, read-only source without needing an HWND.
    session.vision._status = "live"
    try:
        ok, msg = session.command("autonomous_start", options={"dryRun": True, "speed": 8})
        assert ok, msg
        assert session.vision._status == "stopped"
        deadline = time.time() + 10.0
        while time.time() < deadline and session.gui.worker_active:
            time.sleep(0.05)
        snap = session.snapshot()
        assert snap["session"]["selectedMode"] == "gui_execution"
        assert snap["execution"]["status"] == "finished"
        assert snap["execution"]["stats"]["physicalInputEvents"] == 0
        assert snap["execution"]["stats"]["confirmedDeployments"] == 0
        assert snap["execution"]["surface"]["running"] is False
        assert session.command("select_mode", options={"mode": "observation"})[0]
        assert session.snapshot()["decision"] is None
    finally:
        session.close()
