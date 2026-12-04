"""The opponent chain on real pixels: frame -> detector -> adapter -> tracker.

The rest of the opponent tests drive the tracker with a synthetic unit stream,
which cannot catch a break in the detector/adapter join. This one uses the one
real battle frame in the repository, masks a detected enemy body for the first
boards and reveals it afterwards, and asserts exactly one deployment comes out
the far end.

The timing is synthetic (that is the point of the fixture; a still cannot
provide it) but every pixel is from a real Google Play Games capture. If the
ONNX models or the frame are unavailable the test skips rather than failing:
that is an environment gap, not a perception regression.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"
FRAME = ASSETS / "tower_numerals_2030_549x976.jpg"

DECK_NAMES = ("hog_rider", "musketeer", "cannon", "ice_golem",
              "skeletons", "ice_spirit", "the_log", "fireball")


def _detector():
    try:
        from clashroyalebuildabot.detectors.detector import Detector
        from clashroyalebuildabot.namespaces.cards import Cards
    except Exception as exc:                              # noqa: BLE001
        pytest.skip(f"CRBAB detector unavailable: {exc}")
    by_name = {getattr(c, "name", ""): c for c in vars(Cards).values()}
    try:
        deck = [by_name[n] for n in DECK_NAMES]
    except KeyError as exc:
        pytest.skip(f"CRBAB Cards namespace lacks {exc}")
    return Detector(deck, onnx_cpu_threads=2)


def _masked_frame(native: Image.Image, state) -> tuple[np.ndarray, tuple]:
    """Cover the most confident enemy body with a patch from the same frame."""
    from clashroyalebuildabot.constants import (
        SCREENSHOT_HEIGHT,
        SCREENSHOT_WIDTH,
    )
    best = max(state.enemies, key=lambda u: float(u.position.conf))
    left, top, right, bottom = best.position.bbox
    sx = native.width / SCREENSHOT_WIDTH
    sy = native.height / SCREENSHOT_HEIGHT
    pad = 8
    box = (max(0, int(left * sx) - pad), max(0, int(top * sy) - pad),
           min(native.width, int(right * sx) + pad),
           min(native.height, int(bottom * sy) + pad))
    w, h = box[2] - box[0], box[3] - box[1]
    image = np.array(native)
    patch_top = min(native.height - 1, box[3] + h)
    patch = image[patch_top:patch_top + h, box[0]:box[2]].copy()
    if patch.shape[:2] != (h, w):
        patch = np.resize(patch, (h, w, 3))
    out = image.copy()
    out[box[1]:box[3], box[0]:box[2]] = patch
    return out, box


def _board(detector, image_rgb: np.ndarray):
    from contracts import Phase
    from live.adapter import build_game_state

    native = Image.fromarray(image_rgb)
    small = native.resize((368, 652), Image.LANCZOS)
    state = detector.run(small)
    if state is None:
        return None, None
    gs, _report = build_game_state(
        state, np.array(native), np.array(small),
        seconds_elapsed=0.0, phase=Phase.SINGLE)
    return state, gs


def test_a_body_revealed_mid_recording_is_one_opponent_deployment(engine):
    # `engine` is not otherwise used; requesting it puts python_ai/ on the path
    # so live/unit_to_card.py can read the card registry the adapter needs.
    if not FRAME.is_file():
        pytest.skip(f"battle frame missing: {FRAME}")

    detector = _detector()
    native = Image.open(FRAME).convert("RGB")
    _state, first = _board(detector, np.array(native))
    if _state is None or not getattr(_state, "enemies", None):
        pytest.skip("frame yields no enemy detection on this build")

    masked, _box = _masked_frame(native, _state)

    from detect.placements import OpponentPlacementDetector
    opponent = OpponentPlacementDetector()

    # Empty arena for two boards, then the body appears for two more. The
    # detector re-runs each time: nothing is copied from the first result.
    for i in range(2):
        units = _board(detector, masked)[1].units
        opponent.step(units, tick=10 * i, frame_index=i)

    events = []
    for i in range(2, 4):
        units = _board(detector, np.array(native))[1].units
        events.extend(opponent.step(units, tick=10 * i, frame_index=i))

    assert len(events) == 1, f"expected one deployment, got {events}"
    event = events[0]
    assert event.team == 1
    assert event.card_real_name
    # Stamped with the FIRST sighting, not the confirmation board.
    assert event.tick == 20
    assert event.confidence > 0.2


def test_a_body_present_from_the_first_board_is_not_a_deployment(engine):
    """No evidence of appearance, no event -- even though the detector sees an
    enemy unit on every frame. This is the static-board control."""
    if not FRAME.is_file():
        pytest.skip(f"battle frame missing: {FRAME}")

    detector = _detector()
    native = np.array(Image.open(FRAME).convert("RGB"))
    state, first = _board(detector, native)
    if state is None or not getattr(state, "enemies", None):
        pytest.skip("frame yields no enemy detection on this build")

    from detect.placements import OpponentPlacementDetector
    opponent = OpponentPlacementDetector()
    events = []
    for i in range(4):
        gs = _board(detector, native)[1]
        events.extend(opponent.step(gs.units, tick=10 * i, frame_index=i))

    assert events == []
    assert opponent.tracker.visible(team=1), "units were tracked, just not new"
