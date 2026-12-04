import numpy as np
import pytest
from PIL import Image
from types import SimpleNamespace

from clashroyalebuildabot.namespaces.units import Units
from live.debug_view import annotate
from live.pbatch_tiles import (
    BackendUnavailable, CHANNEL_UNITS, MODEL_DIR, PBatchTileDetector, decode_tiles,
)


def test_overlapping_foot_votes_merge_and_channels_supply_team():
    probs = np.zeros((220, 64, 36), np.float32)
    offsets = np.zeros((2, 64, 36), np.float32)
    bowler = CHANNEL_UNITS.index("BOWLER")
    cannon = CHANNEL_UNITS.index("CANNON")
    probs[bowler * 2 + 1, 8, 10] = 0.92
    probs[bowler * 2 + 1, 8, 11] = 0.74
    probs[cannon * 2, 8, 5] = 0.80
    probs[-1, 4, 16] = 0.65
    (allies, enemies), unknown = decode_tiles(
        probs, offsets, {bowler: Units.BOWLER, cannon: Units.CANNON})
    assert [item.unit.name for item in allies] == ["cannon"]
    assert [item.unit.name for item in enemies] == ["bowler"]
    pos = enemies[0].position
    assert (pos.tile_x, pos.tile_y) == (5, 27)
    assert pos.bbox is None and pos.foot is not None
    assert unknown == [{"name": "bomb", "team": 1, "conf": 0.65}]
    pixels = np.zeros((652, 368, 3), dtype=np.uint8)
    assert annotate(pixels, SimpleNamespace(allies=allies, enemies=enemies)).any()


def test_corrupt_weight_is_rejected_before_onnx(tmp_path, monkeypatch):
    import live.pbatch_tiles as module

    (tmp_path / "units_tiles.onnx").write_bytes(b"invalid weight")
    monkeypatch.setattr(module, "MODEL_DIR", tmp_path)
    with pytest.raises(BackendUnavailable, match="SHA-256"):
        PBatchTileDetector()


def test_published_graph_cpu_smoke(engine):
    if not (MODEL_DIR / "units_tiles.onnx").is_file():
        pytest.skip("pinned external model absent")
    detector = PBatchTileDetector()
    assert len(CHANNEL_UNITS) == 110
    assert detector.sess.get_providers() == ["CPUExecutionProvider"]
    assert detector.run(Image.new("RGB", (368, 652))) == ([], [])
