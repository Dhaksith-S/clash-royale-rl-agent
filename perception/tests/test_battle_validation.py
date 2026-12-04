import json

import numpy as np
import pytest

from capture.frames import FrameDirSource, RecordingSource
from tools.battle_labels import build_split, score


@pytest.mark.parametrize("source_type", [FrameDirSource, RecordingSource])
def test_decimates_before_decoding_without_changing_indices(tmp_path, monkeypatch, source_type):
    rows = [{"index": i, "wall_time_ms": i * 125.0, "file": f"f{i:03d}.png"}
            for i in range(9)]
    for row in rows:
        (tmp_path / row["file"]).touch()
    (tmp_path / "manifest.json").write_text(json.dumps({"frames": rows}))
    decoded = []

    def read(path, _mode):
        decoded.append(path)
        return np.zeros((20, 10, 3), dtype=np.uint8)

    monkeypatch.setattr("capture.frames.cv2.imread", read)
    source = (FrameDirSource(tmp_path, fps=8.0) if source_type is FrameDirSource
              else RecordingSource(tmp_path))
    decoded.clear()
    frames = list(source.sample_every(2))
    assert [(f.index, f.wall_time_ms) for f in frames] == [(0, 0.0), (4, 500.0), (8, 1000.0)]
    assert len(decoded) == 3


def test_recording_rejects_out_of_order_stamps_before_decoding(tmp_path):
    rows = [{"index": i, "wall_time_ms": 100, "file": f"f{i}.png"} for i in range(2)]
    (tmp_path / "manifest.json").write_text(json.dumps({"frames": rows}))
    with pytest.raises(ValueError, match="out-of-order"):
        RecordingSource(tmp_path)


def test_scores_duplicates_wrong_identity_missing_frames_and_unknown_owner():
    labels = {
        "frames": [{"frame": 3, "elixir": 6, "hand": [15, None, 25, -1], "units": [
            {"name": "Giant", "team": "enemy", "x": 3, "y": 19},
            {"name": "Valkyrie", "team": "enemy", "x": 14, "y": 19},
        ]}, {"frame": 4, "screen": "lobby"}],
        "deployment_review": [{"first": 0, "last": 4}],
        "events": [
            {"kind": "deployment", "name": "Giant", "owner": "enemy", "first": 1, "last": 1},
            {"kind": "deployment", "name": "Valkyrie", "owner": "unknown", "first": 3, "last": 3},
        ],
    }
    stamps = {i: i * 500.0 for i in range(5)}
    boards = {3: {"kind": "board", "frame": 3, "wall_time_ms": 1500, "hand": [15, 6, 40, -1],
                  "elixir": 5.5,
                  "units": [{"name": name, "team": 1, "x": x, "y": 19}
                            for name, x in [("giant", 3), ("giant", 4), ("knight", 14)]],
                  "opponent": {"new": [
                      {"card": "Giant", "wall_time_ms": 500},
                      {"card": "Giant", "wall_time_ms": 600},
                      {"card": "Valkyrie", "wall_time_ms": 1500},
                  ]}}}
    result = score(labels, stamps, boards, radius=2, event_ms=200)
    assert result["missing_analysis_frames"] == [4]
    assert result["hand"] == {"correct_slots": 2, "n": 3}
    assert result["elixir"]["mae"] == 0.5
    assert [result["units"][k] for k in ("tp", "fp", "fn")] == [1, 2, 1]
    assert result["enemy_deployments"]["precision"] == 0.5
    assert result["enemy_deployments"]["unscored_near_unknown_owner"] == 1


def test_spell_split_rejects_recording_leakage(tmp_path):
    labels = dict(version=1, recording="a" * 64, frames=[], deployment_review=[],
                  events=[{"kind": "spell", "name": "Fireball", "owner": "unknown",
                           "first": 5, "last": 10, "evidence": "impact visible"}])
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    for path in (left, right):
        path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="complete recordings"):
        build_split([left], [right], tmp_path)
    right.write_text(json.dumps(dict(labels, recording="b" * 64)))
    assert build_split([left], [right], tmp_path)["evaluation"][0]["spell_events"] == {
        "fireball/unknown": 1}
