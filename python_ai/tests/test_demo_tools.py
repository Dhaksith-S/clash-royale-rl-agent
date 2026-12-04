"""Focused tests for the demo/eval tools added for the handoff.

No simulator matches and no training: these use temporary logs/checkpoints and
one already-generated replay artifact.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare_checkpoints", "python_ai/tools/compare_checkpoints.py")
demo = _load("demo_match", "python_ai/tools/demo_match.py")


def test_checkpoint_meta_reports_corrupt_file(tmp_path):
    bad = tmp_path / "epoch_999.pt"
    bad.write_bytes(b"not a torch checkpoint")
    meta = demo.checkpoint_meta(str(bad))
    assert meta["error"]
    assert meta["size_mb"] > 0


def test_checkpoint_meta_missing_file(tmp_path):
    assert compare.checkpoint_meta(tmp_path / "epoch_999.pt")["error"]


def test_read_progress_drops_torn_and_invalid_lines(tmp_path):
    log = tmp_path / "progress.jsonl"
    log.write_text(
        json.dumps({"epoch": 251, "mirror_win_rate": 1.0}) + "\n"
        + '{"epoch": 252, "mirror_win_rate":' + "\n"       # torn append
        + "not json\n",
        encoding="utf-8")
    records, bad = compare.read_progress(str(log))
    assert set(records) == {251}
    assert bad == 2


def test_collect_ignores_baseline_and_stale_epochs(tmp_path):
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    (run / "eval" / "eval_epoch_001.json").write_text(json.dumps({
        "epoch": 1, "mirror_win_rate": 0.95, "holdout_win_rate": 0.0,
        "results": []}), encoding="utf-8")
    valid = {"epoch": 251, "eval_seed": compare.VALIDATION_SEED,
             "mirror_win_rate": 1.0, "holdout_win_rate": 0.20000000000000004,
             "results": [{"opponent": compare.MIRROR, "n": 20, "stage": None,
                          "win_rate": 1.0},
                         *[{"opponent": name, "n": 5, "stage": 4, "win_rate": 0.2}
                           for name in compare.HOLDOUT]]}
    (run / "eval" / "eval_epoch_251.json").write_text(json.dumps(valid), encoding="utf-8")
    (run / "eval" / "eval_epoch_252.json").write_text(json.dumps(dict(valid, epoch=252, eval_seed=7)), encoding="utf-8")
    rows, ignored, _torn = compare.collect(str(run), 250)
    assert set(rows) == {251}
    assert rows[251]["holdout_win_rate"] == pytest.approx(0.2)
    assert any(epoch == 1 for _path, epoch, _why in ignored)
    assert any(epoch == 252 for _path, epoch, _why in ignored)


def test_resolve_opponent_rejects_unknown_deck():
    name, deck, _archetype = demo.resolve_opponent("mirror")
    assert len(deck) == 8
    assert "mirror" in name.lower()
    with pytest.raises(SystemExit):
        demo.resolve_opponent("definitely_not_a_pool_deck")


def test_generated_replay_integrity():
    replay = ROOT / "submission" / "evidence" / "simulator_epoch250_seed7.json"
    if not replay.exists():
        pytest.skip("demo replay artifact not generated on this machine")
    blob = json.loads(replay.read_text(encoding="utf-8"))
    assert blob["ticks"] and blob["cardMeta"]
    assert blob["result"]["loserTeam"] in (-1, 0, 1)
    meta = blob["demoMeta"]
    assert meta["kind"] == "simulator replay"
    assert meta["checkpoint_name"].endswith(".pt")
    assert len(meta["agent_deck"]) == 8
    assert len(meta["opponent_deck"]) == 8
    assert meta["decisions"] >= 1
    assert meta["seed"] == 7
    assert 0 < meta["agent_plays"] <= meta["card_attempts"]
    assert len(blob["ticks"]) == blob["totalTicks"]


def test_read_only_recording_script_never_passes_act():
    script = (ROOT / "record_battle.ps1").read_text(encoding="utf-8")
    assert "--act" not in script
    assert "perception\\tools\\record_match.py --window" in script
    assert "--frames $raw" in script
    assert "--debug-dir" in script
    assert "Clash Royale\\s+-" in script


def test_checkpoint_meta_epoch_matches_filename_when_valid():
    ckpt = ROOT / "submission" / "checkpoints" / "epoch_250.pt"
    if not ckpt.exists():
        pytest.skip("integration checkpoint not present")
    meta = demo.checkpoint_meta(str(ckpt))
    assert meta.get("epoch") == 250
    assert meta.get("format") == "hackathon-v1"
    assert meta.get("obs_size") == 13977
