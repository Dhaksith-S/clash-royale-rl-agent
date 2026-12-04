"""Create a compact dashboard snapshot from completed evaluations and fixture telemetry."""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from python_ai.tools.compare_checkpoints import BASELINE_EPOCH, collect
from python_ai.tools.evaluate_final import load_checkpoint


def json_lines(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def original_series(path):
    by_epoch = {}
    for row in json_lines(path):
        if not {"epoch", "games", "win_rate", "mean_reward", "placements"} <= row.keys():
            continue
        tiles = Counter(str(18 * p["y"] + p["x"]) for p in row["placements"]
                        if 0 <= p["x"] < 18 and 0 <= p["y"] < 34)
        by_epoch[row["epoch"]] = {key: row[key] for key in
                                 ("epoch", "games", "win_rate", "mean_reward")}
        by_epoch[row["epoch"]].update(tiles=tiles, placement_count=sum(tiles.values()))
    return [by_epoch[epoch] for epoch in sorted(by_epoch)]


def fixture_latency(path):
    rows = list(json_lines(path))
    metrics = (
        ("detector", "board", "detect_ms"), ("state", "board", "state_ms"),
        ("perception", "board", "perceive_ms"), ("policy", "decision", "policy_ms"),
    )
    result = {}
    for label, kind, key in metrics:
        values = [r[key] for r in rows if r["kind"] == kind and r.get(key) is not None]
        if values:
            result[label] = {"median_ms": statistics.median(values), "n": len(values)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixture-log", type=Path,
                        default=ROOT / "runs/codex-final/fixture-after/debug.jsonl")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "integration/checkpoints/epoch_250.pt")
    parser.add_argument("--final", type=Path, help="completed independent evaluation summary")
    args = parser.parse_args()
    torch.set_num_threads(1)
    original = original_series(ROOT / "runs/hackathon-main/logs/progress.jsonl")
    validation, _, _ = collect(ROOT / "runs/hackathon-generalization", BASELINE_EPOCH)
    baseline = json.loads((ROOT / "integration/eval/baseline/summary.json").read_text())
    net, ckpt = load_checkpoint(args.checkpoint)
    final = json.loads(args.final.read_text()) if args.final else None
    if final and (final.get("smoke") is not False or final.get("protocol") != "all 16 pool decks"):
        parser.error("--final must be a complete 16-deck independent evaluation")
    result = {
        "original": original,
        "validation": [{k: v for k, v in validation[e].items() if k != "_source"}
                       for e in sorted(validation)],
        "baseline": baseline["protocols"],
        "selected": {"epoch": ckpt["epoch"], "update": ckpt["update"],
                     "episodes_completed": ckpt["episodes_completed"],
                     "label": args.checkpoint.name,
                     "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad)},
        "latency": fixture_latency(args.fixture_log),
        "independent": final,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
