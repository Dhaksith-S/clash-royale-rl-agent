"""Compare epoch 250 against fine-tuned checkpoints using real evaluation logs.

Read-only while training runs. Sources:

    runs/hackathon-generalization/eval/eval_epoch_*.json   (authoritative)
    runs/hackathon-generalization/progress.jsonl            (fallback, torn
                                                             lines ignored)
    runs/hackathon-generalization/checkpoints/epoch_*.pt    (metadata only)

Every row reports its own sample size. The baseline's stored diverse-opponent
number used teacher stage 3 over 16 decks (48 games); fine-tuned checkpoints
were evaluated on 3 held-out decks at teacher stage 4 (5 games each). Those are
different protocols, so this tool never pretends the two holdout columns are a
paired comparison; it prints the matched re-evaluation command instead.

    python_ai/venv/Scripts/python.exe python_ai/tools/compare_checkpoints.py

A checkpoint is recommended on held-out win rate first, mirror second, and only
if it clears `--min-mirror` with enough games. The newest checkpoint is not
assumed to be the best.
"""
import argparse
import glob
import json
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from python_ai.deck import SHIPPED_DECK

BASELINE_EPOCH = 250
VALIDATION_SEED = 880001
FINAL_SEED = 20261206
MIRROR = "builtin mirror"
HOLDOUT = ("royal_hogs_furnace", "graveyard_control", "mega_knight_ram")
BASELINE_MIRROR = {"win_rate": 0.98, "n": 50, "seed": 71501,
                   "source": "integration/eval/baseline/summary.json"}
BASELINE_DIVERSE = {"win_rate": 0.0833, "n": 48, "decks": 16, "stage": 3,
                    "seed": 555001,
                    "source": "integration/eval/baseline/epoch_250_teacher3_seed555001.json"}


def read_json_safely(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        return {"_error": f"{type(exc).__name__}: {exc}"}


def read_progress(path):
    """One record per epoch; torn or unparsable lines are counted, not fatal."""
    records, bad = {}, 0
    if not os.path.exists(path):
        return records, bad
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                epoch = int(row["epoch"])
            except (ValueError, KeyError, TypeError):
                bad += 1
                continue
            records[epoch] = row
    return records, bad


def read_training_checkpoint(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != "hackathon-v1":
        raise ValueError("expected a hackathon-v1 checkpoint")
    if blob.get("obs_size") != 13977 or tuple(blob.get("deck") or ()) != SHIPPED_DECK:
        raise ValueError("unexpected observation size or policy deck")
    for key in ("epoch", "update", "episodes_completed"):
        if type(blob.get(key)) is not int or blob[key] < 0:
            raise ValueError(f"invalid {key} metadata")
    model = blob.get("model")
    if not isinstance(model, dict) or not model or not all(
            isinstance(value, torch.Tensor) for value in model.values()):
        raise ValueError("missing or invalid model tensors")
    return blob


def checkpoint_meta(path, *, epoch=None):
    """Metadata from a completed checkpoint; never raises on a partial file."""
    size = 0
    try:
        size = os.path.getsize(path)
        blob = read_training_checkpoint(path)
        if epoch is not None and blob["epoch"] != epoch:
            raise ValueError(f"checkpoint epoch {blob['epoch']} disagrees with filename")
    except Exception as exc:
        return {"size_mb": size / 1e6, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "size_mb": size / 1e6,
        "update": blob.get("update"),
        "episodes": blob.get("episodes_completed"),
        "format": blob.get("format"),
        "obs_size": blob.get("obs_size"),
        "error": None,
    }


def validation_error(row, epoch):
    if not isinstance(row, dict) or row.get("epoch") != epoch:
        return "epoch disagrees with filename"
    if row.get("eval_seed") != VALIDATION_SEED:
        return "unexpected validation seed"
    results = row.get("results")
    if not isinstance(results, list) or len(results) != 4:
        return "expected mirror and three held-out rows"
    arms = {}
    for arm in results:
        if not isinstance(arm, dict) or arm.get("opponent") not in (MIRROR, *HOLDOUT):
            return "unexpected opponent"
        name = arm["opponent"]
        n, score = arm.get("n"), arm.get("win_rate")
        if (name in arms or type(n) is not int or n <= 0
                or type(score) not in (float, int) or not 0 <= score <= 1
                or abs(score * n * 2 - round(score * n * 2)) > 1e-7
                or arm.get("stage") != (None if name == MIRROR else 4)):
            return "invalid validation arm"
        arms[name] = score
    overall = sum(arms[name] for name in HOLDOUT) / len(HOLDOUT)
    if row.get("mirror_win_rate") != arms[MIRROR] or row.get("holdout_win_rate") != overall:
        return "aggregate score disagrees with match rows"
    return None


def collect(run_dir, baseline_epoch):
    eval_dir = os.path.join(run_dir, "eval")
    rows, ignored = {}, []
    for path in sorted(glob.glob(os.path.join(eval_dir, "eval_epoch_*.json"))):
        m = re.search(r"eval_epoch_(\d+)\.json$", path)
        if not m:
            continue
        epoch = int(m.group(1))
        if epoch <= baseline_epoch:
            ignored.append((path, epoch, "at/below baseline epoch"))
            continue
        row = read_json_safely(path)
        if isinstance(row, dict) and "_error" in row:
            ignored.append((path, epoch, row["_error"]))
            continue
        problem = validation_error(row, epoch)
        if problem:
            ignored.append((path, epoch, problem))
            continue
        row["_source"] = path
        rows[epoch] = row

    progress, torn = read_progress(os.path.join(run_dir, "progress.jsonl"))
    for epoch, row in progress.items():
        if epoch <= baseline_epoch:
            continue
        if not validation_error(row, epoch):
            rows.setdefault(epoch, dict(row, _source="progress.jsonl"))
    return rows, ignored, torn


def rank_candidates(rows, metadata, min_mirror=0.85, min_mirror_games=10,
                    min_holdout_games=5):
    eligible = []
    for epoch, row in rows.items():
        meta = metadata[epoch]
        if meta.get("error"):
            continue
        arms = {arm["opponent"]: arm for arm in row["results"]}
        mirror, heldout = row["mirror_win_rate"], row["holdout_win_rate"]
        if (arms[MIRROR]["n"] >= min_mirror_games and mirror >= min_mirror
                and all(arms[name]["n"] >= min_holdout_games for name in HOLDOUT)
                and heldout > 0):
            eligible.append((epoch, heldout, mirror))
    return sorted(eligible, key=lambda item: (-item[1], -item[2], item[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=os.path.join(ROOT, "runs",
                                                      "hackathon-generalization"))
    ap.add_argument("--baseline-epoch", type=int, default=BASELINE_EPOCH)
    ap.add_argument("--min-mirror", type=float, default=0.85,
                    help="do not recommend below this mirror win rate")
    ap.add_argument("--min-mirror-games", type=int, default=10)
    ap.add_argument("--min-holdout-games", type=int, default=5)
    ap.add_argument("--fresh-seed", type=int, default=FINAL_SEED)
    ap.add_argument("--candidate-path", action="store_true",
                    help="print only the leading validation candidate's path")
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"run directory not found: {run_dir}")

    rows, ignored, torn = collect(run_dir, args.baseline_epoch)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    paths = {epoch: os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt") for epoch in rows}
    metadata = {epoch: checkpoint_meta(path, epoch=epoch) for epoch, path in paths.items()}
    eligible = rank_candidates(rows, metadata, args.min_mirror,
                               args.min_mirror_games, args.min_holdout_games)
    if args.candidate_path:
        if not eligible:
            raise SystemExit("No fine-tuned checkpoint meets the validation criteria. Supply -Checkpoint to preview a chosen epoch.")
        print(paths[eligible[0][0]])
        return

    print(f"run      : {run_dir}")
    print(f"baseline : epoch {args.baseline_epoch} "
          f"(mirror {BASELINE_MIRROR['win_rate']:.3f} n={BASELINE_MIRROR['n']})")
    print(f"protocols: baseline diverse = teacher stage {BASELINE_DIVERSE['stage']}, "
          f"{BASELINE_DIVERSE['decks']} decks x "
          f"{BASELINE_DIVERSE['n'] // BASELINE_DIVERSE['decks']} games; "
          "fine-tune = 3 held-out decks, teacher stage 4")
    print("Fine-tuning validation reports match scores (win 1, draw 0.5, loss 0).\n")

    if not rows:
        print("No fine-tuned evaluations found above epoch "
              f"{args.baseline_epoch}. Active training has not completed an "
              "evaluation yet (its first one is after the first 25 updates).")
    else:
        header = (f"{'epoch':>5}  {'update':>6}  {'mirror':>7} {'n':>3}  "
                  f"{'held-out':>8} {'n/deck':>6}  {'episodes':>8}  "
                  f"{'size':>6}  checkpoint")
        print(header)
        print("-" * len(header))
        for epoch in sorted(rows):
            row = rows[epoch]
            ckpt, meta = paths[epoch], metadata[epoch]
            results = row.get("results", [])
            mirror = next((r for r in results if "mirror" in r.get("opponent", "")),
                          {})
            holdout = [r for r in results if "mirror" not in r.get("opponent", "")]
            n_per_deck = min((r.get("n", 0) for r in holdout), default=0)
            size = f"{meta['size_mb']:.1f}M"
            if meta.get("error"):
                size = "BAD"
            print(f"{epoch:>5}  {str(meta.get('update', '?')):>6}  "
                  f"{row.get('mirror_win_rate', 0.0):>7.3f} "
                  f"{mirror.get('n', 0):>3}  "
                  f"{row.get('holdout_win_rate', 0.0):>8.3f} "
                  f"{n_per_deck:>6}  {str(meta.get('episodes', '?')):>8}  "
                  f"{size:>6}  {os.path.relpath(ckpt, ROOT) if os.path.exists(ckpt) else '(missing)'}")
            if meta.get("error"):
                print(f"         ! {meta['error']}")

        print()
        if eligible:
            print("validation shortlist:", ", ".join(
                f"epoch {epoch} (held-out score {heldout:.3f}, mirror score {mirror:.3f})"
                for epoch, heldout, mirror in eligible[:2]))
        else:
            print("recommended: keep epoch 250 for now -- no checkpoint yet has "
                  "a positive held-out score plus enough mirror/held-out games at mirror "
                  f">= {args.min_mirror:.2f}. Epoch 250 stays the baseline.")

    if ignored:
        print(f"\nignored {len(ignored)} evaluation file(s):")
        for path, epoch, why in ignored:
            print(f"  {os.path.relpath(path, ROOT)} (epoch {epoch}): {why}")
    if torn:
        print(f"ignored {torn} torn/unparsable progress.jsonl line(s)")

    print("\nFinal protocol: demo.ps1 -Mode 9 -Checkpoint <candidate.pt> "
          f"-Seed {args.fresh_seed} (stage 4, all decks plus 50 heuristic mirror games).")


if __name__ == "__main__":
    main()
