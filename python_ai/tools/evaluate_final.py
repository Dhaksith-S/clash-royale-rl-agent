"""Paired CPU evaluation of trained policies against the engine and UtilityTeacher."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from python_ai.tools.compare_checkpoints import (
    FINAL_SEED, HOLDOUT, VALIDATION_SEED, read_training_checkpoint,
)
import clash_royale_env as engine
from python_ai.deck import SHIPPED_DECK
from python_ai.envs.gym_wrapper import DEFAULT_DECK_ABILITY_SLOTS, MicroRoyaleEnv
from python_ai.eval.match_outcome import score_from_towers
from python_ai.models.net import MicroRoyaleNet
from python_ai.opponents import deck_pool
from python_ai.search.search import greedy_from_logits, policy_head

MIRROR_DECK = "hog_26_mirror"
SMOKE_SEEDS_USED = {20261204, 20261205}
MAX_TICKS = 3600
DECISION_TICKS = 10


def wilson(wins, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def counts(wins, losses, draws):
    n = wins + losses + draws
    return {"n": n, "wins": wins, "losses": losses, "draws": draws,
            "win_rate": wins / n if n else None, "ci95": wilson(wins, n) if n else None}


def aggregate(rows):
    return counts(*(sum(row[key] for row in rows) for key in ("wins", "losses", "draws")))


def summarize(blob, episodes):
    """Summarize current match records or legacy aggregate deck rows."""
    per_deck = []
    for row in blob["rows"]:
        if "matches" in row:
            outcomes = [match["outcome"] for match in row["matches"]]
            totals = counts(*(outcomes.count(outcome) for outcome in ("win", "loss", "draw")))
        else:
            n = row["episodes"]
            wins, draws = round(row["win_rate"] * n), round(row["draw_rate"] * n)
            totals = counts(wins, n - wins - draws, draws)
        if totals["n"] != episodes:
            raise ValueError(f"{row['deck']} has an unexpected number of matches")
        per_deck.append(dict(totals, deck=row["deck"]))
    if len({row["deck"] for row in per_deck}) != len(per_deck):
        raise ValueError("duplicate deck results")
    heldout = [row for row in per_deck if row["deck"] in HOLDOUT]
    heldout_totals = aggregate(heldout)
    overall = aggregate(per_deck)
    return dict(overall, games=overall["n"], heldout=heldout_totals,
                heldout_win_rate=heldout_totals["win_rate"], heldout_games=heldout_totals["n"],
                heldout_decks=heldout, per_deck=per_deck,
                mirror=next((row for row in per_deck if row["deck"] == MIRROR_DECK), None))


def load_checkpoint(path):
    blob = read_training_checkpoint(path)
    net = MicroRoyaleNet(num_ability_slots=DEFAULT_DECK_ABILITY_SLOTS)
    net.load_state_dict(blob["model"], strict=True)
    meta = {key: blob[key] for key in ("epoch", "update", "episodes_completed", "deck", "obs_size")}
    with path.open("rb") as stream:
        meta["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return net.eval(), meta


def validate(path):
    try:
        load_checkpoint(Path(path))
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


@torch.inference_mode()
def play_episode(net, game, seed, wrapper=None):
    if wrapper is None:
        game.seed(seed)
        obs = game.reset()
    else:
        # Gym's reset seeds the engine. The teacher owns a separate generator.
        wrapper.teacher.rng = np.random.default_rng(seed)
        obs, _ = wrapper.reset(seed=seed)
    hidden = tuple(torch.zeros(1, net.LSTM_HIDDEN) for _ in range(2))
    for _ in range(math.ceil(MAX_TICKS / DECISION_TICKS)):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits, embeds, spatial, _, hidden = policy_head(net, obs_tensor, hidden)
        slot, x, y = greedy_from_logits(net, obs_tensor, logits, embeds, spatial, hidden)[:3]
        if wrapper is None:
            result = game.step(slot, x, y, DECISION_TICKS)
            obs, done = result.observation, result.done
        else:
            obs, _, done, truncated, _ = wrapper.step({
                "card_index": np.array([slot]),
                "target_x": np.array([[x]]),
                "target_y": np.array([[y]]),
            })
            if truncated:
                raise RuntimeError("evaluation match was truncated")
        if done:
            return {0.0: "loss", 0.5: "draw", 1.0: "win"}[score_from_towers(game)]
    raise RuntimeError(f"evaluation match did not finish within {MAX_TICKS} ticks")


def evaluate(net, decks, episodes, mirror_games, seed, stage):
    rows = []
    # Give each deck a disjoint set of seeds and reuse that set for every policy.
    for index, deck in enumerate(decks):
        wrapper = MicroRoyaleEnv({"ai_deck": list(SHIPPED_DECK),
                                  "opp_deck": list(deck.card_ids), "opponent": "teacher",
                                  "teacher_stage": stage, "max_ticks": MAX_TICKS})
        seeds = range(seed + index * episodes, seed + (index + 1) * episodes)
        try:
            matches = [{"seed": s, "outcome": play_episode(net, wrapper.game, s, wrapper)}
                       for s in seeds]
        finally:
            wrapper.close()
        rows.append({"deck": deck.name, "matches": matches})
        print(f"  {deck.name}: {len(matches)} matches", flush=True)
    mirror_start = seed + len(decks) * episodes
    game = engine.ClashRoyaleEnv(list(SHIPPED_DECK), list(SHIPPED_DECK), MAX_TICKS)
    mirror = [{"seed": s, "outcome": play_episode(net, game, s)}
              for s in range(mirror_start, mirror_start + mirror_games)]
    return rows, mirror


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=8, help="matches per UtilityTeacher deck")
    ap.add_argument("--mirror-games", type=int, default=50)
    ap.add_argument("--stage", type=int, choices=(4,), default=4)
    ap.add_argument("--seed", type=int, default=FINAL_SEED)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "integration" / "eval" / "final")
    ap.add_argument("--smoke", action="store_true",
                    help="one match per checkpoint against the teacher mirror, plus one heuristic match")
    args = ap.parse_args()
    if args.episodes < 1 or args.mirror_games < 1:
        ap.error("match counts must be positive")
    if args.seed < 0 or args.seed in (71501, VALIDATION_SEED, 555001):
        ap.error("use a fresh nonnegative seed outside recorded baseline and validation suites")

    decks = deck_pool.load_pool()
    if len(decks) != 16 or len({deck.name for deck in decks}) != 16:
        raise SystemExit("expected all 16 unique supported opponent decks")
    if args.smoke:
        decks = [deck for deck in decks if deck.name == MIRROR_DECK]
    episodes, mirror_games = (1, 1) if args.smoke else (args.episodes, args.mirror_games)
    seed_end = args.seed + len(decks) * episodes + mirror_games
    if args.smoke and args.seed <= FINAL_SEED < seed_end:
        ap.error("use a smoke seed range that excludes the reserved final seed")
    if not args.smoke and any(args.seed <= seed < seed_end for seed in SMOKE_SEEDS_USED):
        ap.error("seed range overlaps the published evaluator smoke (20261204 and 20261205)")
    out_dir = args.out_dir.resolve()
    summary_path = out_dir / f"{'smoke' if args.smoke else 'final'}_summary_seed{args.seed}.json"
    if summary_path.exists():
        raise SystemExit(f"output exists: {summary_path}. Choose a separate output directory.")
    torch.set_num_threads(1)
    # Preflight all candidates before spending time or creating any results.
    models = []
    for path in args.checkpoints:
        path = (ROOT / path).resolve()
        try:
            net, meta = load_checkpoint(path)
        except Exception as exc:
            raise SystemExit(f"checkpoint {path.name}: {type(exc).__name__}: {exc}") from None
        if any(meta["sha256"] == item[2]["sha256"] for item in models):
            ap.error("checkpoints contain duplicate weights files")
        models.append((path.name, net, meta))

    results = []
    for label, net, meta in models:
        print(f"{label} (epoch {meta['epoch']}):", flush=True)
        rows, mirror = evaluate(net, decks, episodes, mirror_games, args.seed, args.stage)
        result = {"label": label, "checkpoint_meta": meta, "rows": rows,
                  "builtin_mirror_matches": mirror}
        summary = summarize(result, episodes)
        summary["builtin_mirror"] = counts(*(sum(m["outcome"] == outcome for m in mirror)
                                             for outcome in ("win", "loss", "draw")))
        result["_summary"] = summary
        results.append(result)
        print(f"  Stage 4: {summary['wins']}W/{summary['losses']}L/{summary['draws']}D "
              f"({summary['games']} games), win rate {summary['win_rate']:.3f} "
              f"[{summary['ci95'][0]:.3f}, {summary['ci95'][1]:.3f}]")
        print(f"  Built-in mirror: {summary['builtin_mirror']['wins']}/{mirror_games} wins")

    out_dir.mkdir(parents=True, exist_ok=True)
    record = {"seed": args.seed, "episodes_per_deck": episodes, "stage": args.stage,
              "action_selection": "greedy", "mirror_games": mirror_games, "smoke": args.smoke,
              "protocol": "smoke" if args.smoke else "all 16 pool decks",
              "interval_method": "95% Wilson win proportion, descriptive pooled estimates",
              "results": results}
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(f"written: {summary_path}")


if __name__ == "__main__":
    main()
