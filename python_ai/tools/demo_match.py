"""Play one complete simulator match with a trained checkpoint and write a
`web/viewer.html` replay.

The policy is the checkpoint; nothing here hand-picks a card or a placement.
Every decision comes from `policy_head` + `greedy_from_logits`, the same path
`train_hackathon.py --evaluate` uses. The opponent is the simulator's C++
HeuristicOpponent, not the live game.

    python_ai/venv/Scripts/python.exe python_ai/tools/demo_match.py \
        --checkpoint integration/checkpoints/epoch_250.pt \
        --opp-deck royal_hogs_furnace --seed 7 \
        --out replays/demo_epoch_250_royal_hogs_furnace.json

The replay is playback, not a live view: the match is simulated to completion,
then the existing viewer renders the saved ticks with its normal play, pause,
step and scrub controls. `demoMeta` in the JSON (checkpoint, epoch, opponent
deck, seed, outcome) is shown in the viewer header.
"""
import argparse
import datetime
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Run as a script, the repo root is not on sys.path.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import python_ai  # noqa: E402,F401

import clash_royale_env  # noqa: E402
from python_ai.deck import SHIPPED_DECK  # noqa: E402
from python_ai.eval.match_outcome import score_from_towers  # noqa: E402
from python_ai.models.policy_io import LSTM_HIDDEN, load_net  # noqa: E402
from python_ai.rl.replay import annotate_replay_with_agent_info  # noqa: E402
from python_ai.search.search import greedy_from_logits, policy_head  # noqa: E402

CE = clash_royale_env.ClashRoyaleEnv
SKIP = 10  # rl.replay.REPLAY_SKIP_FRAMES: one decision -> ten ticks


def card_name(card_id):
    try:
        return clash_royale_env.get_card_info(int(card_id))["name"]
    except (ValueError, KeyError, TypeError):
        return f"card {card_id}"


def checkpoint_meta(path):
    """Best-effort epoch/update metadata; never fatal for a bare state_dict."""
    size_mb = 0
    try:
        size_mb = os.path.getsize(path) / 1e6
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pragma: no cover - corrupt file stays readable
        return {"size_mb": size_mb, "error": str(exc)}
    if not isinstance(ckpt, dict):
        return {"size_mb": size_mb, "error": "not a training checkpoint"}
    out = {"size_mb": size_mb}
    for key in ("epoch", "updates_completed", "update", "episodes_completed",
                "format", "obs_size", "deck"):
        if key in ckpt:
            value = ckpt[key]
            if isinstance(value, (list, tuple)):
                value = list(value)
            elif not isinstance(value, (int, float, str, bool, type(None))):
                value = str(value)
            out[key] = value
    return out


def resolve_opponent(spec):
    """('mirror' | pool deck name) -> (display name, deck ids, archetype)."""
    if not spec or spec.lower() == "mirror":
        return "2.6 Hog Cycle mirror", list(SHIPPED_DECK), "mirror"
    from python_ai.opponents import deck_pool
    pool = deck_pool.load_pool()
    for deck in pool:
        if deck.name == spec:
            return deck.name, list(deck.card_ids), getattr(deck, "archetype", "")
    names = ", ".join(sorted(d.name for d in pool))
    raise SystemExit(f"--opp-deck {spec!r} not in the pool. Available: {names}")


@torch.no_grad()
def play(net, env, device, max_steps, *, on_board=None, step_seconds=0.0):
    hidden = (torch.zeros(1, LSTM_HIDDEN, device=device),
              torch.zeros(1, LSTM_HIDDEN, device=device))
    obs = env.get_observation_for_team(0)
    decisions, plays = [], []
    reward, steps, done = 0.0, 0, False

    while not done and steps < max_steps:
        started = time.perf_counter()
        obs_t = torch.tensor(np.asarray(obs, dtype=np.float32),
                             device=device).unsqueeze(0)
        card_logits, card_embeds, spatial_map, value, hidden_next = policy_head(
            net, obs_t, hidden)
        action = greedy_from_logits(net, obs_t, card_logits, card_embeds,
                                    spatial_map, hidden_next)
        inference_ms = (time.perf_counter() - started) * 1000.0

        # Read the hand before stepping: playing cycles a new card into the slot.
        hand = list(env.get_hand())
        idx = int(action[0])
        card_id = hand[idx] if idx < len(hand) else -1
        decision = {
            "tick": env.get_current_tick(),
            "stateValue": float(value.item()),
            "actionCardId": int(card_id),
            "actionX": float(action[1]),
            "actionY": float(action[2]),
            "inferenceMs": round(inference_ms, 3),
        }
        decisions.append(decision)
        hidden = hidden_next
        previous_play = env.get_last_played_tick(0, card_id) if card_id != -1 else None
        result = env.step(idx, float(action[1]), float(action[2]), SKIP)
        accepted = card_id != -1 and env.get_last_played_tick(0, card_id) != previous_play
        decision["actionAccepted"] = accepted
        if accepted:
            plays.append(steps)
        obs = result.observation
        reward = float(result.reward)
        done = bool(result.done)
        steps += 1
        if on_board is not None:
            on_board(decision, done)
        if step_seconds and not done:
            time.sleep(max(0.0, step_seconds - (time.perf_counter() - started)))

    if not done:
        raise RuntimeError("simulator did not finish within the decision budget")
    return reward, steps, decisions, plays


def write_live_board(path, env, setup, max_ticks, decision, done):
    units = [
        {"id": unit.id, "name": unit.name, "team": unit.team,
         "x": unit.x, "y": unit.y, "hp": unit.hp, "tower": unit.tower,
         "building": unit.building}
        for unit in env.get_units()
    ]
    players = [
        {"hand": [card_name(card) for card in env.get_hand_for_team(team)],
         "elixir": env.get_elixir_for_team(team),
         "towers": [env.get_tower_hp(team, slot) for slot in range(3)]}
        for team in (0, 1)
    ]
    summary = None if not done else {0.0: "Red wins", 0.5: "Draw", 1.0: "Blue wins"}[
        score_from_towers(env)]
    board = {"setup": setup, "tick": env.get_current_tick(), "max_ticks": max_ticks,
             "units": units, "players": players, "decision": decision,
             "result": summary}
    if decision is not None:
        board["decision"] = dict(decision, cardName=card_name(decision["actionCardId"])
                                 if decision["actionCardId"] >= 0 else "Wait")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(board, allow_nan=False), encoding="utf-8")
    # A Windows file server may momentarily hold the previous snapshot open.
    for attempt in range(5):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.01)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--opp-deck", default="mirror",
                    help="'mirror' (the 2.6 Hog Cycle) or a meta_decks.json name")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-ticks", type=int, default=3600)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--out", default=None,
                    help="output JSON; default replays/demo_<checkpoint>_<deck>.json")
    ap.add_argument("--live-state", type=Path,
                    help="atomically publish local simulator snapshots while the match runs")
    ap.add_argument("--step-seconds", type=float, default=0.0,
                    help="minimum wall-clock pace per simulator decision in live mode")
    args = ap.parse_args()
    if args.max_ticks < 1 or args.seed < 0:
        ap.error("--max-ticks must be positive and --seed nonnegative")
    if not math.isfinite(args.step_seconds) or not 0 <= args.step_seconds <= 2:
        ap.error("--step-seconds must be between 0 and 2")
    if args.step_seconds and not args.live_state:
        ap.error("--step-seconds requires --live-state")

    # Lightweight by default: training may hold the GPU and 8 CPU workers.
    if args.device == "cpu":
        torch.set_num_threads(1)
    device = torch.device(args.device)

    ckpt_path = os.path.abspath(args.checkpoint)
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    opp_name, opp_deck, archetype = resolve_opponent(args.opp_deck)

    print(f"checkpoint : {ckpt_path}")
    try:
        net = load_net(ckpt_path, device)
    except Exception as exc:
        raise SystemExit(
            f"cannot load {ckpt_path}: {type(exc).__name__}: {exc}\n"
            "A checkpoint still being written by training will fail here. "
            "Pick the previous completed epoch, or wait for the next save.")
    env = CE(list(SHIPPED_DECK), opp_deck, args.max_ticks)
    env.seed(args.seed)
    env.reset()

    meta = checkpoint_meta(ckpt_path)
    publish = None
    if args.live_state is not None:
        if args.live_state.exists():
            ap.error("--live-state must point to a new output")
        args.live_state.parent.mkdir(parents=True, exist_ok=True)
        setup = {"checkpoint": os.path.basename(ckpt_path), "epoch": meta.get("epoch"),
                 "opponent": opp_name, "opponent_deck": [card_name(c) for c in opp_deck],
                 "seed": args.seed, "device": args.device}

        def publish(decision, done):
            write_live_board(args.live_state, env, setup, args.max_ticks, decision, done)

        publish(None, False)
    reward, steps, decisions, plays = play(net, env, device, math.ceil(args.max_ticks / SKIP),
                                          on_board=publish, step_seconds=args.step_seconds)

    out = args.out
    if not out:
        stem = os.path.splitext(os.path.basename(ckpt_path))[0]
        slug = "mirror" if args.opp_deck.lower() in ("", "mirror") else args.opp_deck
        out = os.path.join(ROOT, "replays", f"demo_{stem}_{slug}_seed{args.seed}.json")
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env.save_log(out)
    # The viewer's Agent Brain panel and per-tick decision labels read this.
    annotate_replay_with_agent_info(out, decisions, SKIP)

    with open(out, "r", encoding="utf-8") as fh:
        blob = json.load(fh)
    for tick in blob["ticks"]:
        if not decisions or "actionCardId" not in tick:
            continue
        decision = decisions[min(tick["tick"] // SKIP, len(decisions) - 1)]
        tick["inferenceMs"] = decision["inferenceMs"]
        tick["actionAccepted"] = decision["actionAccepted"]

    result = blob.get("result", {})
    loser = result.get("loserTeam", None)
    if loser == -1:
        outcome = "draw"
    elif loser == 0:
        outcome = "red"
    elif loser == 1:
        outcome = "blue"
    else:
        outcome = "unknown"

    blob["demoMeta"] = {
        "kind": "simulator replay",
        "note": "Playback of a completed local simulator match; not live capture.",
        "checkpoint_name": os.path.basename(ckpt_path),
        "checkpoint_meta": meta,
        "agent_deck": [{"id": c, "name": card_name(c)} for c in SHIPPED_DECK],
        "opponent_name": opp_name,
        "opponent_archetype": archetype,
        "opponent_deck": [{"id": c, "name": card_name(c)} for c in opp_deck],
        "opponent_policy": "C++ HeuristicOpponent",
        "seed": args.seed,
        "decisions": len(decisions),
        "card_attempts": sum(d["actionCardId"] != -1 for d in decisions),
        "agent_plays": len(plays),
        "inference": {"device": args.device, "n": len(decisions),
                      "median_ms": round(statistics.median(d["inferenceMs"] for d in decisions), 3),
                      "p95_ms": round(float(np.percentile([d["inferenceMs"] for d in decisions], 95)), 3)},
        "outcome": outcome,
        "result": result,
        "episode_reward": reward,
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    # Last writer: the replay is complete before demoMeta is added.
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(blob, fh, separators=(",", ":"))

    size_mb = os.path.getsize(out) / 1e6
    print(f"opponent   : {opp_name} ({len(opp_deck)} cards, heuristic)")
    print(f"decision   : {len(decisions)} net decisions, {len(plays)} cards played")
    print(f"outcome    : {outcome} (reward {reward:+.2f}), {blob.get('totalTicks', '?')} ticks")
    print(f"replay     : {out} ({size_mb:.1f} MB)")
    print("view       : run demo.ps1 -Mode 7 to serve and open it")


if __name__ == "__main__":
    main()
