"""Does the trained policy actually consume the opponent cycle features?

Builds one baseline observation with no enemy deployments and one with
confirmed enemy plays (via live/opponent_cycle.py), feeds both through the
isolated checkpoint with the SAME recurrent state and the same legal-action
mask, and reports the real differences. It does not force a different action:
if the two agree, that is the result.

    python perception/tools/check_opponent_observation.py \
        --ckpt integration/checkpoints/epoch_207.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for path in (str(_ROOT), str(_ROOT / "python_ai"),
             str(_ROOT / "perception")):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np

from contracts import (  # noqa: E402
    GameState,
    Phase,
    PlacementEvent,
    TowerObservation,
)
from live.opponent_cycle import OpponentCycle  # noqa: E402

FULL = TowerObservation(hp_fraction=1.0, hp_measured=True)
DECK = [10, 1, 41, 25, 7, 2, 6, 5]
GIANT = 2
NOW_S = 30.0
NOW_TICK = int(round(NOW_S * 10.0))


def board() -> GameState:
    return GameState(
        units=(), my_elixir=5.0, my_hand=(10, 1, 41, 25),
        seconds_elapsed=NOW_S, phase=Phase.SINGLE,
        own_king=FULL, own_princess_left=FULL, own_princess_right=FULL,
        opp_king=FULL, opp_princess_left=FULL, opp_princess_right=FULL)


def play(card_id, tick) -> PlacementEvent:
    return PlacementEvent(
        tick=tick, wall_time_ms=float(tick * 100.0), card_sim_id=card_id,
        card_real_name="Giant", team=1, tile_x=9, tile_y=8,
        confidence=0.9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path,
                    default=_ROOT / "integration/checkpoints/epoch_207.pt")
    args = ap.parse_args()

    import torch
    from python_ai import engine_constants as EC
    from python_ai.rl.abilities import ability_engine_slots
    from python_ai.deck import DEFAULT_DECK
    from live.mvp_loop import NeuralPolicy

    torch.set_num_threads(min(2, torch.get_num_threads()))
    policy = NeuralPolicy(
        args.ckpt,
        deck_ability_slots=len(ability_engine_slots(list(DEFAULT_DECK))),
        tactical=False, checkpoint_mode=True)
    net, encoder = policy.net, policy.encoder

    cycle = OpponentCycle()
    confirmed = cycle.record_new([play(GIANT, NOW_TICK - 20),
                                  play(DECK[3], NOW_TICK - 5)])
    obs0 = encoder.encode(board())
    obs1 = encoder.encode(board(), opponent_plays=cycle.plays)
    changed = np.flatnonzero(np.abs(obs0 - obs1) > 1e-9)

    print(f"checkpoint: {args.ckpt.name} (episodes {policy.episodes})")
    print(f"confirmed enemy plays: {confirmed}")
    print(f"cycle pairs: {cycle.plays}")
    print(f"observation shape: {obs0.shape} (expected 13977)")
    print(f"features changed: {len(changed)} -> {changed.tolist()}")
    inside = bool(np.all((changed >= EC.CYCLE_START) &
                         (changed < EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE)))
    print(f"cycle block start: {EC.CYCLE_START}; changed inside it: {inside}")

    with torch.no_grad():
        t0 = torch.as_tensor(obs0, dtype=torch.float32).unsqueeze(0)
        t1 = torch.as_tensor(obs1, dtype=torch.float32).unsqueeze(0)
        f0, e0, s0, hi0 = net.extract_features_hires(t0)
        f1, e1, s1, hi1 = net.extract_features_hires(t1)
        mask0 = net.affordability_mask(t0)
        mask1 = net.affordability_mask(t1)
        hidden = (torch.zeros(1, net.lstm_hidden), torch.zeros(1, net.lstm_hidden)) \
            if hasattr(net, "lstm_hidden") else (torch.zeros(1, 256), torch.zeros(1, 256))
        l0, _a10, _a20, _v0, h0 = net.step_lstm_and_card(f0, hidden, mask0)
        l1, _a11, _a21, _v1, h1 = net.step_lstm_and_card(f1, hidden, mask1)

    print(f"legal mask identical: {bool(torch.equal(mask0, mask1))} "
          f"({int(mask0.sum())} of {mask0.numel()} actions legal)")
    print(f"logit max |diff|: {float((l0 - l1).abs().max()):.6g}")
    print(f"logit L2 diff: {float((l0 - l1).norm()):.6g} "
          f"(L2 of baseline {float(l0.norm()):.4f})")
    p0, p1 = torch.softmax(l0, -1), torch.softmax(l1, -1)
    print(f"probability max |diff|: {float((p0 - p1).abs().max()):.6g}")
    print(f"argmax slots: {int(l0.argmax())} vs {int(l1.argmax())} "
          f"({'same' if int(l0.argmax()) == int(l1.argmax()) else 'DIFFERENT'})")
    print(f"baseline top prob: {float(p0.max()):.6f}; "
          f"with history: {float(p1.max()):.6f}")
    hx0, cx0 = h0
    hx1, cx1 = h1
    print(f"recurrent state shapes: h {tuple(hx0.shape)}, "
          f"c {tuple(cx0.shape)}; finite: "
          f"{bool(torch.isfinite(hx1).all() and torch.isfinite(cx1).all())}")
    print(f"hidden state max |diff|: {float((hx0 - hx1).abs().max()):.6g}")

    with torch.no_grad():
        # A second step from each state must keep working, i.e. the history
        # block does not break recurrence.
        l0b, *_r0, h0b = net.step_lstm_and_card(f0, h0, mask0)
        l1b, *_r1, h1b = net.step_lstm_and_card(f1, h1, mask1)
    print(f"second step finite: {bool(torch.isfinite(l0b).all() and torch.isfinite(l1b).all())}; "
          f"shapes {tuple(l0b.shape)} vs {tuple(l1b.shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
