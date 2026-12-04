"""Confirmed opponent plays -> the engine's opponent card-cycle block.

`ClashEnv.note_played_card(1, card_id)` is the engine's recorder for what the
opponent has shown, and it is the only thing that fills the two
NUM_CARD_IDS-wide cycle blocks after the extra scalars
(`ClashEnv::extractObservationForTeam`). The live loop does not observe
through the engine: it builds an observation with
`python_ai.models.perception_encoder.encode(GameState)`, so without a bridge
the cycle block is permanently zero and the policy never learns what the
opponent has played.

This class is that bridge and nothing more. It records CONFIRMED
`PlacementEvent`s (from live/opponent_state.py, i.e. bodies the tracker saw
appear on two frames) and hands the `(tick, card_id)` pairs to
`encode(..., opponent_plays=...)`. `apply_to_env` does the same through
`note_played_card` for a caller that owns a simulator, replaying each play at
its own tick so the recency ages match.

The rules it exists to enforce:

  * Only team 1. Our own deployments are already in our hand and must never
    enter the opponent's history.
  * Only known simulator cards. `UNKNOWN_CARD_SIM_ID` (a real card absent
    from the roster) and out-of-range ids are dropped and counted, not mapped
    onto a neighbouring card -- that would claim the opponent holds a card
    they may not.
  * Each play exactly once. The estimator republishes its whole match history
    every board, so recordings are keyed by `(tick, card_id, tile_x, tile_y)`
    and a repeat is ignored.
  * Chronological order. A play always lands after the plays already
    recorded; an out-of-order frame is inserted at its tick rather than
    appended out of order, and the encoder keeps the LAST play per card.

Nothing here synthesises elixir or a hidden hand: only a confirmed body is a
play.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from contracts import UNKNOWN_CARD_SIM_ID


@dataclass(frozen=True, order=True)
class CyclePlay:
    """One confirmed opponent play, stamped with the board it first appeared."""

    tick: int
    card_sim_id: int

    def as_pair(self) -> tuple[int, int]:
        return (self.tick, self.card_sim_id)


def _num_card_ids() -> int:
    """Registry width, from the engine rather than restated."""
    import clash_royale_env  # noqa: PLC0415

    return int(clash_royale_env.ClashRoyaleEnv.NUM_CARD_IDS)


class OpponentCycle:
    """One match's confirmed opponent plays, in chronological order.

    One instance per match: `reset()` on the match transition, exactly like
    the hand tracker and the elixir ledger, so a previous match's plays cannot
    leak into this one's observation.
    """

    def __init__(self) -> None:
        self._plays: list[CyclePlay] = []
        self._seen: set[tuple[int, int, int, int]] = set()
        self._applied: set[tuple[int, int]] = set()
        self.ignored = 0
        """Events dropped for having no simulator card id, or for not being
        the opponent's. Counted so a silent zero is diagnosable."""

    # --- lifecycle ---

    def reset(self) -> None:
        self._plays.clear()
        self._seen.clear()
        self._applied.clear()
        self.ignored = 0

    # --- recording ---

    @property
    def plays(self) -> tuple[tuple[int, int], ...]:
        """`(tick, card_sim_id)` pairs, oldest first, for the encoder."""
        return tuple(play.as_pair() for play in self._plays)

    @property
    def cards_played(self) -> tuple[int, ...]:
        """Card ids in play order, repeats included. Reporting only."""
        return tuple(play.card_sim_id for play in self._plays)

    def record(self, event) -> bool:
        """Record one PlacementEvent. True if it was new.

        A friendly event, an unknown card id or a repeat of an already
        recorded play changes nothing and is not guessed into a slot.
        """
        if int(getattr(event, "team", -1)) != 1:
            return False
        card_id = int(getattr(event, "card_sim_id", UNKNOWN_CARD_SIM_ID))
        if card_id < 0 or card_id >= _num_card_ids():
            self.ignored += 1
            return False
        tick = max(0, int(getattr(event, "tick", 0)))
        key = (card_id, tick,
               int(getattr(event, "tile_x", 0)),
               int(getattr(event, "tile_y", 0)))
        if key in self._seen:
            return False
        self._seen.add(key)

        play = CyclePlay(tick=tick, card_sim_id=card_id)
        if not self._plays or tick >= self._plays[-1].tick:
            self._plays.append(play)
        else:
            index = bisect.bisect_right([p.tick for p in self._plays], tick)
            self._plays.insert(index, play)
        return True

    def record_new(self, events) -> int:
        """Record a whole republished history. Returns how many were new."""
        return sum(1 for event in events if self.record(event))

    # --- the simulator path ---

    def apply_to_env(self, env) -> int:
        """Replay every recorded play into `env` with `note_played_card`.

        Each play is noted at its OWN tick, with the env's clock restored
        afterwards, so the recency ages the env encodes match the live ones.
        A play is noted once per recorder: the estimator republishes its
        history, and noting it twice would move the recorded tick forward.
        """
        for play in self._plays:
            pair = play.as_pair()
            if pair in self._applied:
                continue
            restore = int(env.get_current_tick())
            env.set_current_tick(play.tick)
            env.note_played_card(1, play.card_sim_id)
            env.set_current_tick(restore)
            self._applied.add(pair)
        return len(self._applied)
