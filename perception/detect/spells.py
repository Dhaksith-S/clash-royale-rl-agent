"""Spell events: the interface, and why nothing here detects one yet.

Deployment detection reads bodies appearing on the board, so a spell is
invisible to it: Fireball, The Log, Arrows, Zap, Rocket and Freeze spawn no
body at all (or, for the Log, a moving projectile the unit tracker does not
model). Their effect on the opponent's deck and elixir is real, so the
opponent model currently UNDER-counts what they have played: a spell costs
elixir that `OpponentElixirTracker` never debits, and a spell never enters
the opponent cycle block.

Measured what exists, rather than assumed:

  * `perception/tests/assets/` holds a hand strip, one tower-HP numeral crop
    and one replay JSON. None contains a spell being cast.
  * `integration/frames_appear` is a synthetic reveal of a single Giant, built
    by tools/make_temporal_fixture.py; it has no spell in it.
  * No spell detector, template set or labelled recording is in the repo, and
    the vendored CRBAB detector classifies bodies, not spell effects.

So this module defines the contract a future detector fills and refuses to
invent results. A caller wires `SpellEvent`s into
`live/opponent_cycle.py` exactly as deployment events; nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpellEvent:
    """One spell the opponent cast, at the tick its effect was first seen.

    `card_sim_id` follows the same convention as PlacementEvent: a registry
    id, or UNKNOWN_CARD_SIM_ID for a real spell absent from the roster. A
    detector that cannot name the spell reports UNKNOWN_CARD_SIM_ID rather
    than the nearest spell; charging the opponent's cycle for the wrong spell
    is worse than missing the play.
    """

    tick: int
    card_sim_id: int
    tile_x: int
    tile_y: int
    confidence: float


class SpellDetector:
    """The interface a spell detector will implement. Not implemented."""

    def reset(self) -> None:
        """A new match: forget the previous match's effects."""

    def detect(self, frame_rgb, tick: int, wall_time_ms: float = 0.0):
        """One frame -> the spells newly confirmed in it.

        Expected evidence is the effect footprint (the Fireball blast, the Log's
        furrow, Zap's flash), not the enemy bodies -- those are already
        tracked. Return only confirmed spells; a missed spell is a miss, never
        a guess.
        """
        raise NotImplementedError(
            "no validated spell detector: the repo holds no spell recording "
            "or template set (see this module's docstring)")
