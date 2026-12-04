"""The opponent's state, reconstructed from what is visible: one object.

Three trackers already exist and each answers one question -- `what was
played` (track/unit_tracks.py through detect/placements.py), `what deck and
cycle is it` (track/opp_deck.py, track/cycle.py), `what can they afford`
(track/opp_elixir.py). This class is their composition and nothing else: it
owns one of each for the current match, feeds them in the order the facts
depend on each other, and reports a single `OpponentEstimate`.

Two rules it exists to enforce:

  * **Played, then afford.** Elixir is regenerated up to the play's tick before
    the cost is debited, because the opponent could have regenerated into the
    card on the way. Debiting first fires the missed-placement alarm on a
    legitimate play.
  * **Every number is an estimate and says so.** `elixir`, `deck` and `cycle`
    are derived, not read; there is no opponent bar and no opponent hand on
    screen. The dataclass carries confidence per field rather than presenting
    them as facts, and `flags` names the ways the estimate is known to be weak.

The deployment history this produces is also the only source from which the
engine's opponent-cycle observation block can be filled: the encoder leaves it
zero, and `ClashEnv.note_played_card(1, id)` per play is the documented way to
populate it (python_ai/models/perception_encoder.py's docstring). Feeding that
into the live observation is opt-in; see docs and mvp_loop's `--opp-elixir`.

Nothing here reads pixels. The caller supplies `UnitObservation`s from the
adapter, so this module is testable against recorded unit streams with no
capture stack and no ONNX runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contracts import (
    UNKNOWN_CARD_SIM_ID,
    Phase,
    PlacementEvent,
)
from detect.placements import DEFAULT_DETECT_FPS, OpponentPlacementDetector
from track.opp_deck import OpponentDeckTracker
from track.opp_elixir import OpponentElixirTracker


def _engine_cost(card_sim_id: int) -> float | None:
    """Elixir cost from the engine registry, the same table the policy's
    affordability mask reads. None rather than a guess."""
    if card_sim_id is None or card_sim_id < 0:
        return None
    try:
        import clash_royale_env as engine  # noqa: PLC0415
        return float(engine.get_card_info(int(card_sim_id))["cost"])
    except Exception:                                   # noqa: BLE001
        return None


@dataclass(frozen=True)
class OpponentEstimate:
    """What the sensor believes about the opponent right now."""

    new_deployments: tuple[PlacementEvent, ...] = ()
    deployments: tuple[PlacementEvent, ...] = ()
    """All deployments observed this match, oldest first. This is the
    opponent's placement history."""

    deck: tuple[int, ...] = ()
    deck_known: int = 0
    deck_confidence: float = 0.0
    cycle_hand: tuple[int, ...] = ()
    cycle_next: int = UNKNOWN_CARD_SIM_ID
    cycle_confidence: float = 0.0

    elixir: float = 0.0
    elixir_confidence: float = 0.0
    elixir_spent: float = 0.0
    unknown_cost_plays: int = 0

    bodies_seen: int = 0
    enemy_bodies: int = 0
    tracks: int = 0

    flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_measurable(self) -> bool:
        """Whether any opponent fact exists yet. False on a fresh match, and
        False on a stream where nothing has been detected -- the caller can
        then report "no evidence" rather than a zero that looks like a value.
        """
        return bool(self.new_deployments or self.deployments)


class OpponentStateEstimator:
    """Owns the opponent trackers for one match.

    `phase` is passed per update rather than stored: it is the sensor's reading
    of the screen, and the elixir model needs it for the regeneration rate. A
    caller with no schedule passes SINGLE, which under-counts regeneration
    after 2:00 -- an over-estimate of what they can afford, so the negative
    alarm stays honest (it fires late, never falsely).
    """

    def __init__(self, *, detect_fps: float = DEFAULT_DETECT_FPS,
                 geometry=None, cost_lookup=None,
                 min_confidence: float | None = None):
        kwargs = {}
        if min_confidence is not None:
            kwargs["min_confidence"] = min_confidence
        self.detector = OpponentPlacementDetector(
            geometry=geometry, detect_fps=detect_fps, **kwargs)
        self.deck = OpponentDeckTracker()
        self.elixir = OpponentElixirTracker()
        self._cost_lookup = cost_lookup or _engine_cost
        self._last_tick = 0
        self._flags: list[str] = []

    # --- lifecycle ---

    def reset(self) -> None:
        """A new match: fresh deck discovery, fresh elixir, no history."""
        self.detector.reset()
        self.deck = OpponentDeckTracker()
        self.elixir = OpponentElixirTracker()
        self._last_tick = 0
        self._flags.clear()

    # --- per board ---

    def update(self, units, tick: int, frame_index: int = 0,
               wall_time_ms: float = 0.0,
               phase: Phase = Phase.SINGLE) -> OpponentEstimate:
        """Fold one perceived board into the opponent model.

        `tick` must be non-decreasing; the elixir model refuses to run
        backwards. A caller that restarts the clock (a new match) calls
        `reset()` first, which is what the live loop does on its transition.
        """
        tick = max(0, int(tick))
        if tick < self._last_tick:
            raise ValueError(
                f"opponent estimator tick went backwards: {self._last_tick} -> "
                f"{tick}. Call reset() at a match boundary.")
        self._last_tick = tick

        new_events = self.detector.step(list(units), tick=tick,
                                        frame_index=frame_index,
                                        wall_time_ms=wall_time_ms)

        # Regenerate first, then debit: they could have regenerated into the
        # card on the way to the tile.
        self.elixir.advance_to(tick, phase)
        for event in new_events:
            cost = self._cost_lookup(event.card_sim_id)
            self.elixir.on_play(cost, tick)
            self.deck.on_play(event.card_sim_id, tick)

        for label in self.detector.unmapped_labels:
            flag = f"opp_unmapped:{label}"
            if flag not in self._flags:
                self._flags.append(flag)

        flags = list(self.elixir.flags()) + list(self.deck.flags()) + self._flags
        if self.detector.tracker.badge_rejected:
            flags.append("opp_badge_rejected")

        enemies = [u for u in units if int(getattr(u, "team", -1)) == 1]
        cycle = self.deck.cycle
        return OpponentEstimate(
            new_deployments=tuple(new_events),
            deployments=tuple(self.detector.deployments),
            deck=tuple(self.deck.known),
            deck_known=len(self.deck.known),
            deck_confidence=self.deck.confidence,
            cycle_hand=tuple(cycle.hand),
            cycle_next=cycle.next_card,
            cycle_confidence=cycle.confidence,
            elixir=float(self.elixir.value),
            elixir_confidence=self.elixir.confidence,
            elixir_spent=float(self.elixir.spent),
            unknown_cost_plays=self.elixir.unknown_cost_plays,
            bodies_seen=len(list(units)),
            enemy_bodies=len(enemies),
            tracks=len(self.detector.tracker.tracks),
            flags=tuple(dict.fromkeys(flags)),
        )

    # --- reporting ---

    @staticmethod
    def summary(estimate: OpponentEstimate) -> str:
        """One line, for a loop that prints a row per decision."""
        if not estimate.is_measurable:
            return "opponent: no deployment evidence yet"
        deck = ",".join(str(c) for c in estimate.deck) or "?"
        return (f"opponent: {len(estimate.deployments)} deployments, "
                f"deck {estimate.deck_known}/8 [{deck}], "
                f"elixir {estimate.elixir:.1f} "
                f"(est, conf {estimate.elixir_confidence:.2f}), "
                f"spent {estimate.elixir_spent:.0f}")


def phase_or_single(phase) -> Phase:
    """Coerce a phase-like value, defaulting to SINGLE for None."""
    return phase if isinstance(phase, Phase) else Phase.SINGLE
