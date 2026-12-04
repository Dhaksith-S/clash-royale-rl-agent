"""Detecting the opponent's card deployments from visible units.

The two sides are deliberately asymmetric. Ours needs no model: a card leaving
a hand slot is a placement and its replacement is the next queue entry
(readers/hand.infer_play_from_hand_change), so our card identity and timing are
free and exactly labelled; only the tile comes from the board. The opponent's
side has no hand to read, so a deployment must be inferred from bodies
*appearing*.

This module does not run an object detector of its own. The vendored
ClashRoyaleBuildABot unit detector already reports every visible body with a
class, a tile and a confidence on every frame (`state.enemies` / `state.allies`,
through live/adapter.py); training or vendoring a second detector would be a
worse use of the project's remaining time and would disagree with the one the
rest of the pipeline is calibrated against. What was missing is temporal:
turning a stream of per-frame bodies into "a card was deployed here, now".

That is `track/unit_tracks.py`'s job. This class is the thin composition of it
with the card map and the engine's mirrored tile convention.

What this can and cannot see, stated because the difference is easy to
overstate:

  CAN    troops and buildings, once a body has been observed on two frames;
         multi-body cards as one deployment; identity through the map; a
         deployment cell accurate to the first sighting of a stationary spawn.
  CANNOT spells (they spawn no body), a troop that appears already inside an
         existing body's association radius, or a placement whose first
         frames fall under a UI overlay. These are misses, never inventions.

`detect` is therefore not "detect a card on screen" but "report a new body
cluster as a card deployment, with the evidence that supports it". A frame
whose bodies the tracker cannot associate contributes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from contracts import PlacementEvent
from track.unit_tracks import (
    MIN_DEPLOY_CONFIDENCE,
    UnitTracker,
    group_deployments,
)

# Detector rate, in frames per second. A match produces ~20 placements a minute,
# so 30 fps would be waste; 6 fps is the loop's default sample rate and is what
# the association radii above are tuned for.
DEFAULT_DETECT_FPS = 6.0

# Two detections of the same card within this many ticks and tiles are one
# placement. The tracker already prevents a moving body from repeating; this
# second gate catches a split detection (two bodies of one card reported a
# frame apart, beyond the group radius).
SUPPRESS_WITHIN_TICKS = 12
SUPPRESS_WITHIN_TILES = 3.5

# Engine board height, for the team-1 mirror. The engine's board is 34 rows and
# `PlacementEvent.tile_y` is in that frame; see contracts.py.
ENGINE_BOARD_HEIGHT = 34


class DetectorNotTrainedError(NotImplementedError):
    """Kept for callers that branched on the old unimplemented detector.

    Nothing in the tree raises this any more: the deployment path is the
    tracker, not a trained model. Kept as an alias so an old import fails
    loudly rather than silently.
    """


@dataclass
class Detection:
    """A raw deployment detection, before suppression and mapping."""

    tick: int
    wall_time_ms: float
    card_real_name: str
    tile_x: int
    tile_y: int
    confidence: float
    is_evolution: bool = False
    bodies: int = 1
    """How many bodies this one card placed. Diagnosis only: the elixir cost
    belongs to the card, not to the body count."""


@dataclass
class PlacementSuppressor:
    """Collapses repeat detections of one placement into a single event.

    Stateful and order-dependent: feed detections in tick order. The tracker
    already suppresses a body seen on consecutive frames; this is a second,
    cheaper gate for the case where one card's bodies are reported far enough
    apart to form two groups.
    """

    within_ticks: int = SUPPRESS_WITHIN_TICKS
    within_tiles: float = SUPPRESS_WITHIN_TILES
    _recent: list[Detection] = field(default_factory=list)

    def accept(self, detection: Detection) -> bool:
        self._recent = [
            d for d in self._recent
            if detection.tick - d.tick <= self.within_ticks
        ]
        for previous in self._recent:
            if previous.card_real_name != detection.card_real_name:
                continue
            dx = previous.tile_x - detection.tile_x
            dy = previous.tile_y - detection.tile_y
            if (dx * dx + dy * dy) ** 0.5 <= self.within_tiles:
                return False
        self._recent.append(detection)
        return True


class OpponentPlacementDetector:
    """Turns per-frame `UnitObservation`s into opponent deployment events.

    One instance per match: the tracker holds history. `reset()` clears it on
    the match transition, exactly as the hand tracker and ledger do, so a
    previous match's bodies cannot be associated into this one's first frame.

    `geometry` is optional and used only for the team-1 mirror; without it the
    engine's 34-row board is assumed, which is what the live adapter produces.
    """

    def __init__(self, geometry=None, model_path=None,
                 detect_fps: float = DEFAULT_DETECT_FPS,
                 min_confidence: float = MIN_DEPLOY_CONFIDENCE,
                 tracker: UnitTracker | None = None):
        self.geometry = geometry
        #: Retained for API compatibility with the earlier stub. No model is
        #: loaded: the vendored detector already produces the bodies.
        self.model_path = model_path
        self.detect_fps = detect_fps
        self.min_confidence = min_confidence
        self.tracker = tracker or UnitTracker(min_confidence=min_confidence)
        self.suppressor = PlacementSuppressor()
        self.unmapped_labels: list[str] = []
        self.deployments: list[PlacementEvent] = []
        """Every deployment emitted this match, in order. This is the opponent
        placement history the observation's cycle block is built from."""

    # --- lifecycle ---

    def reset(self) -> None:
        self.tracker.reset()
        self.suppressor = PlacementSuppressor()
        self.unmapped_labels.clear()
        self.deployments.clear()

    # --- per-frame entry point ---

    def detect(self, units, tick: int, frame_index: int = 0,
               wall_time_ms: float = 0.0) -> list[Detection]:
        """One frame's `UnitObservation`s -> new opponent deployments.

        Bodies of either team are tracked (our own must suppress association
        against the opponent's), but only team 1 is reported -- and only when
        the level badge does not contradict the detector's side.
        """
        update = self.tracker.update(units, tick=tick,
                                     frame_index=frame_index,
                                     wall_time_ms=wall_time_ms)

        # Count the two conservative drops here, where the *tracker* knows the
        # body existed: a badge contradiction is a real body on the wrong
        # side, not a detection failure, and the two must not be conflated.
        for track in update.new_tracks:
            if track.is_opponent and track.badge_contradicts:
                self.tracker.badge_rejected += 1
            elif track.is_opponent and track.confidence < self.min_confidence:
                self.tracker.low_confidence_rejected += 1

        groups = group_deployments(
            update.new_tracks, tick=tick, wall_time_ms=wall_time_ms,
            min_confidence=self.min_confidence)

        detections: list[Detection] = []
        for group in groups:
            if not group.is_opponent:
                continue
            if group.card_sim_id < 0:
                # No simulator counterpart: the body is real but its card
                # cannot be named from the map. Counted, not guessed.
                if group.unit_name not in self.unmapped_labels:
                    self.unmapped_labels.append(group.unit_name)
                continue
            detection = Detection(
                tick=group.tick,
                wall_time_ms=group.wall_time_ms,
                card_real_name=group.unit_name,
                tile_x=group.tile_x,
                tile_y=group.tile_y,
                confidence=group.confidence,
                bodies=group.bodies,
            )
            if self.suppressor.accept(detection):
                detections.append(detection)
        return detections

    # --- mapping ---

    def to_events(self, detections: list[Detection]) -> list[PlacementEvent]:
        """Map detections to events, applying the card map and the team-1
        mirror once, here: `PlacementEvent.tile_y` is already mirrored for team
        1 (contracts.py)."""
        import mapping  # imported here so this module works without the map

        height = (self.geometry.height if self.geometry is not None
                  else ENGINE_BOARD_HEIGHT)
        events: list[PlacementEvent] = []
        for detection in detections:
            try:
                entry = mapping.resolve(detection.card_real_name)
            except mapping.UnknownCardError:
                # A detector label outside the map's vocabulary. Skipping is
                # the conservative choice; inventing an id would charge the
                # elixir ledger for a card that may not exist.
                if detection.card_real_name not in self.unmapped_labels:
                    self.unmapped_labels.append(detection.card_real_name)
                continue
            event = PlacementEvent(
                tick=detection.tick,
                wall_time_ms=detection.wall_time_ms,
                card_sim_id=entry.sim_id_for(detection.is_evolution),
                card_real_name=entry.real_name,
                team=1,
                tile_x=detection.tile_x,
                tile_y=(height - 1) - detection.tile_y,
                confidence=detection.confidence,
                is_evolution=detection.is_evolution,
            )
            events.append(event)
        self.deployments.extend(events)
        return events

    def step(self, units, tick: int, frame_index: int = 0,
             wall_time_ms: float = 0.0) -> list[PlacementEvent]:
        """The two stages in the order a caller wants them."""
        return self.to_events(self.detect(units, tick=tick,
                                          frame_index=frame_index,
                                          wall_time_ms=wall_time_ms))
