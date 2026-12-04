"""Temporal association of visible units into tracks and deployments.

The unit detector reports what is on the board *now*. A deployment event is a
different fact: a body that was not there and has just appeared. Turning the
first into the second needs history, because

  * a troop is seen again on every frame, so "new unit" is meaningless without
    knowing what the previous frame held;
  * a *moving* troop is at a different tile every frame, so matching by tile
    alone re-detects it as a new deployment continuously;
  * multi-body cards (Skeletons, Minions, Barbarians) place several bodies at
    once, and one card must not be charged as several;
  * detections drop out for a frame or two under UI overlays, spells and
    overlap, and a gap is not a departure followed by a deployment;
  * a one-frame phantom (the UI-avatar Knights of board_filter.py, a spell
    effect) must not become a deployment at all.

The tracker is deliberately identity-agnostic about the *card*: the detector
labels bodies, and a body that has been on the board for a while can be seen as
a different class after a retrain or under a spell tint. A class change on an
already-tracked body is absorbed as a label correction, never emitted as a
second deployment. Emitting false deployments is the one failure that is worse
than a miss: the opponent-elixir model debits elixir that was never spent and
the observation reports opponent actions that never happened.

Team ownership is the detector's, cross-checked against the level-badge reading
(UnitObservation.team_from_badge). A body the two disagree on is *not* emitted
as an opponent deployment: our own troop crossing the bridge is exactly what a
half-of-the-board rule would mislabel, and the badge is the independent signal
that catches it. A missing badge is not a disagreement.

Coordinates are engine tiles (18 x 34), the frame `UnitObservation` already
carries. This module never converts; it only compares distances in that frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# --- association tuning ---

# How far a body may move between two observations and still be the same body.
# At 6 fps (the detector's default rate) a Hog Rider covers ~0.3 tiles per
# observation, so 2.6 leaves room for a fast unit plus a frame of jitter, while
# staying below the distance between two separate placements of one card.
MATCH_RADIUS_TILES = 2.6

# A body missed for a frame can have moved further before it is seen again.
MATCH_RADIUS_GROWTH_PER_MISS = 0.8

# Added to the distance when the detector names a different card. Same-class
# matches win ties, but a class flip on one body is still a match -- a wrong
# label must not spawn a duplicate deployment.
CLASS_SWITCH_PENALTY = 1.4

# Observations before a track counts as real. Two: a one-frame phantom cannot
# confirm, and a genuinely deployed troop is still in its spawn animation on
# the next frame, so this costs ~0.17 s at 6 fps.
CONFIRM_HITS = 2

# Observations a track may be absent before it is retired. Six at 6 fps is
# ~1 s, longer than a spell flash or an overlap and far shorter than a troop's
# lifetime.
MAX_MISSES = 6

# --- deployment grouping ---

# Bodies of one card appear within a couple of tiles of each other, at the same
# moment. A group is one deployment event with `bodies` recorded.
GROUP_RADIUS_TILES = 3.0
GROUP_WINDOW_TICKS = 6

# Below this, a new body is reported as "unconfirmed detection", not as a
# deployment. Never invent an opponent action from a weak reading.
MIN_DEPLOY_CONFIDENCE = 0.30


@dataclass
class UnitTrack:
    """One body followed across frames."""

    track_id: int
    card_sim_id: int
    unit_name: str
    team: int

    x: float
    y: float
    """Current engine-tile position, smoothed toward the observation so a
    jittering detector does not make a stationary troop look fast."""

    vx: float = 0.0
    vy: float = 0.0

    spawn_x: float = 0.0
    spawn_y: float = 0.0
    """First observed position. This is the deployment cell: a unit is
    stationary through its spawn animation and moves after, so the first
    sighting is the closest thing to the placement that vision can offer. A
    body first seen mid-run reports where it was seen, not where it started;
    the error is bounded by the gate and reported through `missed_at_spawn`."""

    first_tick: int = 0
    last_tick: int = 0
    first_frame: int = 0
    last_frame: int = 0
    first_wall_time_ms: float | None = None

    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    baseline: bool = False
    """The track was already visible on the tracker's FIRST board. Such a body
    is real but its appearance was never observed, so it can never be reported
    as a deployment -- this is the difference between "is on the board" and "was
    just played". Joining a match late, or a soldier that walked into the crop,
    must not be charged to the opponent."""

    emitted: bool = False
    """A confirmed deployment has been emitted for this track. Never reset, so
    no track can produce two events."""

    confidence: float = 1.0
    """Minimum confidence over the sightings that make up this track: the
    weakest reading is the one that limits what the track is worth."""

    team_from_badge: int | None = None
    label_corrections: int = 0
    missed_at_spawn: bool = False
    """The track was first seen after at least one gap, so its spawn cell is
    less certain. Recorded rather than silently accepted."""

    @property
    def is_opponent(self) -> bool:
        return self.team == 1

    @property
    def badge_contradicts(self) -> bool:
        return (self.team_from_badge is not None
                and self.team_from_badge != self.team)


@dataclass(frozen=True)
class DeploymentGroup:
    """One card's worth of newly appeared bodies."""

    card_sim_id: int
    unit_name: str
    team: int
    tick: int
    wall_time_ms: float
    tile_x: int
    tile_y: int
    """Centroid of the group, rounded to the tile grid."""

    bodies: int
    confidence: float
    track_ids: tuple[int, ...]
    missed_at_spawn: bool = False

    @property
    def is_opponent(self) -> bool:
        return self.team == 1


@dataclass
class TrackUpdate:
    """What one frame changed."""

    new_tracks: list[UnitTrack] = field(default_factory=list)
    """Tracks confirmed on this frame, in track order. Each appears once."""

    retired: list[UnitTrack] = field(default_factory=list)
    active: list[UnitTrack] = field(default_factory=list)

    @property
    def opponent_deployments(self) -> list[UnitTrack]:
        return [t for t in self.new_tracks if t.is_opponent]


def _distance(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


class UnitTracker:
    """Follows both teams' bodies frame to frame and reports new ones.

    Stateless per match only in the sense that a new match needs a new tracker:
    `reset()` clears every track, and the live loop calls it on the match
    transition so the previous match's bodies cannot be re-associated.
    """

    def __init__(
        self,
        *,
        match_radius: float = MATCH_RADIUS_TILES,
        radius_growth: float = MATCH_RADIUS_GROWTH_PER_MISS,
        class_penalty: float = CLASS_SWITCH_PENALTY,
        confirm_hits: int = CONFIRM_HITS,
        max_misses: int = MAX_MISSES,
        min_confidence: float = MIN_DEPLOY_CONFIDENCE,
    ):
        self.match_radius = match_radius
        self.radius_growth = radius_growth
        self.class_penalty = class_penalty
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.min_confidence = min_confidence

        self._tracks: list[UnitTrack] = []
        self._next_id = 0
        self.frames = 0
        #: Tracks whose badge contradicted their detector side, dropped from
        #: deployment reporting but still followed (they are real bodies).
        self.badge_rejected = 0
        self.low_confidence_rejected = 0

    # --- lifecycle ---

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0
        self.frames = 0
        self.badge_rejected = 0
        self.low_confidence_rejected = 0

    @property
    def tracks(self) -> list[UnitTrack]:
        return list(self._tracks)

    def visible(self, team: int | None = None) -> list[UnitTrack]:
        if team is None:
            return [t for t in self._tracks if t.confirmed]
        return [t for t in self._tracks if t.confirmed and t.team == team]

    # --- the per-frame step ---

    def update(self, units, tick: int, frame_index: int,
               wall_time_ms: float = 0.0) -> TrackUpdate:
        """Associate one frame's detections with the existing tracks.

        `units` are `UnitObservation`-like: `card_sim_id`, `unit_name`, `team`,
        `tile_x`, `tile_y`, `confidence`, and optionally `team_from_badge`.

        Detections are consumed in the order given, but the assignment is not:
        every legal (track, detection) pair is scored first and the cheapest
        taken first, so the result does not depend on the detector's ordering.
        """
        self.frames += 1
        detections = list(units)

        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            gate = (self.match_radius
                    + self.radius_growth * track.misses)
            for di, unit in enumerate(detections):
                if int(unit.team) != track.team:
                    continue
                distance = _distance(track.x, track.y,
                                     float(unit.tile_x), float(unit.tile_y))
                if distance > gate:
                    continue
                cost = distance
                if str(unit.unit_name) != track.unit_name:
                    cost += self.class_penalty
                pairs.append((cost, ti, di))

        pairs.sort(key=lambda p: (p[0], p[1], p[2]))
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        matched: dict[int, int] = {}

        for _cost, ti, di in pairs:
            if ti in used_tracks or di in used_detections:
                continue
            used_tracks.add(ti)
            used_detections.add(di)
            matched[ti] = di

        # --- update matched tracks ---
        for ti, di in matched.items():
            self._absorb(self._tracks[ti], detections[di], tick,
                         frame_index)

        # --- unmatched detections are new bodies ---
        new_tracks: list[UnitTrack] = []
        for di, unit in enumerate(detections):
            if di in used_detections:
                continue
            track = self._spawn(unit, tick, frame_index, wall_time_ms)
            self._tracks.append(track)
            if track.confirmed and not track.baseline:
                new_tracks.append(track)

        # --- update unmatched tracks, retire the old ---
        retired: list[UnitTrack] = []
        survivors: list[UnitTrack] = []
        for ti, track in enumerate(self._tracks):
            if ti not in matched and track.last_frame != frame_index:
                track.misses += 1
                if track.misses > self.max_misses:
                    retired.append(track)
                    continue
            survivors.append(track)
        self._tracks = survivors

        # --- confirm tracks that reached the hit threshold ---
        # A track spawned on this frame is confirmed inside _spawn and already
        # in `new_tracks`; older candidates are confirmed here.
        for track in self._tracks:
            if (not track.confirmed
                    and track.hits >= self.confirm_hits
                    and track.last_frame == frame_index):
                track.confirmed = True
                new_tracks.append(track)

        # A body from the baseline board confirms as a real track (it is one)
        # but is never a deployment.
        new_tracks = [t for t in new_tracks if not t.baseline]
        new_tracks.sort(key=lambda t: t.track_id)
        return TrackUpdate(new_tracks=new_tracks, retired=retired,
                           active=self.tracks)

    # --- internals ---

    def _spawn(self, unit, tick: int, frame_index: int, wall_time_ms: float) -> UnitTrack:
        track = UnitTrack(
            track_id=self._next_id,
            card_sim_id=int(getattr(unit, "card_sim_id", -1)),
            unit_name=str(getattr(unit, "unit_name", "")),
            team=int(getattr(unit, "team", -1)),
            x=float(unit.tile_x),
            y=float(unit.tile_y),
            spawn_x=float(unit.tile_x),
            spawn_y=float(unit.tile_y),
            first_tick=tick,
            last_tick=tick,
            first_frame=frame_index,
            last_frame=frame_index,
            first_wall_time_ms=wall_time_ms,
            hits=1,
            confidence=float(getattr(unit, "confidence", 1.0)),
            team_from_badge=getattr(unit, "team_from_badge", None),
            missed_at_spawn=False,
        )
        self._next_id += 1
        # The first board is a baseline, not evidence of a play: anything on it
        # may have been there before perception started.
        track.baseline = self.frames <= 1
        # A body seen once is not a deployment yet. One seen twice is, and the
        # confirmation can be immediate here because this frame is its first:
        # nothing has had a chance to previously confirm it.
        if self.confirm_hits <= 1:
            track.confirmed = True
        return track

    def _absorb(self, track: UnitTrack, unit, tick: int,
                frame_index: int) -> None:
        new_x = float(unit.tile_x)
        new_y = float(unit.tile_y)
        # Exponential smoothing: 0.6 toward the new observation. The engine
        # steps at 1/10 s and detections arrive at ~6 Hz, so the velocity is a
        # rough guide, not a measurement; it exists to widen the gate for a
        # mover, not to predict.
        alpha = 0.6
        track.vx = (new_x - track.x) * alpha
        track.vy = (new_y - track.y) * alpha
        track.x += track.vx
        track.y += track.vy

        if str(unit.unit_name) != track.unit_name:
            track.label_corrections += 1
            # Two consistent disagreements mean the first label was the wrong
            # one (e.g. a Knight read as a Mini P.E.K.K.A. on one frame). The
            # track keeps its id either way; the deployment cell is unchanged.
            if track.label_corrections >= 2:
                track.unit_name = str(unit.unit_name)
                track.card_sim_id = int(getattr(unit, "card_sim_id", -1))
                track.label_corrections = 0

        if track.misses and not track.confirmed:
            # A gap before the track was confirmed: its spawn cell is the last
            # sighting rather than the first one of an unbroken run.
            track.missed_at_spawn = True
        track.misses = 0
        track.hits += 1
        track.last_tick = tick
        track.last_frame = frame_index
        track.confidence = min(track.confidence,
                               float(getattr(unit, "confidence", 1.0)))
        badge = getattr(unit, "team_from_badge", None)
        if badge is not None:
            track.team_from_badge = int(badge)


def group_deployments(tracks, *, tick: int, wall_time_ms: float = 0.0,
                      radius: float = GROUP_RADIUS_TILES,
                      window_ticks: int = GROUP_WINDOW_TICKS,
                      min_confidence: float = MIN_DEPLOY_CONFIDENCE,
                      ) -> list[DeploymentGroup]:
    """Collapse one frame's new tracks into per-card deployments.

    Bodies are grouped when they share a card name, a team and a tick window,
    and lie within `radius` of the group's first body. A card that spawns three
    Skeletons therefore emits ONE deployment with `bodies=3`, while two
    Skeletons played a lane apart stay separate.

    Tracks with a contradicting badge or below `min_confidence` are dropped
    here: this function is the last place before an opponent action is
    reported, so the conservative decision belongs here.
    """
    groups: list[DeploymentGroup] = []
    claimed: set[int] = set()
    ordered = sorted(tracks, key=lambda t: (t.team, t.track_id))

    for track in ordered:
        if track.track_id in claimed:
            continue
        if track.badge_contradicts:
            continue
        if track.confidence < min_confidence:
            continue

        members = [track]
        claimed.add(track.track_id)
        for other in ordered:
            if other.track_id in claimed:
                continue
            if other.team != track.team:
                continue
            if other.unit_name != track.unit_name:
                continue
            if other.badge_contradicts or other.confidence < min_confidence:
                continue
            if abs(other.first_tick - track.first_tick) > window_ticks:
                continue
            if _distance(track.spawn_x, track.spawn_y,
                         other.spawn_x, other.spawn_y) > radius:
                continue
            members.append(other)
            claimed.add(other.track_id)

        xs = [m.spawn_x for m in members]
        ys = [m.spawn_y for m in members]
        first = min(members, key=lambda member: (member.first_tick, member.first_frame))
        groups.append(DeploymentGroup(
            card_sim_id=track.card_sim_id,
            unit_name=track.unit_name,
            team=track.team,
            # The FIRST sighting, not the confirmation frame: a deployment is
            # only confirmed on its second observation, so stamping the event
            # with `tick` would report every card ~one sample interval late --
            # and the sample interval at 1 Hz is 10 ticks. Timing resolution
            # is therefore the capture interval, stated rather than hidden.
            tick=first.first_tick,
            wall_time_ms=(wall_time_ms if first.first_wall_time_ms is None else first.first_wall_time_ms),
            tile_x=int(round(sum(xs) / len(xs))),
            tile_y=int(round(sum(ys) / len(ys))),
            bodies=len(members),
            confidence=min(m.confidence for m in members),
            track_ids=tuple(sorted(m.track_id for m in members)),
            missed_at_spawn=any(m.missed_at_spawn for m in members),
        ))
    return groups
