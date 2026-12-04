"""Opponent deployment detection: bodies -> tracks -> one event per card.

Every test here drives the tracker with a synthesized unit stream, which is the
right instrument for the questions being asked: the arithmetic of association,
suppression and elixir does not depend on the detector's pixels, and a synthetic
stream can state exactly what was present on each frame. The detector's own
per-frame accuracy is a separate measurement (README's *Findings* 8), and the
end-to-end chain against a real frame is exercised in
test_opponent_perception_chain.py.
"""

from __future__ import annotations

import pytest

from contracts import Phase, PlacementEvent, UNKNOWN_CARD_SIM_ID, UnitObservation
from detect.placements import OpponentPlacementDetector, PlacementSuppressor, Detection
from live.opponent_state import OpponentStateEstimator
from track.unit_tracks import UnitTracker, group_deployments


def unit(name, x, y, team=1, conf=0.9, card_id=None, badge=None):
    """One detector output, shaped like live/adapter.py's UnitObservation."""
    return UnitObservation(
        card_sim_id=card_id if card_id is not None else UNKNOWN_CARD_SIM_ID,
        unit_name=name,
        team=team,
        tile_x=int(x),
        tile_y=int(y),
        hp_fraction=1.0,
        hp_measured=False,
        confidence=conf,
        team_from_badge=badge,
    )


def feed(tracker, frames, start_tick=0, step=2):
    """Run `frames` through a tracker; return all new tracks.

    A priming empty board is fed first: the tracker's first board is a baseline
    (anything already visible was not observed appearing), so without it every
    test would be asking about a body of unknown origin.
    """
    found = list(tracker.update([], tick=start_tick, frame_index=0).new_tracks)
    for i, units in enumerate(frames, start=1):
        update = tracker.update(units, tick=start_tick + i * step,
                                frame_index=i)
        found.extend(update.new_tracks)
    return found


# --- association ---


def test_a_new_enemy_body_becomes_one_deployment_after_two_frames():
    tracker = UnitTracker()
    found = feed(tracker, [[], [unit("hog_rider", 4, 20)],
                           [unit("hog_rider", 4, 21)]])

    assert len(found) == 1
    # Two frames: the confirmation threshold. A troop really is still in its
    # spawn animation on the first and stationary on the second.
    assert found[0].hits == 2
    assert found[0].spawn_y == 20


def test_one_frame_phantom_never_confirms():
    """A UI overlay or spell flash that reads as a body for one frame is not a
    deployment. board_filter.py's avatar Knights are the concrete case."""
    tracker = UnitTracker()
    found = feed(tracker, [[], [unit("knight", 19, 5)], []])

    assert found == []
    assert tracker.visible() == []


def test_a_moving_enemy_is_not_redeployed_every_frame():
    """The core failure a tile-only matcher has: a Hog covers ~0.3 tiles per
    observation, so every frame looks like a new body at a new tile."""
    tracker = UnitTracker()
    frames = [[unit("hog_rider", 4, 20 + 0.6 * i)] for i in range(10)]
    found = feed(tracker, frames)

    assert len(found) == 1
    assert tracker.visible(team=1)[0].hits == 10


def test_a_one_frame_gap_does_not_redeploy():
    tracker = UnitTracker()
    found = feed(tracker, [
        [unit("musketeer", 5, 18)],
        [unit("musketeer", 5, 18)],
        [],                                   # occluded for one frame
        [unit("musketeer", 5, 18)],
    ])

    assert len(found) == 1
    assert found[0].missed_at_spawn is False


def test_a_long_absence_retires_the_track_and_a_return_is_a_new_body():
    tracker = UnitTracker(max_misses=2)
    found = feed(tracker, [
        [unit("knight", 3, 17)],
        [unit("knight", 3, 17)],
        [], [], [], [],                       # gone long enough to retire
        [unit("knight", 3, 17)],
        [unit("knight", 3, 17)],
    ])

    # Two tracks: the body that died and a genuinely new one. The tracker
    # cannot tell a respawn from a return, so it reports what it saw.
    assert len(found) == 2
    assert found[1].track_id != found[0].track_id


def test_a_class_flip_on_a_tracked_body_is_not_a_second_deployment():
    """The detector misnames ~15% of the units it finds. A wrong label must not
    be charged as another card."""
    tracker = UnitTracker()
    found = feed(tracker, [
        [unit("hog_rider", 4, 20)],
        [unit("hog_rider", 4, 20)],
        [unit("knight", 4, 20)],            # misclassified for one frame
        [unit("hog_rider", 4, 20)],
    ])

    assert len(found) == 1
    assert found[0].unit_name == "hog_rider"


def test_deployment_tick_and_timestamp_both_reference_first_sighting():
    detector = OpponentPlacementDetector()
    detector.step([], tick=0, frame_index=0, wall_time_ms=120)
    body = [unit("hog_rider", 4, 20, card_id=15)]
    assert not detector.step(body, tick=5, frame_index=1, wall_time_ms=620)
    event, = detector.step(body, tick=10, frame_index=2, wall_time_ms=1120)
    assert (event.tick, event.wall_time_ms) == (5, 620)


# --- multi-body cards ---


def test_three_bodies_of_one_card_are_one_deployment():
    tracker = UnitTracker()
    tracker.update([], tick=0, frame_index=0)          # baseline board
    skeletons = [unit("skeletons", 4, 20), unit("skeletons", 5, 20),
                 unit("skeletons", 4, 21)]
    update = tracker.update(skeletons, tick=10, frame_index=1)
    update = tracker.update(skeletons, tick=12, frame_index=1)
    groups = group_deployments(update.new_tracks, tick=12)

    assert len(groups) == 1
    assert groups[0].bodies == 3
    assert groups[0].tile_x in (4, 5)


def test_two_separate_plays_of_one_card_stay_separate():
    tracker = UnitTracker()
    tracker.update([], tick=0, frame_index=0)          # baseline board
    update = tracker.update([unit("knight", 2, 20)], tick=2, frame_index=1)
    update = tracker.update([unit("knight", 2, 20)], tick=4, frame_index=2)
    groups = group_deployments(update.new_tracks, tick=4)
    assert len(groups) == 1

    # A second Knight, a lane away, much later.
    update = tracker.update(
        [unit("knight", 2, 20), unit("knight", 15, 20)],
        tick=100, frame_index=2)
    late = group_deployments(update.new_tracks, tick=100)
    assert len(late) == 0  # only one frame so far, so not confirmed yet

    update = tracker.update(
        [unit("knight", 2, 20), unit("knight", 15, 20)],
        tick=102, frame_index=3)
    late = group_deployments(update.new_tracks, tick=102)
    assert len(late) == 1
    assert late[0].tile_x == 15


# --- team ownership ---


def test_our_troop_mislabelled_as_enemy_is_rejected_by_the_badge():
    """A troop can cross the bridge, so 'top half = enemy' is wrong. The level
    badge is the independent read; when it says ally, no opponent deployment is
    reported even though the detector's side model said enemy."""
    tracker = UnitTracker()
    frames = [
        [unit("hog_rider", 8, 22, team=1, badge=0)],
        [unit("hog_rider", 8, 23, team=1, badge=0)],
    ]
    found = feed(tracker, frames)
    groups = group_deployments(found, tick=4)

    assert found, "the body was tracked"
    assert groups == [], "but it is not reported as an opponent play"


def test_a_missing_badge_is_not_a_disagreement():
    tracker = UnitTracker()
    found = feed(tracker, [[unit("knight", 4, 20)], [unit("knight", 4, 20)]])
    groups = group_deployments(found, tick=2)
    assert len(groups) == 1


def test_badge_agreement_keeps_the_deployment():
    tracker = UnitTracker()
    found = feed(tracker, [
        [unit("knight", 4, 20, team=1, badge=1)],
        [unit("knight", 4, 20, team=1, badge=1)],
    ])
    assert len(group_deployments(found, tick=2)) == 1


# --- confidence ---


def test_a_low_confidence_body_is_not_reported_as_a_deployment():
    tracker = UnitTracker()
    found = feed(tracker, [[unit("knight", 4, 20, conf=0.1)],
                           [unit("knight", 4, 20, conf=0.1)]])
    assert len(found) == 1          # tracked ...
    assert group_deployments(found, tick=2) == []   # ... but not claimed


# --- detector / contract ---


def test_detector_emits_events_mirrored_for_team_one():
    detector = OpponentPlacementDetector()
    units = [unit("hog_rider", 4, 20, card_id=15)]
    detector.detect([], tick=0, frame_index=0)          # baseline board
    first = detector.detect(units, tick=10, frame_index=1)
    second = detector.detect(units, tick=12, frame_index=2)

    # detect() returns detections (pre-map, pre-mirror); step() composes it
    # with to_events() and is what a caller uses.
    assert first == []
    assert len(second) == 1 and second[0].card_real_name == "hog_rider"
    detector2 = OpponentPlacementDetector()
    detector2.detect([], tick=0, frame_index=0)
    detector2.detect(units, tick=10, frame_index=1)
    out = detector2.step(units, tick=12, frame_index=2)

    assert len(out) == 1
    event: PlacementEvent = out[0]
    assert event.team == 1
    assert event.card_sim_id == 15
    assert event.card_real_name == "Hog Rider"
    assert event.tile_x == 4
    # Engine board height 34, mirrored once, at the boundary: 33 - 20.
    assert event.tile_y == 13


def test_detector_ignores_our_own_units():
    detector = OpponentPlacementDetector()
    detector.detect([], tick=0)                        # baseline board
    detector.detect([unit("knight", 4, 8, team=0, card_id=0)], tick=1)
    out = detector.step([unit("knight", 4, 8, team=0, card_id=0)], tick=2)
    assert out == []
    assert detector.deployments == []


def test_a_repeat_within_the_suppression_window_is_dropped_twice_over():
    """Two independent gates: the tracker keeps the body in one track, and the
    suppressor catches two groups of the same card a hair apart in time."""
    suppressor = PlacementSuppressor()
    a = Detection(tick=10, wall_time_ms=0.0, card_real_name="knight",
                  tile_x=4, tile_y=20, confidence=0.9)
    b = Detection(tick=12, wall_time_ms=0.0, card_real_name="knight",
                  tile_x=5, tile_y=21, confidence=0.9)
    assert suppressor.accept(a) is True
    assert suppressor.accept(b) is False


# --- opponent state ---


def _hog_estimator():
    return OpponentStateEstimator(cost_lookup=lambda _cid: 4.0)


def test_opponent_elixir_debits_the_played_card():
    estimator = _hog_estimator()
    estimator.update([], tick=0)
    estimator.update([unit("hog_rider", 4, 20, card_id=15)], tick=2, frame_index=1)
    estimate = estimator.update([unit("hog_rider", 4, 20, card_id=15)],
                                tick=4, frame_index=2)

    assert len(estimate.new_deployments) == 1
    # 5.0 start - 4.0 cost, plus the ~0.014 regenerated over 0.4 s.
    assert estimate.elixir == pytest.approx(1.0 + 0.4 / 2.8, abs=0.02)
    assert estimate.elixir_spent == pytest.approx(4.0)


def test_opponent_elixir_estimate_is_labelled_estimated():
    estimator = _hog_estimator()
    estimate = estimator.update([], tick=0)
    assert estimate.elixir_confidence == 1.0
    assert estimate.is_measurable is False
    assert "no deployment evidence" in OpponentStateEstimator.summary(estimate)


def test_repeat_deployments_advance_the_deck_and_the_cycle():
    estimator = _hog_estimator()
    estimator.update([], tick=0)                       # baseline board
    cards = [15, 6, 25, 40, 24, 72, 33, 7]
    for i, card_id in enumerate(cards):
        name = {15: "hog_rider", 6: "musketeer", 25: "cannon",
                40: "ice_golem", 24: "skeletons", 72: "ice_spirit",
                33: "the_log", 7: "fireball"}[card_id]
        # Each card is followed by enough empty frames that its track retires,
        # so the next card cannot be associated with it. This test is about
        # deck bookkeeping, not association.
        tick = 20 * i + 2
        estimator.update([unit(name, 8, 24, card_id=card_id)],
                         tick=tick, frame_index=7 * i + 1)
        estimate = estimator.update([unit(name, 8, 24, card_id=card_id)],
                                    tick=tick + 2, frame_index=7 * i + 2)
        for k in range(8):
            estimator.update([], tick=tick + 4 + k,
                             frame_index=7 * i + 2 + k)

    assert estimate.deck_known == 8
    assert estimate.deck_confidence == 1.0
    # The queue is the last four plays (24, 72, 33, 7) and the front refills a
    # played slot, so the next card is the fourth-most-recent play.
    assert estimate.cycle_next == 24


def test_spending_more_than_regenerated_fires_the_missed_placement_alarm():
    estimator = _hog_estimator()
    for i in range(5):
        estimator.update([], tick=i)
    # Two 4-cost plays at the same tick on a 5-elixir budget.
    estimator.update([unit("hog_rider", 4, 20, card_id=15),
                      unit("musketeer", 5, 20, card_id=6)], tick=8, frame_index=1)
    estimate = estimator.update([unit("hog_rider", 4, 20, card_id=15),
                                 unit("musketeer", 5, 20, card_id=6)],
                                tick=10, frame_index=2)

    assert "opp_elixir_negative" in estimate.flags
    assert estimate.elixir_confidence < 1.0
    assert estimate.elixir == 0.0


def test_reset_clears_the_match_history():
    estimator = _hog_estimator()
    estimator.update([], tick=0)                       # baseline board
    estimator.update([unit("knight", 4, 20, card_id=0)], tick=2, frame_index=1)
    estimator.update([unit("knight", 4, 20, card_id=0)], tick=4, frame_index=2)
    assert estimator.detector.deployments

    estimator.reset()
    estimate = estimator.update([], tick=0)
    assert estimate.deployments == ()
    assert estimate.deck == ()
    assert estimate.elixir == pytest.approx(5.0)


def test_the_estimator_refuses_a_backwards_clock():
    estimator = _hog_estimator()
    estimator.update([], tick=100)
    with pytest.raises(ValueError, match="backwards"):
        estimator.update([], tick=90)


def test_phase_multiplier_reaches_the_elixir_model():
    single = _hog_estimator()
    single.update([], tick=0, phase=Phase.SINGLE)
    a = single.update([], tick=140, phase=Phase.SINGLE)

    double = _hog_estimator()
    double.update([], tick=0, phase=Phase.DOUBLE)
    b = double.update([], tick=140, phase=Phase.DOUBLE)

    # 14 s at 1x leaves 5 + 5 = 10 (capped); at 2x the same 14 s overflows the
    # cap. Use a shorter window so both stay below the cap.
    short_single = _hog_estimator()
    short_single.update([], tick=0, phase=Phase.SINGLE)
    c = short_single.update([], tick=14, phase=Phase.SINGLE)
    short_double = _hog_estimator()
    short_double.update([], tick=0, phase=Phase.DOUBLE)
    d = short_double.update([], tick=14, phase=Phase.DOUBLE)
    assert d.elixir > c.elixir

    # Both cap at 10 over the long window, so those two agree.
    assert a.elixir == b.elixir == pytest.approx(10.0)
