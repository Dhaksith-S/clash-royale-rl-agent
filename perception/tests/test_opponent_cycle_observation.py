"""Confirmed opponent deployments -> the observation's card-cycle block.

`note_played_card(1, id)` is the engine's recorder of what the opponent has
shown; the live loop observes through
`python_ai.models.perception_encoder.encode(GameState)`, not through a
simulator, so this pins the bridge (`live/opponent_cycle.py`) and the encoder
fill against the engine's own encoding: same seen flags, same recency ages.
"""

from __future__ import annotations

import numpy as np
import pytest

from contracts import (
    UNKNOWN_CARD_SIM_ID,
    GameState,
    Phase,
    PlacementEvent,
    TowerObservation,
)
from live.opponent_cycle import OpponentCycle

DECK = [10, 1, 41, 25, 7, 2, 6, 5]
GIANT = 2
KNIGHT = 6
FULL = TowerObservation(hp_fraction=1.0, hp_measured=True)

#: 30 s at the engine's 10 ticks per second, the board every test encodes.
NOW_S = 30.0
NOW_TICK = int(round(NOW_S * 10.0))


def board(seconds=NOW_S) -> GameState:
    return GameState(
        units=(), my_elixir=5.0, my_hand=(10, 1, 41, 25),
        seconds_elapsed=seconds, phase=Phase.SINGLE,
        own_king=FULL, own_princess_left=FULL, own_princess_right=FULL,
        opp_king=FULL, opp_princess_left=FULL, opp_princess_right=FULL)


def play(card_id, tick, tile=(9, 8), team=1) -> PlacementEvent:
    return PlacementEvent(
        tick=tick, wall_time_ms=float(tick * 100.0), card_sim_id=card_id,
        card_real_name="Giant", team=team, tile_x=tile[0], tile_y=tile[1],
        confidence=0.9)


@pytest.fixture(scope="module")
def encoder():
    from python_ai.models import perception_encoder
    return perception_encoder


def cycle_of(enc, obs):
    from python_ai import engine_constants as EC
    return obs[EC.CYCLE_START:EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE]


# --- the fill itself ---

def test_confirmed_deployment_changes_the_cycle_features(encoder):
    from python_ai import engine_constants as EC

    baseline = encoder.encode(board())
    cycle = OpponentCycle()
    assert cycle.record_new([play(GIANT, NOW_TICK - 10)])

    obs = encoder.encode(board(), opponent_plays=cycle.plays)
    assert obs.shape == baseline.shape
    seen = EC.CYCLE_START + GIANT
    recency = seen + EC.CYCLE_BLOCK_SIZE // 2
    assert baseline[seen] == 0.0 and baseline[recency] == 0.0
    assert obs[seen] == 1.0
    assert obs[recency] == pytest.approx(np.exp(-10 / 200.0), abs=1e-5)
    # Nothing else moved: the layout is the trained one, filled only in the
    # opponent's two blocks.
    assert np.allclose(np.delete(obs, [seen, recency]),
                       np.delete(baseline, [seen, recency]))
    assert len(obs) == 13977


def test_the_encoder_matches_the_engine(encoder, engine):
    """The live fill and `note_played_card` must agree feature for feature."""
    from python_ai import engine_constants as EC

    plays = [play(GIANT, 250), play(KNIGHT, 285)]
    cycle = OpponentCycle()
    cycle.record_new([plays[0], plays[1]])

    env = engine.ClashRoyaleEnv(DECK, DECK, 3600)
    env.reset()
    cycle.apply_to_env(env)
    env.set_current_tick(NOW_TICK)
    engine_obs = np.asarray(env.get_observation_for_team(0), np.float32)

    ours = encoder.encode(board(), opponent_plays=cycle.plays)
    assert np.allclose(cycle_of(encoder, ours),
                       cycle_of(encoder, engine_obs), atol=1e-6)
    assert ours[EC.CYCLE_START + GIANT] == 1.0
    assert ours[EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE // 2 + GIANT] == \
        pytest.approx(np.exp(-50 / 200.0), abs=1e-6)


# --- exactly once, chronological, conservative ---

def test_the_same_event_recorded_twice_is_one_play(encoder):
    cycle = OpponentCycle()
    event = play(GIANT, NOW_TICK - 10)
    assert cycle.record(event) is True
    assert cycle.record(event) is False
    assert cycle.plays == ((NOW_TICK - 10, GIANT),)

    once = encoder.encode(board(), opponent_plays=cycle.plays)
    twice = encoder.encode(board(), opponent_plays=cycle.plays + cycle.plays)
    assert np.array_equal(once, twice)


def test_a_republished_history_records_nothing_new():
    """The estimator republishes all match history every board."""
    cycle = OpponentCycle()
    history = [play(GIANT, 100), play(KNIGHT, 200)]
    assert cycle.record_new(history) == 2
    assert cycle.record_new(history) == 0
    assert len(cycle.plays) == 2


def test_friendly_and_unknown_events_never_enter_opponent_history():
    cycle = OpponentCycle()
    assert cycle.record(play(GIANT, 100, team=0)) is False
    assert cycle.record(play(UNKNOWN_CARD_SIM_ID, 100)) is False
    # An id outside the registry is not mapped onto a neighbour.
    assert cycle.record(play(10_000, 100)) is False
    assert cycle.plays == ()
    assert cycle.ignored == 2


def test_out_of_order_plays_are_kept_chronological(encoder):
    from python_ai import engine_constants as EC

    cycle = OpponentCycle()
    cycle.record_new([play(GIANT, 220), play(KNIGHT, 180)])
    assert [tick for tick, _ in cycle.plays] == [180, 220]

    # The last play of one card wins the recency; the engine stores one tick.
    cycle.record_new([play(GIANT, 260)])
    obs = encoder.encode(board(), opponent_plays=cycle.plays)
    assert obs[EC.CYCLE_START + GIANT] == 1.0
    recency = EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE // 2 + GIANT
    assert obs[recency] == pytest.approx(np.exp(-40 / 200.0), abs=1e-6)


def test_a_future_tick_ages_to_zero_not_above_one(encoder):
    from python_ai import engine_constants as EC

    obs = encoder.encode(board(), opponent_plays=[(NOW_TICK + 50, GIANT)])
    recency = EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE // 2 + GIANT
    assert obs[recency] == 1.0


def test_every_value_stays_in_the_unit_interval(encoder):
    from python_ai import engine_constants as EC

    cycle = OpponentCycle()
    for i, card in enumerate(DECK):
        cycle.record(play(card, 10 * i))
    obs = encoder.encode(board(), opponent_plays=cycle.plays)
    block = obs[EC.CYCLE_START:EC.CYCLE_START + EC.CYCLE_BLOCK_SIZE]
    assert np.all(np.isfinite(block))
    assert block.min() >= 0.0 and block.max() <= 1.0
