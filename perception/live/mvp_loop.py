"""Minimal end-to-end loop: screen -> GameState -> decision -> tap.

`--policy checkpoint --ckpt PATH` runs the trained network:
`perception_encoder` turns a GameState into the observation and `NeuralPolicy`
steps the net. `--policy neural` also supports legacy checkpoints and tactics.
`--policy teacher` rebuilds the engine from each frame (live/mirror.py) and lets
the UtilityTeacher rank candidates by rolling them forward
(live/teacher_policy.py).
`--policy scripted` (the default) is a hand-written rule that isolates the
integration from the policy: capture, detector, adapter, tile->screen
conversion and tap are real in both modes, so a fault that reproduces under
`scripted` is in the pipeline, not the network.

The loop exists to surface integration faults invisible inside any one
component: a tap on the wrong tile yields a valid GameState showing a unit
nobody intended; the detector competes with capture for CPU; the whole chain
must fit the policy's 1 Hz.

Dry run is the default. Acting on a real match needs `--act`.
"""
from __future__ import annotations

import argparse
import functools
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The engine binding lives in python_ai/ and is not importable by default;
# live/unit_to_card.py needs it for the card registry.
_ENGINE = _ROOT.parent / "python_ai"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))
# ...and the repo root, so `python_ai.*` resolves. The python_ai/ entry stays:
# clash_royale_env is an unpackaged .pyd inside it.
if str(_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT.parent))

from capture.window import WindowSource  # noqa: E402
from clashroyalebuildabot.constants import (  # noqa: E402
    SCREENSHOT_HEIGHT,
    SCREENSHOT_WIDTH,
)
from clashroyalebuildabot.detectors.detector import Detector  # noqa: E402
from clashroyalebuildabot.namespaces.cards import Cards  # noqa: E402
from live.action_gate import MAX_STALENESS_MS, ActionGate  # noqa: E402
from live.actuator import AdbActuator  # noqa: E402
from live.adapter import build_game_state  # noqa: E402
from live.decision import DEFAULT_TILE, Decision  # noqa: E402
from live.elixir_ledger import ElixirLedger  # noqa: E402
from live.hand_tracker import HandTracker  # noqa: E402
from live.match_state import CONTINUITY_GAP_MS, MatchState  # noqa: E402
from live.opponent_cycle import OpponentCycle  # noqa: E402
from live.opponent_state import OpponentStateEstimator  # noqa: E402
from live.pipeline import PerceptionWorker, Stages  # noqa: E402
from live.placement_confirm import PlacementConfirmer  # noqa: E402
from contracts import Phase  # noqa: E402
from timebase import TICKS_PER_SECOND  # noqa: E402

def _training_deck_ids() -> list[int]:
    """The trainee deck, `python_ai.deck.DEFAULT_DECK` (CLASH_DECK when set).

    `python_ai/deck.py` is a leaf that imports only the engine, so this needs
    neither gymnasium nor torch. It used to be parsed out of
    `envs/gym_wrapper.py`'s source as a list literal; the 2026-09-15 audit moved
    the deck to `deck.py` and left a re-export there, so the parse found no
    assignment and this module raised at import -- every `--policy` mode was
    dead. Strict: a guessed deck means playing cards the policy never saw.
    """
    from python_ai.deck import DEFAULT_DECK  # noqa: PLC0415

    deck = [int(c) for c in DEFAULT_DECK]
    if not deck:
        raise RuntimeError("python_ai.deck.DEFAULT_DECK is empty")
    return deck


def _deck_from_training() -> list:
    """The live deck, derived from the deck the policy was trained on.

    The loop is internally consistent whatever deck it holds, so a mismatch is
    invisible at runtime: the affordability mask, hand one-hots and
    card-conditioned placement would all be computed for the wrong cards.
    Raises on an unmappable card rather than returning a short deck, which
    would leave a slot the agent believes it holds permanently unplayable.
    """
    from live.unit_to_card import hand_card_id_for  # noqa: PLC0415

    DEFAULT_DECK = _training_deck_ids()

    by_sim_id = {}
    for card in vars(Cards).values():
        name = getattr(card, "name", None)
        if not name or name == "blank":
            continue
        sim_id = hand_card_id_for(name)
        # First writer wins: Evolutions reuse their base card's name, and the
        # base entry is the one the registry hands back.
        by_sim_id.setdefault(sim_id, card)

    deck, missing = [], []
    for sim_id in DEFAULT_DECK:
        card = by_sim_id.get(sim_id)
        if card is None:
            missing.append(sim_id)
        else:
            deck.append(card)
    if missing:
        raise RuntimeError(
            f"no CRBAB card image for simulator id(s) {missing} in "
            f"DEFAULT_DECK. The live loop cannot read a hand it has no "
            f"template for -- add the icon under "
            f"clashroyalebuildabot/images/cards/ and a Cards entry for it.")
    return deck


DECK = _deck_from_training()

# DEFAULT_TILE (a fixed defensive tile in our own half, engine coordinates)
# and Decision live in live/decision.py, so a policy can import them without
# the capture stack; imported above.

# Below this the loop is acting on a board that has already changed.
DECISION_HZ = 1.0

# Imported from action_gate so the threshold that reports staleness and the one
# that refuses to act on it cannot drift apart.


# The longest the loop will hold a decision for a fresher board: 150 ms on a
# 1000 ms tick, and only while the phase lock converges.
FRESHNESS_WAIT_CAP_S = 0.15

# Slack on the predicted arrival, so a board landing slightly late is still
# caught.
FRESHNESS_WAIT_SLACK_S = 0.03

# Standard ladder phase boundaries, in seconds from match start. An ASSUMPTION,
# not a reading: the real boundaries move with balance updates, and the screen's
# clock reader does not transfer to the 549x976 crop (perception/README.md).
# Used only for the opponent-elixir regeneration rate, where being early or late
# shifts the estimate by <1 elixir; it never reaches the engine, which carries
# its own schedule.
DOUBLE_ELIXIR_AT_S = 120.0
OVERTIME_AT_S = 180.0


def phase_for_elapsed(elapsed_s: float) -> Phase:
    """Ladder phase for a free-running match clock. See above."""
    if elapsed_s >= OVERTIME_AT_S:
        return Phase.OVERTIME
    if elapsed_s >= DOUBLE_ELIXIR_AT_S:
        return Phase.DOUBLE
    return Phase.SINGLE


def wait_for_fresher(worker, snap):
    """Hold the decision briefly if a newer board is about to land.

    The producer publishes at its own rate and the loop samples at 1 Hz on an
    unrelated phase, so the board in hand has usually sat finished for part of
    a producer period, ageing the world model for nothing. Waiting for the next
    board shrinks the gap between capture and the card landing, which decides
    whether a counter meets a push or arrives behind it.

    Waiting delays the action, so it is only worth it when the board in hand is
    stale and the next is imminent: within FRESHNESS_WAIT_CAP_S.

    Returns (snapshot, waited_ms).
    """
    period = worker.period
    if period is None:
        # Not enough history to predict an arrival; act now.
        return snap, 0.0

    started = time.perf_counter()
    eta = period - snap.sat_ms(started) / 1000.0
    if not 0.0 < eta <= FRESHNESS_WAIT_CAP_S:
        return snap, 0.0

    deadline = started + min(eta + FRESHNESS_WAIT_SLACK_S, FRESHNESS_WAIT_CAP_S)
    while time.perf_counter() < deadline:
        newer = worker.latest()
        if newer is not None and newer.index != snap.index:
            return newer, (time.perf_counter() - started) * 1000.0
        time.sleep(0.004)
    return snap, (time.perf_counter() - started) * 1000.0


def deck_costs(deck) -> tuple[tuple[float, ...], list[str]]:
    """The distinct elixir costs in `deck`, and any warnings.

    The ledger explains an elixir drop by decomposing it into card costs, so
    its cost table must be the deck's: a cost missing from it makes drops that
    match no combination, and those placements vanish from the ledger silently.

    Costs come from the engine registry, which fills the observation's cost
    scalars and so is what `affordability_mask` gates on. CRBAB's own per-card
    cost is cross-checked and a disagreement reported.
    """
    import clash_royale_env as engine  # noqa: PLC0415

    from live.unit_to_card import (  # noqa: PLC0415
        UNKNOWN_CARD_SIM_ID,
        hand_card_id_for,
    )

    costs: set[float] = set()
    warnings: list[str] = []
    for card in deck:
        crbab = float(card.cost)
        sim_id = hand_card_id_for(card.name)
        engine_cost = None
        if sim_id != UNKNOWN_CARD_SIM_ID:
            try:
                engine_cost = float(engine.get_card_info(sim_id)["cost"])
            except Exception:                               # noqa: BLE001
                engine_cost = None
        if engine_cost is None:
            # Fall back rather than drop it: a missing cost removes a whole
            # card's worth of explanations from the table.
            costs.add(crbab)
            warnings.append(f"{card.name}: not in the engine registry, "
                            f"using CRBAB's cost {crbab:.0f}")
        else:
            costs.add(engine_cost)
            if engine_cost != crbab:
                warnings.append(f"{card.name}: engine says {engine_cost:.0f}, "
                                f"CRBAB says {crbab:.0f}")
    return tuple(sorted(costs)), warnings


def deck_cost_by_sim_id(deck) -> dict[int, float]:
    """simulator card id -> elixir cost, for HandTracker.

    The ledger decomposes a drop and needs the distinct costs; the tracker
    answers "which card in hand cost 4?" and needs them per card. Both read the
    engine registry, so they cannot disagree.
    """
    import clash_royale_env as engine  # noqa: PLC0415

    from live.unit_to_card import (  # noqa: PLC0415
        UNKNOWN_CARD_SIM_ID,
        hand_card_id_for,
    )

    out: dict[int, float] = {}
    for card in deck:
        sim_id = hand_card_id_for(card.name)
        if sim_id == UNKNOWN_CARD_SIM_ID:
            continue
        try:
            out[sim_id] = float(engine.get_card_info(sim_id)["cost"])
        except Exception:                                   # noqa: BLE001
            out[sim_id] = float(card.cost)
    return out


def hand_cost(gs, slot: int) -> float | None:
    """What the card in `slot` costs, from the engine registry. None for an
    unreadable slot, so an unknown card cannot debit the wrong amount.
    """
    try:
        import clash_royale_env as engine  # noqa: PLC0415

        card_id = gs.my_hand[slot]
        if card_id is None or card_id < 0:
            return None
        return float(engine.get_card_info(card_id)["cost"])
    except Exception:                                   # noqa: BLE001
        return None


class ScriptedPolicy:
    """Play the cheapest ready card, on a cooldown. A placeholder with a
    deliberately obvious name.
    """

    def __init__(self, cooldown_s: float = 3.0, tile=DEFAULT_TILE):
        self.cooldown_s = cooldown_s
        self.tile = tile
        self._last_play = -1e9

    def decide(self, gs, ready, now: float) -> Decision:
        if now - self._last_play < self.cooldown_s:
            return Decision(None, self.tile, "cooldown")
        if not ready:
            return Decision(None, self.tile, "nothing ready")
        slot = int(min(ready))
        self._last_play = now
        return Decision(slot, self.tile, f"cheapest ready slot {slot}")


class NeuralPolicy:
    """The trained agent, reading a real screen.

    `perception_encoder` builds the observation it was trained on, and the
    masks are the net's own methods reading that vector, so affordability and
    placement legality are computed exactly as in training.

    The LSTM carries the match's history: it must persist across frames and
    reset only when a new match begins. Resetting every frame would silently
    reduce the policy to a reflex one.
    """

    def __init__(self, checkpoint: Path, deck_ability_slots: int = 0,
                 tactical: bool = True, reserve: float = 4.0,
                 checkpoint_mode: bool = False):
        import torch  # noqa: PLC0415

        from python_ai.models import perception_encoder  # noqa: PLC0415
        from python_ai.models.net import MicroRoyaleNet  # noqa: PLC0415

        self.torch = torch
        self.encoder = perception_encoder
        self.checkpoint_mode = checkpoint_mode
        # Confirmed opponent plays (live/opponent_cycle.py). Set by the loop
        # once the match's estimator exists; None on a caller that has none,
        # which leaves the cycle block zero exactly as before.
        self.opponent_cycle = None
        #: Last observation handed to the checkpoint, for the debug writer.
        self.last_observation = None
        if checkpoint_mode:
            # Leave CPU cores available for ONNX and the capture worker.
            torch.set_num_threads(min(2, torch.get_num_threads()))
        self.net = MicroRoyaleNet(num_ability_slots=deck_ability_slots)
        blob = torch.load(checkpoint, map_location="cpu", weights_only=checkpoint_mode)
        state = blob["model"] if "model" in blob else blob
        # Not strict: a checkpoint predating the high-resolution placement
        # branch (`place_hires`/`place_ctx_hi`) lacks those tensors, and their
        # final conv is zero-initialised, so the net computes exactly the
        # pre-branch function. strict=False alone would also swallow tensors
        # this net has no home for, so missing keys are checked against the one
        # allowed prefix and anything unexpected is fatal.
        if checkpoint_mode:
            expected_deck = blob.get("deck")
            if expected_deck is not None and list(expected_deck) != _training_deck_ids():
                raise ValueError("checkpoint deck must match the live CLASH_DECK")
            if blob.get("obs_size", 13977) != 13977:
                raise ValueError("checkpoint must accept a 13977-float observation")
        missing, unexpected = self.net.load_state_dict(state, strict=checkpoint_mode)
        allowed = tuple(k for k in missing
                        if k.startswith(("place_hires", "place_ctx_hi")))
        if unexpected or set(missing) - set(allowed):
            raise RuntimeError(
                f"checkpoint does not match this network -- unexpected "
                f"{list(unexpected)}, missing {sorted(set(missing) - set(allowed))}")
        if missing:
            print(f"checkpoint predates the hi-res placement branch; "
                  f"{len(missing)} tensor(s) left at their zero init "
                  f"(exactly the pre-branch behaviour)")
        self.net.eval()
        self.episodes = int(blob.get("episodes_completed", -1))
        self._hx = None
        self._cx = None
        self._was_in_game = False
        # Which placement cells the actuator can reach (see
        # actuator.engine_row_is_tappable). A constant of the screen mapping,
        # asserted non-empty so a geometry change masking every cell fails
        # loudly instead of making the agent a permanent no-op.
        from live.actuator import engine_row_is_tappable  # noqa: PLC0415
        cells = self.net.placement_cells
        width = self.net.board_width
        self._tappable_cells = torch.tensor(
            [engine_row_is_tappable(c // width) for c in range(cells)],
            dtype=torch.bool).unsqueeze(0)
        n_ok = int(self._tappable_cells.sum())
        if n_ok == 0:
            raise RuntimeError(
                "no placement cell is tappable -- the tile geometry and the "
                "engine frame disagree completely; check TILE_Y_OFFSET.")
        print(f"placement: {n_ok}/{cells} cells reachable by the actuator "
              f"({cells - n_ok} engine rows have no detector row)")

        # Per-card legality from the engine's own predicate. The net's
        # placement_mask grants a troop every own-half cell; the engine also
        # rejects the back-row dead zone and tower footprints, and those are
        # placements the real game refuses. The predicate is independent of
        # board state, so this is a constant table per card.
        #
        # DECK holds CRBAB card objects, not simulator ids; hand_card_id_for
        # bridges the two (mapping/card_map.json).
        import clash_royale_env  # noqa: PLC0415
        from live.unit_to_card import (  # noqa: PLC0415
            UNKNOWN_CARD_SIM_ID,
            hand_card_id_for,
        )
        sim_ids = [hand_card_id_for(c.name) for c in DECK]
        sim_ids = [i for i in sim_ids if i != UNKNOWN_CARD_SIM_ID]
        oracle = clash_royale_env.ClashRoyaleEnv(sim_ids, sim_ids, 100)
        oracle.reset()
        width = self.net.board_width
        self._legal_by_card = {}
        for card_id in set(sim_ids):
            self._legal_by_card[card_id] = torch.tensor(
                [oracle.is_valid_placement(card_id, float(c % width), float(c // width), 0)
                 for c in range(cells)], dtype=torch.bool).unsqueeze(0)
        counts = sorted(int(m.sum()) for m in self._legal_by_card.values())
        print(f"placement: engine-legal cells per card {counts} "
              f"(of {cells}; unmasked would be {cells})")

        # --- tactical officer ---
        # For Cannon, Fireball and Giant the learned placement is worse than a
        # random cell, so tactics.py, scored against the engine's own
        # accounting, chooses the cell.
        #
        # The advisor gets the same masks the sampled path uses, intersected:
        # engine legality and actuator reachability. The engine mask alone
        # would let it propose engine row 0, whose tap lands below the arena
        # and is dropped.
        self._tactical = tactical
        self._advisor_legal = {
            cid: (m & self._tappable_cells)[0].numpy().astype(bool)
            for cid, m in self._legal_by_card.items()
        }
        if tactical:
            from python_ai.advisors import tactics  # noqa: PLC0415
            self._tactics = tactics
            self._gate = tactics.SolvencyGate(reserve=reserve)
            self._override_ids = {tactics.CANNON_ID, tactics.FIREBALL_ID,
                                  tactics.GIANT_ID}
            have = sorted(self._override_ids & set(self._advisor_legal))
            print(f"tactical: advisor ON for card ids {have}, "
                  f"solvency gate reserve {reserve}")
        else:
            self._tactics = None
            self._gate = None
            self._override_ids = set()

    def reset_hidden(self) -> None:
        self._hx = self.torch.zeros(1, 256)
        self._cx = self.torch.zeros(1, 256)

    @staticmethod
    def _card_id_for_slot(gs, slot: int):
        """The simulator card id in this hand slot, or None.

        Read from the perceived hand, not DECK order: the hand cycles, and a
        blank or misread slot must be representable.
        """
        hand = getattr(gs, "my_hand", ()) or ()
        if 0 <= slot < len(hand):
            card_id = hand[slot]
            return int(card_id) if card_id is not None and card_id >= 0 else None
        return None

    def decide(self, gs, ready, now: float) -> Decision:
        torch = self.torch
        if self._hx is None:
            self.reset_hidden()

        # Opponent spend is whatever the caller measured; `None` when nothing
        # was measured, which the encoder writes as zero. The live loop leaves
        # it None by default and fills it from the vision estimate only under
        # --opp-elixir, because the estimate is a lower bound on their spend
        # (spells are invisible, overlays hide bodies).
        plays = (self.opponent_cycle.plays
                 if self.opponent_cycle is not None else None)
        if getattr(gs, "match_id", None) is not None:
            plays = gs.opponent_plays
        obs = torch.as_tensor(
            self.encoder.encode(gs, opponent_plays=plays)).unsqueeze(0)
        if self.checkpoint_mode and obs.shape != (1, 13977):
            raise ValueError(f"expected a 13977-float observation, got {tuple(obs.shape)}")
        self.last_observation = obs[0].numpy()
        with torch.no_grad():
            feats, embeds, smap, hires = self.net.extract_features_hires(obs)
            card_mask = self.net.affordability_mask(obs)
            if self._gate is not None:
                # Veto spends that would leave us unable to answer, but only
                # while nothing is attacking and only up to what the opponent
                # could punish with.
                from python_ai.advisors import tactics  # noqa: PLC0415
                o = obs[0].numpy()
                # From the net, not sliced here:
                # MicroRoyaleNet.hand_costs_from_obs.
                costs = self.net.hand_costs_from_obs(obs)[0].tolist()
                # Opponent elixir is reconstructed as the teacher does it:
                # start + regen*t - their observed spend. It assumes a flat
                # regen rate, so it under-reads after 2:00 in the phased match.
                # The gate is off by default (`USE_SOLVENCY_GATE` ships False).
                opp = float(tactics.opp_elixir_estimate(o))
                allow = torch.tensor([self._gate.mask(o, costs, opp)],
                                     dtype=torch.bool)
                card_mask = card_mask & allow
            logits, _a1, _a2, _v, (self._hx, self._cx) = self.net.step_lstm_and_card(
                feats, (self._hx, self._cx), card_mask)
            card = torch.distributions.Categorical(logits=logits).sample()
            slot = int(card.item())
            if slot >= self.net.hand_size:
                # The last column is the always-legal no-op; "hold elixir" is a
                # real decision.
                return Decision(None, DEFAULT_TILE, "no-op")
            # --- tactical override ---
            # The advisor already received the intersection of the masks below,
            # which exist to filter the network's distribution, so this returns
            # immediately.
            card_id = self._card_id_for_slot(gs, slot)
            if card_id in self._override_ids:
                legal = self._advisor_legal.get(card_id)
                if legal is not None and legal.any():
                    o = obs[0].numpy()
                    if card_id == self._tactics.FIREBALL_ID:
                        ax, ay, _ = self._tactics.best_spell_cell(o, legal=legal)
                    elif card_id == self._tactics.GIANT_ID:
                        ax, ay, _ = self._tactics.best_giant_cell(o, legal=legal)
                    else:
                        ax, ay, _ = self._tactics.best_building_cell(o, legal=legal)
                    return Decision(slot, (int(ax), int(ay)),
                                    f"advisor slot {slot} card {card_id} "
                                    f"-> ({int(ax)},{int(ay)})")

            placement = self.net.placement_given_card(
                self._hx, embeds, card, obs, smap, hires_map=hires)
            placement = placement.masked_fill(
                ~self.net.placement_mask(obs, card), float("-inf"))
            # Second mask, live-only: the net's placement_mask follows the
            # engine's bounds, which include rows this screen mapping cannot
            # reach (engine row 0 taps below the arena and the game drops it).
            # It belongs to the actuator, not the game; narrowing the training
            # action space would change what the policy learns.
            placement = placement.masked_fill(
                ~self._tappable_cells.to(placement.device), float("-inf"))
            # Third mask: the engine's isValidPlacement for this card, keyed on
            # card id because slot contents cycle. An unrecognised id falls
            # through unmasked: perception being unsure is no reason to refuse
            # a placement the game may accept.
            legal = self._legal_by_card.get(self._card_id_for_slot(gs, slot))
            if legal is not None:
                placement = placement.masked_fill(
                    ~legal.to(placement.device), float("-inf"))
            if not torch.isfinite(placement).any():
                # Every cell masked: wait. Sampling an all -inf row would
                # return cell 0 and tap somewhere arbitrary.
                return Decision(None, DEFAULT_TILE, "no-op (no legal cell)")
            cell = torch.distributions.Categorical(logits=placement).sample()
            x, y = self.net.cell_to_xy(cell)
        # cell_to_xy returns engine coordinates, which engine_tile_centre
        # expects.
        tile = (int(x.item()), int(y.item()))
        return Decision(slot, tile, f"net slot {slot} card {card_id} -> {tile}")

    def on_screen_change(self, in_game: bool) -> None:
        """Reset the recurrent state when a match starts, never mid-match."""
        if in_game and not self._was_in_game:
            self.reset_hidden()
        self._was_in_game = in_game



def _sim_id_to_detector_name(sim_id: int) -> str | None:
    """Simulator card id -> the detector's own class name, or None if unknown.

    Slugged from the ENGINE's card name rather than hand-typed, and every deck
    card is checked against CRBAB's `Cards` namespace at first use, so a deck
    change that breaks the mapping raises here instead of silently handing the
    confirmation oracle an empty expectation (which reads as "the placement
    never landed").
    """
    if sim_id is None or int(sim_id) < 0:
        return None
    import clash_royale_env as _E  # noqa: PLC0415

    try:
        engine_name = _E.get_card_info(int(sim_id))["name"]
    except Exception:
        return None
    slug = engine_name.lower().replace(" ", "_").replace(".", "").replace("-", "_")
    if slug not in _detector_card_names():
        raise RuntimeError(
            f"card {sim_id} ({engine_name!r}) slugs to {slug!r}, which the "
            f"detector does not know. The confirmation oracle would silently "
            f"expect no units for it.")
    return slug


@functools.lru_cache(maxsize=1)
def _detector_card_names() -> frozenset[str]:
    import dataclasses  # noqa: PLC0415

    from clashroyalebuildabot.namespaces.cards import Cards  # noqa: PLC0415

    return frozenset(getattr(Cards, f.name).name
                     for f in dataclasses.fields(Cards))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--act", action="store_true",
                    help="actually tap. Without it the loop only watches.")
    ap.add_argument("--actuator", choices=("bluestacks", "windows"), default="bluestacks",
                    help="input backend; Windows uses screen coordinates and Esc to stop")
    ap.add_argument("--calibration", type=Path,
                    help="Windows capture-crop profile; defaults to the transferred GPG profile")
    ap.add_argument("--battle-mode", choices=("training-camp", "friendly-battle"),
                    help="confirm the match type before enabling real input")
    ap.add_argument("--window", default="BlueStacks App Player")
    ap.add_argument("--serial", action="store_true",
                    help="run perception inline instead of on its own thread. "
                         "The original design, kept for comparison: it pins "
                         "the decision RATE to the detector's LATENCY, "
                         "measured at 0.48 Hz on a quiet machine.")
    ap.add_argument("--ignore-staleness", action="store_true",
                    help="act on a board older than the staleness budget. "
                         "Idempotency still holds -- this only relaxes the age "
                         "check, which is the one that stops the agent playing "
                         "into a board the match has already moved past.")
    ap.add_argument("--policy", choices=("scripted", "neural", "teacher", "checkpoint"),
                    default="scripted",
                    help="checkpoint runs a local training checkpoint; neural supports legacy models; "
                         "teacher searches the perceived board")
    ap.add_argument("--tower-bar-only", action="store_true",
                    help="read Princess Tower HP from CRBAB's bar alone, not "
                         "the printed numeral: the A/B control arm")
    ap.add_argument("--teacher-stage", type=int, default=None,
                    help="teacher rung (opponents/teacher.TEACHER_STAGES); "
                         "default the top rung")
    ap.add_argument("--checkpoint", type=Path,
                    default=Path(__file__).resolve().parents[2] / "python_ai"
                    / "model_weights_live.pth",
                    help="model_weights_selfplay.pth was deleted in the "
                         "2026-08-19 cleanup, so this default pointed at a "
                         "missing file and --policy neural raised "
                         "FileNotFoundError before a single frame was read")
    ap.add_argument("--ckpt", type=Path, help="local weights from train_hackathon.py")
    ap.add_argument("--policy-seed", type=int, help="reproduce the checkpoint's sampled decisions")
    ap.add_argument("--no-tactical", action="store_true",
                    help="disable the advisor override and solvency gate, so the "
                         "network alone decides where -- the A/B control arm")
    ap.add_argument("--reserve", type=float, default=4.0,
                    help="elixir the solvency gate keeps in hand while nothing "
                         "is attacking")
    ap.add_argument("--confirm-log", type=Path, default=None,
                    help="write one JSON line per issued placement, with both "
                         "oracles' verdicts and the pixel actually tapped")
    ap.add_argument("--ensure-match", action="store_true",
                    help="navigate into a Training Camp match before starting. "
                         "The run still ends on --seconds, NOT when the match "
                         "does, so size --seconds to cover the match (~200 s "
                         "plus loading) or the loop stops mid-game")
    ap.add_argument("--frames", type=Path, default=None,
                    help="replay a tools/record_match.py directory instead of "
                         "capturing live. The rest of the chain is identical, "
                         "so this is the integration test the live path cannot "
                         "be: deterministic, repeatable, and runnable with no "
                         "emulator.")
    ap.add_argument("--detector", choices=("original", "pbatch", "auto", "yolo-v8", "yolo-v9"),
                    default="original",
                    help="troop vision backend. Auto prefers verified PBatch weights.")
    ap.add_argument("--frames-fps", type=float, default=None,
                    help="treat --frames as a CONSTANT-RATE dump at this fps "
                         "(no manifest.json). Only correct for stills "
                         "extracted from a CFR video.")
    ap.add_argument("--hand", choices=("auto", "deck_pool", "crbab"),
                    default="auto",
                    help="hand classifier: 'deck_pool' requires a pool "
                         "covering this deck and fails if absent; 'auto' "
                         "falls back to crbab with a warning; 'crbab' forces "
                         "the incumbent")
    ap.add_argument("--hand-pool", type=Path,
                    default=Path(__file__).resolve().parent.parent
                    / "config" / "templates" / "deck_pool_hog26")
    ap.add_argument("--opp-elixir", action="store_true",
                    help="write the vision-derived opponent elixir SPEND into "
                         "the observation. Off by default: it is an estimate "
                         "and a lower bound (spells leave no body), while the "
                         "policy was trained on the engine's true value.")
    ap.add_argument("--opp-elixir-min-confidence", type=float, default=0.5,
                    help="minimum opponent-elixir confidence before "
                         "--opp-elixir writes it")
    ap.add_argument("--deploy-confidence", type=float, default=0.55,
                    help="vision score required to confirm an opponent deployment")
    ap.add_argument("--clock-anchor", help="recorded FRAME:SECONDS_REMAINING "
                    "from a verified regular-time timer in the first battle segment")
    ap.add_argument("--debug-dir", type=Path, default=None,
                    help="write annotated frames and debug.jsonl here "
                         "(live/debug_view.py). One frame per second.")
    ap.add_argument("--analysis-fps", type=float, default=DECISION_HZ,
                    help="recorded-board analysis rate; policy stays at 1 Hz")
    ap.add_argument("--debug-no-raw", action="store_true",
                    help="skip duplicate raw JPEGs when lossless source frames are retained")
    ap.add_argument("--until-eof", action="store_true",
                    help="process the full recording regardless of analysis wall time")
    args = ap.parse_args()
    if args.detector in ("yolo-v8", "yolo-v9"):
        ap.error("SudhishNeel weights require clear reuse permission and a safe compatible export. "
                 "Use --detector pbatch or original.")
    for name in ("seconds", "analysis_fps", "frames_fps"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            ap.error(f"--{name.replace('_', '-')} must be finite and positive")

    if args.frames and args.act:
        raise SystemExit("--act makes no sense while replaying a recording")
    if args.until_eof and not args.frames:
        ap.error("--until-eof requires --frames")
    if args.clock_anchor and not args.frames:
        ap.error("--clock-anchor requires --frames")
    if not 0 <= args.deploy_confidence <= 1:
        ap.error("--deploy-confidence must be in [0, 1]")
    if args.act and not args.battle_mode:
        ap.error("--act requires --battle-mode training-camp or friendly-battle")
    if args.ensure_match and (not args.act or args.actuator != "bluestacks"
                              or args.battle_mode != "training-camp"):
        ap.error("--ensure-match requires --act --actuator bluestacks --battle-mode training-camp")
    if args.frames and args.actuator == "windows":
        ap.error("--actuator windows requires a live window")
    checkpoint_policy = None
    if args.policy == "checkpoint":
        if args.ckpt is None or not args.ckpt.is_file():
            ap.error("--policy checkpoint requires --ckpt with an existing file")
        from python_ai.rl.abilities import ability_engine_slots
        checkpoint_policy = NeuralPolicy(
            args.ckpt, deck_ability_slots=len(ability_engine_slots(_training_deck_ids())),
            tactical=False, checkpoint_mode=True)
        if args.policy_seed is not None:
            if not 0 <= args.policy_seed < 2**63:
                ap.error("--policy-seed must be in [0, 2^63)")
            checkpoint_policy.torch.manual_seed(args.policy_seed)
    elif args.ckpt is not None:
        ap.error("--ckpt requires --policy checkpoint")
    elif args.policy_seed is not None:
        ap.error("--policy-seed requires --policy checkpoint")

    print(f"{'ACTING - will place real cards' if args.act else 'DRY RUN - watching only'}")
    if args.frames:
        if args.frames_fps:
            # A constant-rate dump, declared as one. RecordingSource carries
            # real per-frame stamps and suits tools/record_match.py output,
            # which is variable-rate. A directory extracted from a CFR video
            # has no manifest and is genuinely constant-rate, so synthesised
            # timestamps are correct, but only when stated: applied silently to
            # a variable-rate recording they would bake drift into the clock
            # templates. Hence a flag, not a fallback.
            from capture.frames import FrameDirSource  # noqa: PLC0415
            source = FrameDirSource(args.frames, fps=args.frames_fps)
            print(f"replaying {source.frame_count} stills from {args.frames} "
                  f"at a synthesised {args.frames_fps} fps")
        else:
            from capture.frames import RecordingSource  # noqa: PLC0415
            source = RecordingSource(args.frames)
            print(f"replaying {source.frame_count} frames from {args.frames}")
    else:
        source = WindowSource(args.window)
    clock_offset_ms = None
    if args.clock_anchor:
        try:
            index_text, time_text = args.clock_anchor.split(":", 1)
            anchor_index, remaining = int(index_text), float(time_text)
            if not 0 <= remaining <= 180 or anchor_index < 0:
                raise ValueError("anchor is outside regular match time")
            if args.frames_fps:
                if anchor_index >= source.frame_count:
                    raise ValueError("anchor frame is outside the recording")
                anchor_ms = anchor_index * 1000.0 / args.frames_fps
            else:
                anchor_ms = next(float(row["wall_time_ms"]) for row in source.rows
                                 if int(row["index"]) == anchor_index)
            clock_offset_ms = anchor_ms - (180.0 - remaining) * 1000.0
        except (ValueError, StopIteration):
            ap.error("--clock-anchor must name a recorded frame and 0–180 regular seconds remaining")
    # Small vision models run with fewer competing thread pools on this loop.
    unit_detector = None
    detector_name = "original"
    if args.detector in ("auto", "pbatch"):
        from live.pbatch_tiles import BackendUnavailable, PBatchTileDetector
        try:
            unit_detector = PBatchTileDetector(threads=2)
            detector_name = "pbatch"
        except BackendUnavailable as exc:
            if args.detector == "pbatch":
                ap.error(str(exc))
            print(f"PBatch unavailable ({exc}); falling back to original.")
    detector = Detector(DECK, onnx_cpu_threads=2, unit_detector=unit_detector)
    print(f"unit detector: {detector_name}")

    # Swap in the deck-restricted hand classifier at the composition root.
    # `Detector.run` calls `self.card_detector.run(image) -> (cards, ready)`
    # and DeckHandDetector answers in the same shape, so no fork of the
    # vendored detector is needed.
    #
    # The gain is fewer impossible cycle transitions: the stock reader confuses
    # cards within the deck consistently, which produces a hand history the
    # 8-card FIFO rules out. A pool built for another deck cannot be used (it
    # would map every unseen card onto its nearest eight), so that case falls
    # back to the stock reader, loudly.
    if args.hand != "crbab":
        try:
            from live.deck_hand import DeckHandDetector  # noqa: PLC0415
            detector.card_detector = DeckHandDetector(list(DECK), args.hand_pool)
            print(f"hand classifier: deck_pool ({args.hand_pool})")
        except Exception as exc:  # noqa: BLE001
            if args.hand == "deck_pool":
                raise
            print("*" * 70)
            print("WARNING: falling back to the CRBAB hand classifier.")
            print(f"  {exc}")
            print("  Identity will be materially worse -- see tools/bench_hand.py.")
            print("*" * 70)
    else:
        print("hand classifier: crbab (incumbent)")

    # Recorded in the run's output: a timing log that does not name its
    # execution provider cannot be compared with another.
    print(f"execution provider: "
          f"{detector.unit_detector.sess.get_providers()[0]}")
    if args.ensure_match:
        # tools/ is not on the path. Added here so a run without the flag does
        # not depend on the navigation code.
        if str(_ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(_ROOT / "tools"))
        from match_nav import ensure_in_match  # noqa: PLC0415
        ensure_in_match(detector)

    actuator = None
    if args.act and args.actuator == "windows":
        from actuator_windows import WindowsActuator
        actuator = WindowsActuator(args.window, source, dry_run=not args.act,
                                   calibration=args.calibration)
        print("Global stop key: Esc")
    elif args.act:
        actuator = AdbActuator(dry_run=not args.act)
    if actuator is not None:
        print(f"actuator backend: {actuator.backend}")
    if checkpoint_policy is not None:
        policy = checkpoint_policy
        print(f"policy: checkpoint {args.ckpt} (13977 floats; opponent "
              f"placement history observed, spend "
              f"{'from vision estimate' if args.opp_elixir else 'left unset'})")
    elif args.policy == "neural":
        # Copied first: a live training run rewrites this file, and reading it
        # mid-write loads a truncated checkpoint.
        import shutil, tempfile  # noqa: PLC0415
        frozen = Path(tempfile.gettempdir()) / "mvp_policy_snapshot.pth"
        shutil.copy2(args.checkpoint, frozen)
        policy = NeuralPolicy(frozen, tactical=not args.no_tactical,
                              reserve=args.reserve)
        print(f"policy: TRAINED NET from {args.checkpoint.name} "
              f"(episode {policy.episodes})"
              f"{'' if args.no_tactical else ' + tactical officer'}")
    elif args.policy == "teacher":
        from live.teacher_policy import TeacherPolicy  # noqa: PLC0415
        from live.unit_to_card import hand_card_id_for  # noqa: PLC0415
        policy = TeacherPolicy([hand_card_id_for(c.name) for c in DECK],
                               stage=args.teacher_stage)
        print(f"policy: UTILITY TEACHER on a per-decision mirror, rung "
              f"{args.teacher_stage if args.teacher_stage is not None else 'top'}"
              f", horizon {policy.teacher.horizon_ticks} ticks")
    else:
        policy = ScriptedPolicy()
        print("policy: scripted placeholder")
    costs, cost_warnings = deck_costs(DECK)
    for warning in cost_warnings:
        print(f"  !! card cost: {warning}")
    print(f"deck costs: {', '.join(f'{c:.0f}' for c in costs)}")
    # Printed in full: the loop is consistent whatever deck it holds, so this
    # line is what makes "live matches training" auditable.
    print("deck (derived from gym_wrapper.DEFAULT_DECK): "
          + ", ".join(c.name for c in DECK))
    ledger = ElixirLedger(costs=costs)

    # The hand comes from the cycle, not the screen. The per-frame reading
    # changes far more often than cards are played, and most of its slot
    # changes have no elixir drop behind them; the cycle is a strict 8-slot
    # FIFO, so the play history, which is read well, determines the hand
    # exactly. See hand_tracker.py.
    tracker = HandTracker(deck=tuple(_training_deck_ids()),
                          costs=deck_cost_by_sim_id(DECK))
    gate = ActionGate(enforce_staleness=not args.ignore_staleness)
    # Independent of the ledger: the ledger says whether the elixir trace
    # reconciled, this says whether a unit appeared. Only both being silent
    # means the game refused it.
    confirmer = PlacementConfirmer()

    debug = None
    if args.debug_dir is not None:
        from live.debug_view import DebugWriter  # noqa: PLC0415
        debug = DebugWriter(args.debug_dir, save_raw=not args.debug_no_raw)
        print(f"debug: annotated frames + JSONL -> {args.debug_dir}")

    if isinstance(source, WindowSource):
        surface_size, game_rect = source.capture_geometry()
        print(f"WGC surface {surface_size[0]}x{surface_size[1]}, "
              f"game rect (x,y,w,h)={game_rect}")
    duration = "through end of recording" if args.until_eof else f"for {args.seconds:.0f}s"
    print(f"capture {source.size[0]}x{source.size[1]}   "
          f"decision rate {DECISION_HZ} Hz   {duration}\n")
    print("  t     screen     units  elix  spent  hand                    "
          "decision                 ms   opp")

    # Timed by stage, so a slow run says which stage grew: execution provider,
    # capture or adapter.
    stages = Stages()

    # The match gate. Updated only here, on the thread that owns perception, so
    # there is a single writer; the decision loop only reads `match.in_match`.
    # It is debounced, unlike the raw `screen.name == "in_game"`, which let one
    # misread frame admit lobby frames to the readers or end the match early.
    match = MatchState()
    # A new battle deals a fresh opening hand; the previous match's FIFO no
    # longer applies.
    match.on_change(lambda in_match: tracker.reset() if in_match else None)
    # The ledger's spend feeds the observation; per match, like the hand.
    match.on_change(lambda in_match: ledger.new_match() if in_match else None)

    # Opponent deployments, deck, cycle and elixir, from visible bodies only.
    # One instance per match: the trackers hold history and are reset on the
    # match transition above.
    opponent = OpponentStateEstimator(min_confidence=args.deploy_confidence)
    match.on_change(lambda in_match: opponent.reset() if in_match else None)
    # Confirmed opponent deployments -> the observation's card-cycle block.
    # The engine's route is note_played_card(1, id), but this loop observes
    # through the encoder, so the same plays are handed to encode(). One
    # instance per match, reset with the estimator above.
    opponent_cycle = OpponentCycle()
    match.on_change(
        lambda in_match: opponent_cycle.reset() if in_match else None)

    # Free-running match clock, anchored on the first in-match board. The
    # screen clock reader does not transfer to this crop (README) and the
    # anchor's ~1 s error is small against every consumer here: the opponent
    # elixir model and the observation's time scalar.
    match_t0 = {"ms": None, "partial_start": False}
    first_arena_ms = None
    last_arena_ms = None
    entry_board = None
    match.on_change(lambda in_match: match_t0.update(ms=None, partial_start=False))

    def match_clock(wall_time_ms: float) -> tuple[float, int]:
        """(elapsed_s, tick) for this frame, anchored at the match's first
        board. Called only while in match."""
        if match_t0["ms"] is None:
            match_t0["ms"] = first_arena_ms if first_arena_ms is not None else wall_time_ms
            if match.matches_seen == 1 and clock_offset_ms is not None:
                match_t0["partial_start"] = match_t0["ms"] - clock_offset_ms >= CONTINUITY_GAP_MS
                match_t0["ms"] = clock_offset_ms
        elapsed = max(0.0, (wall_time_ms - match_t0["ms"]) / 1000.0)
        return elapsed, int(round(elapsed * TICKS_PER_SECOND))

    # Princess Tower HP from the printed numeral (live/tower_hp.py), when its
    # templates exist; the bar reading stands otherwise and per tower.
    tower_hp = None
    if not args.tower_bar_only:
        try:
            from live.tower_hp import TowerHpTracker  # noqa: PLC0415
            tower_hp = TowerHpTracker()
            print("tower HP: printed numeral, bar as fallback")
        except Exception as exc:                            # noqa: BLE001
            print(f"tower HP: bar only (numeral reader unavailable: {exc})")
    if tower_hp is not None:
        # A new match forgets every tower's maximum.
        match.on_change(lambda in_match: tower_hp.reset() if in_match else None)

    def perceive(frame):
        """capture-frame -> (State, GameState). Runs on the thread that owns
        perception: the worker when pipelined, the loop when --serial.
        """
        nonlocal first_arena_ms, last_arena_ms, entry_board
        perceive_started = time.perf_counter()
        t = perceive_started
        rgb = np.ascontiguousarray(frame.image[:, :, ::-1])
        native = Image.fromarray(rgb)
        small = native.resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
        t = stages.time("1 decode+resize", t)
        screen = detector.screen_detector.run(small)
        if screen.name != "in_game":
            first_arena_ms = last_arena_ms = None
            entry_board = None
            match.update(screen.name, frame.wall_time_ms)
            if debug is not None:
                debug.write_screen(frame, rgb, screen.name,
                                   (time.perf_counter() - perceive_started) * 1000)
            return screen, None
        state = detector.run(small, screen=screen)
        detect_end = stages.time("2 detector.run", t)
        detect_ms = (detect_end - t) * 1000.0
        t = detect_end
        if state is None:
            first_arena_ms = last_arena_ms = None
            entry_board = None
            match.update("invalid", frame.wall_time_ms)
            if debug is not None:
                debug.write_screen(frame, rgb, "invalid",
                                   (detect_end - perceive_started) * 1000)
            return screen, None
        if (last_arena_ms is None
                or frame.wall_time_ms - last_arena_ms >= CONTINUITY_GAP_MS):
            first_arena_ms = frame.wall_time_ms
        last_arena_ms = frame.wall_time_ms
        in_match = match.update(state.screen.name, frame.wall_time_ms)
        starting_segment = in_match and match_t0["ms"] is None
        plays_before = len(ledger.plays)
        if in_match:
            # The reading's own capture time, not now(): the ledger models
            # regeneration between samples, and a frame of latency is a quarter
            # of an elixir.
            ledger.update(state.numbers.elixir.number,
                          now=frame.wall_time_ms / 1000.0)
        elapsed, tick = (match_clock(frame.wall_time_ms) if in_match
                         else (0.0, 0))
        phase = phase_for_elapsed(elapsed) if in_match else Phase.SINGLE
        gs, _report = build_game_state(
            state, rgb, np.asarray(small),
            frame_index=frame.index, wall_time_ms=frame.wall_time_ms,
            seconds_elapsed=elapsed, phase=phase,
            my_elixir_spent=ledger.spent if in_match else 0.0,
            tower_hp=tower_hp if in_match else None)

        # Opponent reconstruction: bodies on this board -> deployments ->
        # deck, cycle and elixir. Only in a match: the lobby has no opponent,
        # and its UI would be tracked as one.
        estimate = None
        if in_match:
            if starting_segment and entry_board is not None:
                # Bodies seen during the entry debounce were already on the
                # board. They must not become deployments after an occlusion.
                first_elapsed, first_tick = match_clock(entry_board.wall_time_ms)
                opponent.update(entry_board.units, tick=first_tick,
                                frame_index=entry_board.frame_index,
                                wall_time_ms=entry_board.wall_time_ms,
                                phase=phase_for_elapsed(first_elapsed))
                entry_board = None
            estimate = opponent.update(
                gs.units, tick=tick, frame_index=frame.index,
                wall_time_ms=frame.wall_time_ms, phase=phase)
            partial_start = match_t0["partial_start"]
            if partial_start:
                estimate = replace(estimate, elixir_confidence=0.0,
                                   flags=(*estimate.flags, "opp_partial_start"))
            # Republished in full every board; the recorder keeps each play
            # once and in chronological order.
            opponent_cycle.record_new(estimate.new_deployments)
            gs = replace(gs, opp_deployments=estimate.deployments,
                         opp_elixir_estimate=estimate.elixir,
                         match_id=match.matches_seen,
                         opponent_plays=opponent_cycle.plays)
            if (args.opp_elixir and not partial_start
                    and estimate.elixir_confidence
                    >= args.opp_elixir_min_confidence):
                # Opt-in only: a lower bound on their spend, not a measurement.
                gs = replace(gs, opp_elixir_spent=estimate.elixir_spent)
        else:
            entry_board = gs

        raw_hand = gs.my_hand
        # The hand is replaced by the tracker's, not merged. The screen reading
        # still feeds the tracker as seed, tie-breaker between equal-cost cards
        # and desync detector, but the policy sees the FIFO's answer. Only in a
        # match: the tracker advances on elixir drops.
        if in_match:
            tracker.update(tuple(getattr(gs, "my_hand", ()) or ()),
                           ledger.plays[plays_before:])
            # Until the consensus window fills, `as_tuple()` is four UNKNOWNs,
            # which would mask every slot and freeze the agent for the first
            # ~25 frames; the screen reading stands until then.
            if tracker.seeded:
                gs = replace(gs, my_hand=tracker.as_tuple())
        # Optimistic debit. The bar being read is ~1 s old and the last tap
        # needs ~0.9 s more to land, so committed cards still look affordable
        # and the same elixir gets spent several times over. Subtracting what
        # is promised but not yet seen leave the bar is the better estimate,
        # and `my_elixir` is what affordability_mask gates on.
        owed = ledger.unconfirmed_cost if in_match else 0.0
        if owed:
            gs = replace(gs, my_elixir=max(0.0, gs.my_elixir - owed))
        ready = stages.time("3 build_game_state", t)

        if debug is not None:
            debug.write_board(rgb, state, gs, estimate, detect_ms=detect_ms,
                              state_ms=(ready - t) * 1000.0,
                              perceive_ms=(ready - perceive_started) * 1000.0,
                              raw_hand=raw_hand,
                              hand_reads=getattr(detector.card_detector, "last_reads", ())[1:5],
                              detector=detector_name,
                              unsupported=getattr(detector.unit_detector, "last_unsupported", ()),
                              clock_source=("manual_regular_anchor" if
                                            clock_offset_ms is not None and match.matches_seen == 1
                                            else "first_in_game_frame") if in_match else None)
            stages.time("4 debug output", ready)
        return state, gs

    replay = iter(source.sample_every(args.analysis_fps)) if args.frames else None
    pipelined = replay is None and not args.serial
    worker = None
    if pipelined:
        # Replay is never pipelined: it is the deterministic integration test,
        # and a thread racing a finite recording would reproduce differently
        # each run.
        worker = PerceptionWorker(source, detector, perceive)
        worker.start()
        print("perception: BACKGROUND THREAD (decisions use the newest board)")
    else:
        print("perception: inline" + (" [replay]" if replay else " [--serial]"))
    print()
    print("  t     screen     units  elix  spent  age   hand"
          "                     decision               ms")

    t0 = time.perf_counter()
    next_due = t0
    last_observed = None
    last_policy_board = last_policy_match = None
    next_replay_decision = float("-inf")
    n = slow = stale = 0
    last_gs = None
    ages = []
    waits: list[float] = []
    stop = getattr(actuator, "stopped", None)
    try:
        while args.until_eof or time.perf_counter() - t0 < args.seconds:
            if stop is not None and stop.is_set():
                print("Global stop key pressed")
                break
            now = time.perf_counter()
            if replay is None:
                if now < next_due:
                    time.sleep(min(0.02, next_due - now))
                    continue

            step = time.perf_counter()
            policy_now = now
            age_ms = 0.0
            captured_at = None
            board_index = n
            if pipelined:
                snap = worker.latest()
                if not worker.alive:
                    if worker.last_error is not None:
                        print(f"  perception stopped: {worker.last_error!r}")
                    else:
                        print("  capture window closed")
                    break
                if snap is None:
                    # The first board takes a whole detection (0.6-2.4 s).
                    # Without a sleep this spins a core on `latest()` and
                    # contends for the GIL with the adapter it is waiting for.
                    time.sleep(0.01)
                    continue
                snap, waited_ms = wait_for_fresher(worker, snap)
                if waited_ms:
                    waits.append(waited_ms)
                step = time.perf_counter()
                state, gs = snap.state, snap.game_state
                age_ms = snap.age_ms(step)
                captured_at = snap.captured_at
                board_index = snap.index
            else:
                frame = (next(replay, None) if replay is not None
                         else source.read_new(timeout_s=1.0))
                if frame is None:
                    print("  (no frame)")
                    if replay is not None or getattr(source, "closed", False):
                        break
                    continue
                state, gs = perceive(frame)
                if state is None:
                    continue
                board_index = frame.index
                if frame.captured_at is not None:
                    captured_at = frame.captured_at
                    age_ms = (time.perf_counter() - captured_at) * 1000.0
                if replay is not None:
                    # A recording's frames are exactly one sample interval of
                    # GAME time apart, however long perceive() took on each.
                    # Policies keep time with `now` (ScriptedPolicy's cooldown,
                    # TeacherPolicy's plan clock), so it must be the frame's
                    # own clock here: wall time would read every inline
                    # detection (0.6-2.4 s) as a stall.
                    policy_now = frame.wall_time_ms / 1000.0
                    if policy_now + 1e-9 < next_replay_decision:
                        continue
                    next_replay_decision = policy_now + 1.0 / DECISION_HZ

            # Phase-locked: the next tick is measured from the decision that
            # happened, so a wait shifts the cadence instead of being repaid by
            # a short interval. Once aligned to the producer the wait stops
            # triggering.
            if replay is None:
                next_due = time.perf_counter() + 1.0 / DECISION_HZ
            if args.act and match.matches_seen and not match.in_match:
                print("Match ended; stopping input")
                break
            if gs is None:
                print(f"  {now - t0:5.1f} {state.name[:10]:<10} no battle observation")
                continue

            # Fold this board into every pending placement, once per board: the
            # loop can sample the same published board twice when the producer
            # is slower than 1 Hz, and counting it twice would inflate
            # `observations`.
            if board_index != last_observed:
                confirmer.observe(gs, time.perf_counter())
                last_observed = board_index

            in_game = gs.match_id is not None
            fresh = board_index != last_policy_board and age_ms <= MAX_STALENESS_MS
            policy_ms = None
            if in_game and fresh:
                if gs.match_id != last_policy_match and hasattr(policy, "on_screen_change"):
                    policy.on_screen_change(False)
                    policy.on_screen_change(True)
                last_policy_board, last_policy_match = board_index, gs.match_id
                policy_started = time.perf_counter()
                policy_board = gs
                if "side_disagreement" in gs.flags:
                    policy_board = replace(gs, units=tuple(
                        unit for unit in gs.units if unit.team_from_badge in (None, unit.team)))
                decision = policy.decide(policy_board, state.ready, policy_now)
                policy_ms = (time.perf_counter() - policy_started) * 1000.0
            else:
                decision = Decision(None, DEFAULT_TILE,
                                    "not in game" if not in_game else "stale or repeated board")
            if checkpoint_policy is not None:
                print(f"  checkpoint action: {decision.why}", flush=True)
            if actuator is not None and decision.slot is not None:
                verdict = gate.check(board_index, age_ms)
                if verdict:
                    _card_tap, tile_tap = actuator.play(decision.slot,
                                                        *decision.tile)
                if verdict and not actuator.last_queued:
                    # Dropped: an earlier placement is still being tapped, so
                    # this one will never be sent. Booking it would mark the
                    # board acted on, open a confirmation that can only fail,
                    # and debit elixir from the ledger for a card never played.
                    gate.refuse("actuator_busy")
                    decision = Decision(None, decision.tile,
                                        f"[actuator busy] {decision.why}")
                elif verdict:
                    # Recorded once the placement is queued; an adb failure
                    # after that is counted by the actuator.
                    gate.record(board_index)
                    # The name comes from the hand the policy read
                    # (`gs.my_hand`), not CRBAB's stock icon read of
                    # `state.cards[1:5]`, which disagrees with the tracked hand
                    # on about half of placements. The confirmation oracle
                    # builds its target from this name, so a wrong one has it
                    # hunting for a unit never played. The stock crop is used
                    # only where the tracked slot is unreadable.
                    hand_names = [c.name for c in state.cards[1:5]]
                    hand_names += [""] * (4 - len(hand_names))
                    tracked_name = _sim_id_to_detector_name(
                        gs.my_hand[decision.slot]
                        if decision.slot < len(gs.my_hand) else -1)
                    rec = confirmer.issue(
                        gs, slot=decision.slot,
                        card_name=tracked_name or hand_names[decision.slot],
                        card_sim_id=(gs.my_hand[decision.slot]
                                     if decision.slot < len(gs.my_hand) else -1),
                        tile=tuple(decision.tile),
                        tap=(tile_tap.x, tile_tap.y),
                        now=time.perf_counter(),
                        owed=ledger.unconfirmed_cost)
                    # Ground truth: we know exactly which card and what it
                    # cost, which the bar cannot recover once 3 and 4 quantise
                    # to the same drop. Only a tap actually sent spends elixir:
                    # in dry run nothing reaches the game, and on a replay the
                    # elixir being read is a human's.
                    cost = (None if actuator.dry_run
                            else hand_cost(gs, decision.slot))
                    if cost is not None:
                        # No timestamp: the ledger stamps it on its own frame
                        # clock, and a wall clock would mix time bases so
                        # nothing ever expires. Tagged with the confirmer's
                        # sequence number so the two verdicts can be
                        # cross-tabulated.
                        ledger.record_play(cost, tag=rec.seq)
                else:
                    gate.refuse(verdict.reason)
                    decision = Decision(None, decision.tile,
                                        f"[{verdict.reason}] {decision.why}")

            ms = (time.perf_counter() - step) * 1000.0
            slow += ms > 1000.0
            stale += age_ms > MAX_STALENESS_MS
            ages.append(age_ms)
            last_gs = gs
            if debug is not None and in_game:
                live_latency = (None if captured_at is None else
                                (time.perf_counter() - captured_at) * 1000)
                debug.write_decision(decision, board_index, age_ms, ms,
                                     act=args.act, policy_ms=policy_ms,
                                     capture_to_decision_ms=live_latency)
                last_obs = getattr(policy, "last_observation", None)
                if policy_ms is not None and last_obs is not None:
                    # The exact vector the checkpoint consumed, so a manual
                    # battle can be replayed offline.
                    debug.write_observation(last_obs, board_index, decision_ms=ms)
            # [1:5], not [:4]: cards[0] is the "Next" preview. See
            # adapter._hand_ids.
            hand = ",".join(c.name[:6] for c in state.cards[1:5])
            print(f"  {now - t0:5.1f} {state.screen.name[:10]:<10} "
                  f"{len(gs.units):>5}  {gs.my_elixir:>4.0f}  {ledger.spent:>5.0f}  "
                  f"{age_ms:>4.0f}  {hand:<30} {decision.why:<22} {ms:>5.0f}  "
                  f"{len(gs.opp_deployments):>3}")
            n += 1
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        if worker is not None:
            worker.stop()
        if actuator is not None:
            actuator.close()
        source.close()

    elapsed = time.perf_counter() - t0
    print(f"\n" + f"{n} decisions in {elapsed:.0f}s   {n / max(elapsed, 1e-9):.2f} Hz"
          f"   decision over 1000ms: {slow}/{max(n, 1)}")
    if worker is not None:
        print(f"perception thread: {worker.frames} boards "
              f"({worker.frames / max(elapsed, 1e-9):.2f} Hz), errors {worker.errors}")
        if ages:
            a = np.array(ages)
            print(f"board age: mean {a.mean():.0f} ms  median {np.median(a):.0f}"
                  f"  p95 {np.percentile(a, 95):.0f}  max {a.max():.0f}"
                  f"   over {MAX_STALENESS_MS:.0f} ms on {stale}/{max(n, 1)}")
        p = worker.period
        print(f"producer period: {p * 1000:.0f} ms" if p else
              "producer period: not measured")
        if waits:
            w = np.array(waits)
            print(f"freshness waits: {len(waits)}/{max(n, 1)} decisions, "
                  f"mean {w.mean():.0f} ms  max {w.max():.0f} ms")
        else:
            print("freshness waits: none (boards already arriving on phase)")
        print("\nproducer period, by stage (median):")
        print(worker.stages.report())
    print("\nperceive, by stage (median):")
    print(stages.report(total_key=None))
    if tower_hp is not None:
        print(f"\ntower HP: {tower_hp.numeral_reads} numeral readings, "
              f"{tower_hp.fallbacks} fell back to the bar; maxima "
              f"{tower_hp.maxima()}")
    if hasattr(policy, "stats") and hasattr(policy.stats, "summary"):
        print(f"\nteacher: {policy.stats.summary()}")
        if getattr(policy, "last_gaps", None) is not None:
            print(f"mirror, last build fabricated: "
                  f"{', '.join(policy.last_gaps.fabricated()) or 'nothing'}")
    print(f"\n{gate.summary()}")
    print(f"taps issued: {len(actuator.taps) if actuator is not None else 0}"
          f"{'' if args.act else ' (dry run - none sent)'}")
    if actuator is not None and (actuator.dropped or actuator.errors):
        # Dropped means a placement was still being tapped when the next was
        # chosen: rare at 1 Hz, and a sign the actuator is the bottleneck if
        # not.
        print(f"actuator: {actuator.dropped} dropped (still tapping), "
              f"{actuator.errors} errors"
              + (f" - last {actuator.last_error!r}" if actuator.last_error else ""))
    print(f"our elixir spent{' (last match)' if match.matches_seen > 1 else ''}: "
          f"{ledger.spent:.0f} over {ledger.cards} cards, "
          f"residual {ledger.residual:+.0f}, "
          f"{ledger.rejected} issued plays never confirmed")

    # Opponent side: what was actually reconstructed, so a run states it rather
    # than leaving the zero-filled observation to imply nothing happened.
    if last_gs is not None and last_gs.opp_deployments:
        by_card: dict[str, int] = {}
        for event in last_gs.opp_deployments:
            by_card[event.card_real_name] = by_card.get(event.card_real_name, 0) + 1
        listed = ", ".join(f"{name} x{n}" for name, n in sorted(by_card.items()))
        print(f"opponent: {len(last_gs.opp_deployments)} deployments detected "
              f"({listed})")
        if last_gs.opp_elixir_estimate is not None:
            print(f"opponent elixir estimate: {last_gs.opp_elixir_estimate:.1f} "
                  f"(ladder-phase assumption; ESTIMATE, not a reading)")
    elif match.matches_seen:
        print("opponent: no deployment evidence this match")
    if debug is not None:
        print(debug.summary())
        debug.close()

    # `ledger.rejected` conflates a refused placement with a reconciliation
    # failure; the cross-tab separates them, and its listed rows are ground
    # truth for what the real game rejects.
    confirmer.close_all()
    confirmer.apply_ledger(ledger.confirmed_tags, ledger.rejected_tags)
    print()
    print(confirmer.summary())
    if args.confirm_log:
        confirmer.write_log(args.confirm_log)
        print(f"\nplacement log: {args.confirm_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
