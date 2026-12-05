"""CPU inference for the published PBatch foot-position model.

Channel order and decoding geometry are from Pbatch/ClashRoyaleBuildABot at
e8daa011b0bc991d1e0ff7f082fabd003bc24fff (MIT, see vendored LICENSE.md).
"""
from __future__ import annotations

import time

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

from clashroyalebuildabot.constants import (
    DISPLAY_HEIGHT, DISPLAY_WIDTH, SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH,
    TILE_HEIGHT, TILE_INIT_X, TILE_INIT_Y, TILE_WIDTH,
)
from clashroyalebuildabot.namespaces.units import Position, Transport, UnitDetection, Units
from live.unit_to_card import UnitMappingError, card_id_for, is_board_presence

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "external" / "pbatch"
MODEL_SHA256 = "65600908b448a72d94d470b234868105a3425059bbaddb365b7976d71f7d3c67"
VIEW = (8, 33, 360, 513)
CONFIDENCE = 0.40
MERGE_RADIUS = 0.60

# The published graph has 110 classes. Each class owns adjacent ally/enemy
# channels. The vendored box detector's class list ends after ZAPPY.
CHANNEL_UNITS = """
ARCHER ARCHER_QUEEN BALLOON BANDIT BARBARIAN BARBARIAN_HUT BAT BATTLE_HEALER
BATTLE_RAM BOMB_TOWER BOMBER BOWLER BRAWLER CANNON CANNON_CART DARK_PRINCE
DART_GOBLIN ELECTRO_DRAGON ELECTRO_GIANT ELECTRO_SPIRIT ELECTRO_WIZARD
ELITE_BARBARIAN ELIXIR_COLLECTOR ELIXIR_GOLEM_LARGE ELIXIR_GOLEM_MEDIUM
ELIXIR_GOLEM_SMALL EXECUTIONER FIRE_SPIRIT FIRECRACKER FISHERMAN FLYING_MACHINE
FURNACE GIANT GIANT_SKELETON GIANT_SNOWBALL GOBLIN GOBLIN_CAGE GOBLIN_DRILL
GOBLIN_HUT GOLDEN_KNIGHT GOLEM GOLEMITE GUARD HEAL_SPIRIT HOG HOG_RIDER
BABY_DRAGON HUNTER ICE_GOLEM ICE_SPIRIT ICE_WIZARD INFERNO_DRAGON INFERNO_TOWER
KNIGHT LAVA_HOUND LAVA_PUP LITTLE_PRINCE LUMBERJACK MAGIC_ARCHER MEGA_KNIGHT
MEGA_MINION MIGHTY_MINER MINER MINION MINIPEKKA MONK MORTAR MOTHER_WITCH
MUSKETEER NIGHT_WITCH PEKKA PHOENIX_EGG PHOENIX_LARGE PHOENIX_SMALL PRINCE
PRINCESS RAM_RIDER RASCAL_BOY RASCAL_GIRL ROYAL_GHOST ROYAL_GIANT ROYAL_GUARDIAN
ROYAL_HOG ROYAL_RECRUIT SKELETON SKELETON_DRAGON SKELETON_KING SPARKY SPEAR_GOBLIN
TESLA TOMBSTONE VALKYRIE WALL_BREAKER WITCH WIZARD X_BOW ZAPPY BERSERKER
BOSS_BANDIT GOBLIN_DEMOLISHER GOBLIN_GIANT GOBLIN_MACHINE GOBLINSTEIN
GOBLINSTEIN_DOCTOR RUNE_GIANT SKELETON_BARREL SPIRIT_EMPRESS SPIRIT_EMPRESS_MOUNTED
SUSPICIOUS_BUSH BOMB
""".split()


class BackendUnavailable(RuntimeError):
    """A requested detector cannot be started."""


def _board_units():
    supported = {}
    for i, symbol in enumerate(CHANNEL_UNITS):
        unit = getattr(Units, symbol, None)
        if unit is None or not is_board_presence(unit.name):
            continue
        try:
            card_id_for(unit.name)
        except UnitMappingError:
            continue
        supported[i] = unit
    return supported


def decode_tiles(probs, offsets, supported, threshold=CONFIDENCE):
    """Decode grid cells into model-assigned sides and continuous unit feet."""
    channels, rows, cols = np.nonzero(probs >= threshold)
    scores = probs[channels, rows, cols]
    feet = (np.stack((rows, cols), axis=1) + offsets[:, rows, cols].T) / 2
    teams = ([], [])
    diagnostic = {}
    kept = {}
    for i in np.argsort(-scores, kind="stable"):
        channel = int(channels[i])
        row, col = map(float, feet[i])
        if not (0 <= row < 32 and 0 <= col < 18):
            continue
        klass, team = divmod(channel, 2)
        score = float(scores[i])
        unit = supported.get(klass)
        if unit is None:
            key = (CHANNEL_UNITS[klass].lower(), team)
            diagnostic.setdefault(key, score)
            continue

        group = kept.setdefault((team, unit.transport == Transport.AIR), [])
        if any((row - y) ** 2 + (col - x) ** 2 < MERGE_RADIUS ** 2 for y, x in group):
            continue
        group.append((row, col))
        point = (
            (TILE_INIT_X + col * TILE_WIDTH) * SCREENSHOT_WIDTH / DISPLAY_WIDTH,
            (DISPLAY_HEIGHT - TILE_INIT_Y - (32 - row) * TILE_HEIGHT)
            * SCREENSHOT_HEIGHT / DISPLAY_HEIGHT,
        )
        position = Position(None, score, int(col), 31 - int(row), foot=point)
        teams[team].append(UnitDetection(unit, position))

    unsupported = [{"name": name, "team": team, "conf": round(score, 4)}
                   for (name, team), score in diagnostic.items()]
    return teams, unsupported


class PBatchTileDetector:
    def __init__(self, *, threads=2, confidence=CONFIDENCE):
        path = MODEL_DIR / "units_tiles.onnx"
        try:
            model = path.read_bytes()
        except OSError as exc:
            raise BackendUnavailable(f"PBatch model missing at {path}") from exc
        if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
            raise BackendUnavailable(f"PBatch model failed SHA-256 verification: {path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self.sess = ort.InferenceSession(
                model, sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise BackendUnavailable(f"PBatch model could not start on CPU: {exc}") from exc
        expected_input = [("images", "tensor(uint8)", [1, 480, 352, 3])]
        expected_outputs = {"tile_probs": [1, 220, 64, 36], "foot_offsets": [1, 2, 64, 36]}
        if ([(item.name, item.type, item.shape) for item in self.sess.get_inputs()] != expected_input
                or {item.name: item.shape for item in self.sess.get_outputs()} != expected_outputs):
            raise BackendUnavailable("PBatch model signature differs from the reviewed revision")

        self.supported = _board_units()
        self.confidence = confidence
        self.last_unsupported = []
        self.last_timings = {}

    def warmup(self):
        dummy = np.zeros((1, 480, 352, 3), dtype=np.uint8)
        self.sess.run(["tile_probs", "foot_offsets"], {"images": dummy})

    def run(self, image):
        if isinstance(image, np.ndarray):
            if image.shape != (SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH, 3):
                raise ValueError("PBatch expects a 368 × 652 RGB screenshot")
            x0, y0, x1, y1 = VIEW
            view = np.ascontiguousarray(image[y0:y1, x0:x1], dtype=np.uint8)[None]
        else:
            if image.size != (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT) or image.mode != "RGB":
                raise ValueError("PBatch expects a 368 × 652 RGB screenshot")
            view = np.asarray(image.crop(VIEW), dtype=np.uint8)[None]
        started = time.perf_counter()
        scores, offsets = self.sess.run(["tile_probs", "foot_offsets"], {"images": view})
        inference_done = time.perf_counter()
        teams, self.last_unsupported = decode_tiles(
            scores[0], offsets[0], self.supported, self.confidence)
        self.last_timings = {"onnx": (inference_done - started) * 1000,
                             "postprocessing": (time.perf_counter() - inference_done) * 1000}
        return teams
