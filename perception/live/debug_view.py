"""Annotated frames and per-board JSON for the live loop, on the loop's threads.

Reuses what the loop already has -- the CRBAB `State` with its boxes, the
`GameState` the adapter built, the opponent estimate -- and writes two shapes of
evidence:

  frame_XXXXXX.jpg   the captured arena with ally boxes in blue and enemy boxes
                     in red, each labelled with its class and confidence
  debug.jsonl        one line per board and one per decision: what perception
                     saw, what the opponent model derived, and how long each
                     stage took

Figures the requirement asks for that this deliberately does NOT invent: a
model confidence for the decision. The policy samples from a categorical
distribution, so a per-decision probability is available only by re-deriving it
from the logits; the sampled action's own probability is not a credibility
measure and printing it would invite it to be read as one. The decision line
says what was chosen and why instead.

No framework, no server: a JPEG and a JSON line per second is enough to debug a
live match and survives the loop exiting.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Ally blue, enemy red -- the same sides the requirement names.
ALLY_COLOUR = (60, 150, 255)
ENEMY_COLOUR = (230, 45, 70)
TEXT_COLOUR = (255, 255, 255)

# One annotated frame per second is plenty to inspect; the detector runs ~6 Hz
# and writing every board would spend more time on JPEG than on vision.
MIN_FRAME_INTERVAL_S = 1.0


@dataclass
class _Box:
    team: int
    name: str
    confidence: float
    rect: tuple[int, int, int, int]
    point: bool = False


def _boxes(state, width: int, height: int) -> list[_Box]:
    """CRBAB detection boxes mapped from its screenshot space to this frame."""
    from clashroyalebuildabot.constants import (  # noqa: PLC0415
        SCREENSHOT_HEIGHT,
        SCREENSHOT_WIDTH,
    )
    sx = width / SCREENSHOT_WIDTH
    sy = height / SCREENSHOT_HEIGHT

    out: list[_Box] = []
    for team, units in ((0, getattr(state, "allies", ())),
                        (1, getattr(state, "enemies", ()))):
        for unit in units:
            bbox = unit.position.bbox
            if bbox is None:
                x, y = unit.position.foot
                rect = (round(x * sx) - 5, round(y * sy) - 5,
                        round(x * sx) + 5, round(y * sy) + 5)
            else:
                left, top, right, bottom = bbox
                rect = (int(left * sx), int(top * sy), int(right * sx), int(bottom * sy))
            out.append(_Box(
                team=team,
                name=str(getattr(unit.unit, "name", "?")),
                confidence=float(getattr(unit.position, "conf", 0.0)),
                rect=rect, point=bbox is None,
            ))
    return out


def annotate(frame_rgb: np.ndarray, state) -> np.ndarray:
    """Draw the detector's boxes on a copy of the frame."""
    image = Image.fromarray(np.ascontiguousarray(frame_rgb))
    draw = ImageDraw.Draw(image)
    for box in _boxes(state, image.width, image.height):
        colour = ALLY_COLOUR if box.team == 0 else ENEMY_COLOUR
        shape = draw.ellipse if box.point else draw.rectangle
        shape(box.rect, outline=colour, width=2)
        label = f"{box.name} {box.confidence:.2f}"
        x, y = box.rect[0], max(0, box.rect[1] - 12)
        draw.text((x + 1, y + 1), label, fill=(0, 0, 0))
        draw.text((x, y), label, fill=TEXT_COLOUR)
    return np.asarray(image)


class DebugWriter:
    """Writes annotated frames and JSON lines under one integration directory."""

    def __init__(self, directory: Path, *, frame_interval_s: float = MIN_FRAME_INTERVAL_S,
                 save_raw: bool = True):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.frame_interval_s = frame_interval_s
        self.save_raw = save_raw
        self._last_frame_ms = float("-inf")
        self._log = (self.directory / "debug.jsonl").open("x", encoding="utf-8")
        self._lock = threading.Lock()
        self.frames_written = 0
        self.lines_written = 0

    # --- per board, on the perception thread ---

    def write_board(self, frame_rgb: np.ndarray, state, game_state, estimate,
                    *, detect_ms: float = 0.0, state_ms: float = 0.0,
                    perceive_ms: float = 0.0, raw_hand=(), hand_reads=(),
                    clock_source: str | None = None, detector: str = "original",
                    unsupported=()) -> None:
        images = self._write_images(frame_rgb, state, game_state.frame_index,
                                    game_state.wall_time_ms)
        record = {
            "kind": "board",
            "frame": game_state.frame_index,
            "wall_time_ms": round(game_state.wall_time_ms, 1),
            "screen": getattr(getattr(state, "screen", None), "name", "?"),
            "detector": detector,
            "unsupported_detections": list(unsupported),
            "match": game_state.match_id,
            "clock_source": clock_source,
            "seconds_elapsed": round(game_state.seconds_elapsed, 2),
            "phase": getattr(game_state.phase, "name", str(game_state.phase)),
            "elixir": round(game_state.my_elixir, 2),
            "hand": list(game_state.my_hand),
            "raw_hand": list(raw_hand),
            "hand_reads": [
                {"name": read.card.name, "score": round(read.score, 3),
                 "margin": round(read.margin, 3), "has_badge": read.has_badge}
                for read in hand_reads
            ],
            "flags": list(game_state.flags),
            "units": [
                {"name": u.unit_name, "team": u.team, "x": u.tile_x,
                 "y": u.tile_y, "conf": round(u.confidence, 3),
                 "hp": round(u.hp_fraction, 3), "hp_measured": u.hp_measured,
                 "badge_team": u.team_from_badge}
                for u in game_state.units
            ],
            "towers": {
                key: {"hp": round(getattr(game_state, key).hp_fraction, 3),
                      "measured": getattr(game_state, key).hp_measured}
                for key in ("own_king", "own_princess_left",
                            "own_princess_right", "opp_king",
                            "opp_princess_left", "opp_princess_right")
            },
            # In the lobby there is no opponent estimate. Record that
            # explicitly rather than dropping the board, so lobby frames and
            # invalid-frame states are still evidence.
            "opponent": ({
                "available": False,
                "deployments": 0,
                "new": [],
                "deck": [],
                "deck_confidence": 0.0,
                "cycle_hand": [],
                "cycle_next": [],
                "elixir_estimate": None,
                "elixir_confidence": 0.0,
                "elixir_spent": 0.0,
                "flags": [],
            } if estimate is None else {
                "available": True,
                "deployments": len(estimate.deployments),
                "new": [
                    {"card": e.card_real_name, "sim_id": e.card_sim_id,
                     "x": e.tile_x, "y": e.tile_y,
                     "tick": e.tick, "wall_time_ms": round(e.wall_time_ms, 3),
                     "conf": round(e.confidence, 3)}
                    for e in estimate.new_deployments
                ],
                "deck": list(estimate.deck),
                "deck_confidence": estimate.deck_confidence,
                "cycle_hand": list(estimate.cycle_hand),
                "cycle_next": estimate.cycle_next,
                "cycle_confidence": estimate.cycle_confidence,
                "elixir_estimate": round(estimate.elixir, 2),
                "elixir_confidence": estimate.elixir_confidence,
                "elixir_spent": round(estimate.elixir_spent, 2),
                "flags": list(estimate.flags),
            }),
            "detect_ms": round(detect_ms, 1),
            "state_ms": round(state_ms, 1),
            "perceive_ms": round(perceive_ms, 1),
            **images,
        }
        self._write(record)

    def write_screen(self, frame, frame_rgb, screen: str, processing_ms: float) -> None:
        self._write({"kind": "board", "frame": frame.index,
                     "wall_time_ms": round(frame.wall_time_ms, 1),
                     "screen": screen, "match": None, "hand": [], "elixir": None, "units": [],
                     "perceive_ms": round(processing_ms, 1),
                     **self._write_images(frame_rgb, None, frame.index, frame.wall_time_ms)})

    def _write_images(self, frame_rgb, state, index: int, stamp: float) -> dict:
        images = {"image": None, "raw_image": None}
        if stamp + 1e-6 < self._last_frame_ms + self.frame_interval_s * 1000:
            return images
        self._last_frame_ms = stamp
        if self.save_raw:
            images["raw_image"] = f"raw_{index:06d}.jpg"
            Image.fromarray(frame_rgb).save(self.directory / images["raw_image"], quality=92)
        if state is not None:
            images["image"] = f"frame_{index:06d}.jpg"
            Image.fromarray(annotate(frame_rgb, state)).save(
                self.directory / images["image"], quality=82)
            self.frames_written += 1
        return images

    # --- per decision, on the loop thread ---

    def write_observation(self, observation, board_index: int,
                          *, decision_ms: float = 0.0) -> None:
        """The exact vector the policy consumed, compactly.

        The 13,977 floats are not worth a JSON line each: the layout is fixed,
        so the non-zero indices and values identify the vector, and the
        opponent-cycle block is the part this run exists to check.
        """
        obs = np.asarray(observation, np.float32).reshape(-1)
        nonzero = np.flatnonzero(obs)
        self._write({
            "kind": "observation",
            "board": board_index,
            "size": int(obs.size),
            "nonzero": int(nonzero.size),
            "sum": round(float(obs.sum()), 4),
            "values": {str(int(i)): float(obs[i]) for i in nonzero},
            "tail_nonzero": {
                str(int(i)): round(float(obs[i]), 5)
                for i in nonzero if i >= 13600
            },
            "decision_ms": round(decision_ms, 1),
        })

    def write_decision(self, decision, board_index: int, age_ms: float,
                       decision_ms: float, *, act: bool,
                       policy_ms: float | None = None,
                       capture_to_decision_ms: float | None = None) -> None:
        self._write({
            "kind": "decision",
            "board": board_index,
            "elapsed_ms": round(decision_ms, 1),
            "policy_ms": None if policy_ms is None else round(policy_ms, 1),
            "age_ms": round(age_ms, 1),
            "latency_ms": round(decision_ms if capture_to_decision_ms is None
                                else capture_to_decision_ms, 1),
            "latency_basis": ("processing" if capture_to_decision_ms is None
                              else "capture_to_decision"),
            "mode": "act" if act else "dry-run",
            "slot": decision.slot,
            "tile": list(decision.tile),
            "why": decision.why,
        })

    # --- housekeeping ---

    def _write(self, record: dict) -> None:
        with self._lock:
            self._log.write(json.dumps(record) + "\n")
            self._log.flush()
            self.lines_written += 1

    def close(self) -> None:
        self._log.close()

    def summary(self) -> str:
        return (f"debug: {self.lines_written} JSON lines, "
                f"{self.frames_written} annotated frames in {self.directory}")
