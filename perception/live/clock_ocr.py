"""Visual match clock reader and monotonic anchor tracker.

Reads Clash Royale's top-right countdown clock (`Time left: m:ss`) directly
from full-resolution capture frames using normalized digit templates and
anchors `seconds_remaining` / `elapsed` to true game time even when capture
attaches mid-match.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from readers.clock import DigitTemplates, normalise_glyph  # noqa: E402

CLOCK_TEMPLATES_DIR = _ROOT / "config" / "templates" / "clock_digits"
MIN_CLOCK_SCORE = 0.60


@dataclass(frozen=True)
class ClockReading:
    """Single-frame OCR reading of the top-right match clock."""

    seconds_remaining: int
    text: str
    score: float


def _load_clock_templates(templates_dir: Path | None = None) -> DigitTemplates | None:
    target = templates_dir or CLOCK_TEMPLATES_DIR
    if not (target / "digits.json").is_file():
        return None
    return DigitTemplates.load(target)


def _extract_clock_boxes(roi_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    h, _w = roi_bgr.shape[:2]
    if h < 8:
        return []
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 120)
    amber = (hsv[:, :, 2] > 195) & (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 42)
    mask = (white | amber).astype(np.uint8) * 255
    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
    min_h = max(6, int(round(h * 0.42)))
    max_h = max(min_h + 2, int(round(h * 0.96)))
    boxes = []
    for idx in range(1, num):
        x, y, bw, bh, area = stats[idx]
        if min_h <= bh <= max_h and 2 <= bw <= int(h * 1.15) and area >= 12:
            boxes.append((int(x), int(y), int(bw), int(bh)))
    boxes.sort(key=lambda b: b[0])
    if len(boxes) != 3:
        return []
    # Expect colon spacing between minute digit (boxes[0]) and tens (boxes[1]).
    colon_gap = boxes[1][0] - (boxes[0][0] + boxes[0][2])
    second_gap = boxes[2][0] - (boxes[1][0] + boxes[1][2])
    if colon_gap < max(3, int(h * 0.18)) or colon_gap <= max(second_gap, 1):
        return []
    return boxes


class ClockOcrReader:
    """Stateless template OCR for Clash Royale's top-right `m:ss` clock."""

    def __init__(self, templates_dir: Path | None = None):
        self.templates = _load_clock_templates(templates_dir)

    @property
    def available(self) -> bool:
        return self.templates is not None and len(self.templates.templates) == 10

    def read(self, bgr_image: np.ndarray) -> ClockReading | None:
        if not self.available or bgr_image is None or bgr_image.ndim != 3:
            return None
        h, w = bgr_image.shape[:2]
        if h < 120 or w < 80:
            return None
        y0, y1 = int(0.022 * h), int(0.049 * h)
        x0, x1 = int(0.860 * w), int(0.988 * w)
        roi = bgr_image[y0:y1, x0:x1]
        boxes = _extract_clock_boxes(roi)
        if not boxes:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        chars: list[str] = []
        min_score = 1.0
        for bx, by, bw, bh in boxes:
            glyph = normalise_glyph(gray[by:by + bh, bx:bx + bw])
            digit, score = self.templates.classify(glyph)
            chars.append(digit)
            min_score = min(min_score, float(score))
        if min_score < MIN_CLOCK_SCORE:
            return None
        minutes = int(chars[0])
        tens = int(chars[1])
        ones = int(chars[2])
        if tens > 5:
            return None
        remaining = minutes * 60 + tens * 10 + ones
        return ClockReading(
            seconds_remaining=remaining,
            text=f"{minutes}:{tens}{ones}",
            score=round(min_score, 3),
        )


class MatchClockTracker:
    """Combines frame OCR readings with wall-clock continuity."""

    def __init__(self, reader: ClockOcrReader | None = None, match_duration_s: float = 180.0):
        self.reader = reader or ClockOcrReader()
        self.match_duration_s = float(match_duration_s)
        self.reset()

    def reset(self) -> None:
        self._anchor_remaining: float | None = None
        self._anchor_wall_ms: float | None = None
        self._pending_remaining: float | None = None
        self._pending_wall_ms: float | None = None
        self._pending_count: int = 0
        self._last_text: str | None = None
        self._last_score: float | None = None

    def update(self, bgr_image: np.ndarray | None, wall_ms: float,
               fallback_elapsed: float = 0.0) -> dict:
        reading = self.reader.read(bgr_image) if bgr_image is not None else None
        estimated = True

        if reading is not None:
            rem = float(reading.seconds_remaining)
            if self._anchor_remaining is None or self._anchor_wall_ms is None:
                self._anchor_remaining = rem
                self._anchor_wall_ms = float(wall_ms)
                self._pending_count = 0
                estimated = False
            else:
                expected = max(
                    0.0,
                    self._anchor_remaining - max(0.0, float(wall_ms) - self._anchor_wall_ms) / 1000.0,
                )
                if abs(rem - expected) <= 4.0:
                    self._anchor_remaining = rem
                    self._anchor_wall_ms = float(wall_ms)
                    self._pending_count = 0
                    estimated = False
                else:
                    if (self._pending_remaining is not None
                            and abs(rem - self._pending_remaining) <= 2.0):
                        self._pending_count += 1
                    else:
                        self._pending_remaining = rem
                        self._pending_wall_ms = float(wall_ms)
                        self._pending_count = 1
                    if self._pending_count >= 2:
                        self._anchor_remaining = rem
                        self._anchor_wall_ms = float(wall_ms)
                        self._pending_count = 0
                        estimated = False
            self._last_text = reading.text
            self._last_score = reading.score

        if self._anchor_remaining is not None and self._anchor_wall_ms is not None:
            dt_s = max(0.0, float(wall_ms) - self._anchor_wall_ms) / 1000.0
            remaining = max(0.0, self._anchor_remaining - dt_s)
            elapsed = max(0.0, self.match_duration_s - remaining)
            return {
                "secondsRemaining": round(remaining, 2),
                "elapsed": round(elapsed, 2),
                "estimated": estimated,
                "ocrText": self._last_text,
                "ocrScore": self._last_score,
            }

        elapsed = max(0.0, float(fallback_elapsed))
        remaining = max(0.0, self.match_duration_s - elapsed)
        return {
            "secondsRemaining": round(remaining, 2),
            "elapsed": round(elapsed, 2),
            "estimated": True,
            "ocrText": None,
            "ocrScore": None,
        }
