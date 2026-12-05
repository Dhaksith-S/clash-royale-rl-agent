"""Hand identity against a template pool of our own eight cards.

CRBAB's `CardDetector` hashes each slot crop to 8x8 greyscale and matches it
against its stock icons with a Hungarian assignment. Its pool is already the
deck (eight cards plus five `blank` entries), so off-deck reads are rare; what
remains is within-deck confusion, from two causes:

1. The templates are from the wrong domain. A stock icon is 252x313 and frames
   the whole character; the live slot crop is 61x73, zoomed tighter, and
   carries the magenta cost badge. Corresponding cells of the two 8x8 grids
   hold different content.
2. 8x8 is 64 numbers for a 4,453-pixel crop, applied to eight cards that must
   be told apart from each other.

So these templates are cut from this game's own hand slots, in the live loop's
368x652 `CARD_CONFIG` geometry (`tools/build_icon_templates.py --frames`), and
matched at 48x40.

Contrast-normalised greyscale, not colour: the game renders an unaffordable
card in true greyscale, so a colour feature is absent exactly when the card is
unaffordable. Mean/std normalisation is invariant to that desaturation and the
brightness wash.

Edge cases:

- Empty slot. Between a play and the next card sliding in, the slot shows a
  blue card-back. The cost badge alone cannot decide this, because a dimmed
  card's badge is greyscale too. Over 1,872 in-match slots:

  | bucket | share | best correlation |
  |---|---|---|
  | has badge | 80.3% | median 0.997, p05 0.856 |
  | no badge, greyscale (dimmed card) | 15.1% | median 0.785, p05 0.513 |
  | no badge, coloured (card-back) | 4.6% | median 0.559, max 0.571 |

  A slot holds a card if it shows a badge or is greyscale; correlation then decides identity. The last two rows overlap in correlation, so both signals are needed.
- A card mid-drag leaves a partial render, which lands in the coloured-no-badge
  bucket and reads `blank`. `readers/hand.HandStabiliser` turns a run of those
  back into one play.
- A duplicate cannot occur in a real hand (eight distinct cards, strict FIFO).
  `assign="hungarian"`, the default, forbids it; `assign="argmax"` is kept for
  diagnosis. On 120 labelled crops they tie on accuracy (96.7%) and differ on
  sequence invariants: impossible cycle transitions 16.7% for argmax against
  5.3% for hungarian, duplicates 0.6% against 0.4%.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import NamedTuple
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from clashroyalebuildabot.constants import (  # noqa: E402
    CARD_CONFIG,
    SCREENSHOT_HEIGHT,
    SCREENSHOT_WIDTH,
)
from clashroyalebuildabot.namespaces.cards import Card, Cards  # noqa: E402
from readers.hand import ICON_SHAPE, has_cost_badge, normalise_icon  # noqa: E402

#: A pool is per deck, and the default is the deck we play.
#: `deck_pool_hog26` is `gym_wrapper.DEFAULT_DECK` (2.6 Hog Cycle), cut from
#: `assets/recordings/2026-09-02 19-33-22.mp4`. `deck_pool_giant` is the July
#: recordings' deck, which `tests/` and the match_practice_01 benchmark score
#: against. Kept separate: a slot holds one of eight cards, and a sixteen-card
#: pool would give away the design's one advantage over open-set recognition.
DEFAULT_POOL = _ROOT / "config" / "templates" / "deck_pool_hog26"

#: Below this best correlation a slot is reported `blank` rather than
#: guessed. In-match correlations are bimodal (real matches 0.75-0.95,
#: animation frames below 0.35); this sits in the gap.
MIN_SCORE = 0.45

#: A selected card is lifted out of its slot, and a rigid template misses
#: it. Tapping a card raises its art by a stable 11 px of a 73 px slot, and
#: correlation against the unshifted template collapses from ~0.99 to 0.26-0.39
#: while the card stays legible. A card is selected precisely when it is about
#: to be played, so these are the frames placement depends on most. The window
#: is searched only when the direct match is poor.
LIFT_SEARCH = (-14, 3)
SEARCH_TRIGGER = 0.75

#: Mean std across the colour axis below which a slot is rendered in true
#: greyscale. CRBAB uses the same statistic and threshold for "is this card
#: affordable"; it is one question, computed once per slot.
GREY_STD_THRESHOLD = 5.0


class _Window(NamedTuple):
    """One slot's pixels and the two cheap facts derived from them."""

    tall: np.ndarray
    base: int
    height: int
    badge: bool
    colour: float
    present: bool


@dataclass(frozen=True)
class SlotRead:
    card: Card
    score: float
    runner_up: float
    has_badge: bool

    @property
    def margin(self) -> float:
        return self.score - self.runner_up


class DeckPoolMissing(FileNotFoundError):
    """The restricted deck template pool has not been built."""


def load_pool(directory: Path | str = DEFAULT_POOL) -> dict[str, np.ndarray]:
    """Templates keyed by CRBAB card name, from a built pool directory. The pool's
    `icons.json` keys by simulator id; `live/unit_to_card.hand_card_id_for` is
    the one mapping between the two.
    """
    from live.unit_to_card import hand_card_id_for  # noqa: PLC0415

    directory = Path(directory)
    index_path = directory / "icons.json"
    if not index_path.exists():
        raise DeckPoolMissing(
            f"no restricted deck pool at {directory}. Build it with:\n"
            f"  perception/.venv/Scripts/python.exe "
            f"perception/tools/build_icon_templates.py \\\n"
            f"      --frames <frame dir> --out {directory} --cluster\n"
            f"then name the clusters with --label."
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))

    by_sim_id: dict[int, str] = {}
    for card in vars(Cards).values():
        name = getattr(card, "name", None)
        if not name or name == "blank":
            continue
        by_sim_id.setdefault(hand_card_id_for(name), name)

    pool: dict[str, np.ndarray] = {}
    for sim_id, meta in index.items():
        image = cv2.imread(str(directory / meta["file"]), cv2.IMREAD_COLOR)
        if image is None:
            raise DeckPoolMissing(f"could not read {directory / meta['file']}")
        name = by_sim_id.get(int(sim_id))
        if name is None:
            raise DeckPoolMissing(
                f"pool holds simulator id {sim_id} with no CRBAB card")
        pool[name] = image
    return pool


class DeckHandDetector:
    """Drop-in for `CardDetector`: `run(image) -> (cards, ready)`. `cards[0]` is
    the next-card preview and `cards[1:5]` the hand.
    """

    def __init__(
        self,
        deck: list[Card],
        pool_dir: Path | str = DEFAULT_POOL,
        assign: str = "hungarian",
        min_score: float = MIN_SCORE,
    ):
        if assign not in ("argmax", "hungarian"):
            raise ValueError(f"assign must be argmax or hungarian, got {assign!r}")
        self.deck = list(deck)
        self.assign = assign
        self.min_score = min_score
        self.last_reads: tuple[SlotRead, ...] = ()

        pool = load_pool(pool_dir)
        missing = [c.name for c in self.deck if c.name not in pool]
        if missing:
            raise DeckPoolMissing(
                f"the deck pool at {pool_dir} has no template for {missing}. "
                "It was built from a recording of a DIFFERENT deck -- rebuild "
                "it from footage of this one, or the loop will read every one "
                "of those cards as whichever of the eight it least mismatches."
            )

        self._names = [c.name for c in self.deck]
        self._cards = {c.name: c for c in self.deck}
        # (n_cards, 48*40), unit-normalised so a dot product is the correlation
        # and the match is one matmul.
        stack = []
        for name in self._names:
            vec = normalise_icon(pool[name]).ravel()
            stack.append(vec / (np.linalg.norm(vec) + 1e-6))
        self._templates = np.asarray(stack, dtype=np.float32)

    def _vec(self, crop_bgr: np.ndarray) -> np.ndarray:
        vec = normalise_icon(crop_bgr).ravel()
        return vec / (np.linalg.norm(vec) + 1e-6)

    def _best_over_lift(self, tall: np.ndarray, base: int, height: int):
        """Best (scores, dy) over the vertical lift window. `tall` is the slot
        crop grown up by -LIFT_SEARCH[0] rows and down by LIFT_SEARCH[1];
        `base` is where the unshifted slot begins inside it.
        """
        direct = self._templates @ self._vec(tall[base:base + height])
        if float(direct.max()) >= SEARCH_TRIGGER:
            return direct, 0

        best, best_dy = direct, 0
        for dy in range(LIFT_SEARCH[0], LIFT_SEARCH[1]):
            if dy == 0:
                continue
            top = base + dy
            if top < 0 or top + height > tall.shape[0]:
                continue
            scores = self._templates @ self._vec(tall[top:top + height])
            if float(scores.max()) > float(best.max()):
                best, best_dy = scores, dy
        return best, best_dy

    def _slot_windows(self, image):
        """Per slot: grown crop, base row, height, and whether a card is there.
        One PIL crop per slot; each lift offset is a numpy slice. `present` is
        the badge-or-greyscale rule.
        """
        out = []
        for x0, y0, x1, y1 in CARD_CONFIG:
            top = max(0, y0 + LIFT_SEARCH[0])
            bottom = min(SCREENSHOT_HEIGHT, y1 + LIFT_SEARCH[1])
            tall = np.ascontiguousarray(
                np.array(image.crop((x0, top, x1, bottom)).convert("RGB"))[:, :, ::-1])
            base = y0 - top
            height = y1 - y0
            crop = tall[base:base + height]
            badge = has_cost_badge(crop)
            colour = float(np.mean(np.std(crop.astype(np.float32), axis=2)))
            present = badge or colour < GREY_STD_THRESHOLD
            out.append(_Window(tall, base, height, badge, colour, present))
        return out

    def _read_window(self, window: _Window, gate_presence: bool) -> SlotRead:
        if gate_presence and not window.present:
            return SlotRead(Cards.BLANK, 0.0, 0.0, window.badge)
        tall, base, height, badge = (window.tall, window.base,
                                     window.height, window.badge)
        scores, _dy = self._best_over_lift(tall, base, height)
        order = np.argsort(scores)[::-1]
        best, second = float(scores[order[0]]), float(scores[order[1]])
        if best < self.min_score:
            return SlotRead(Cards.BLANK, best, second, badge)
        return SlotRead(self._cards[self._names[order[0]]], best, second, badge)

    def _read(self, crop_bgr: np.ndarray, gate_presence: bool) -> SlotRead:
        """One fixed crop, no lift search. For diagnostics and tests."""
        badge = has_cost_badge(crop_bgr)
        colour = float(np.mean(np.std(crop_bgr.astype(np.float32), axis=2)))
        if gate_presence and not (badge or colour < GREY_STD_THRESHOLD):
            return SlotRead(Cards.BLANK, 0.0, 0.0, badge)
        scores = self._templates @ self._vec(crop_bgr)
        order = np.argsort(scores)[::-1]
        best, second = float(scores[order[0]]), float(scores[order[1]])
        if best < self.min_score:
            return SlotRead(Cards.BLANK, best, second, badge)
        return SlotRead(self._cards[self._names[order[0]]], best, second, badge)

    def run(self, image):
        """`image` is a PIL image already at CRBAB's 368x652."""
        if image.size != (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT):
            image = image.resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT))
        windows = self._slot_windows(image)

        if self.assign == "argmax":
            reads = [self._read_window(windows[0], gate_presence=False)]
            reads += [self._read_window(w, gate_presence=True)
                      for w in windows[1:]]
        else:
            reads = self._hungarian(windows)

        self.last_reads = tuple(reads)
        ready = self._detect_if_ready(windows[1:])
        return [r.card for r in reads], ready

    def _hungarian(self, windows) -> list[SlotRead]:
        """A bijection over the slots that actually hold a card. Empty slots are
        left out of the assignment, so it cannot be spent on a slot with no
        card. Its value shows on the dimmed cards, where the matcher is least
        certain (module docstring).
        """
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        live = [i for i, w in enumerate(windows) if i == 0 or w.present]
        if not live:
            return [SlotRead(Cards.BLANK, 0.0, 0.0, w.badge) for w in windows]
        scores = np.stack([self._best_over_lift(windows[i].tall, windows[i].base,
                                                windows[i].height)[0]
                           for i in live])
        rows, cols = linear_sum_assignment(-scores)

        reads = [SlotRead(Cards.BLANK, 0.0, 0.0, w.badge) for w in windows]
        for r, c in zip(rows, cols):
            row = scores[r]
            best = float(row[c])
            second = max((float(score) for i, score in enumerate(row) if i != c),
                         default=0.0)
            card = self._cards[self._names[c]] if best >= self.min_score else Cards.BLANK
            reads[live[r]] = SlotRead(card, best, second,
                                      windows[live[r]].badge)
        return reads

    @staticmethod
    def _detect_if_ready(hand_windows):
        """Which hand slots are affordable: CRBAB's `mean(std over the colour
        axis) > 5`, which works because an unaffordable card is rendered in
        true greyscale.
        """
        return [i for i, w in enumerate(hand_windows)
                if w.colour > GREY_STD_THRESHOLD]


DEFAULT_EMBEDDER_MODEL = _ROOT / "models" / "external" / "pbatch" / "card_embedder.onnx"
DEFAULT_EMBEDDER_BANK = _ROOT / "models" / "external" / "pbatch" / "card_embeddings.npz"
MIN_EMBED_SCORE = 0.58


def _resolve_embed_card(raw_name: str, by_norm: dict[str, Card]) -> tuple[Card, bool]:
    """Map an embedding bank label to a CRBAB `Card` without guessing."""
    import re  # noqa: PLC0415

    name = str(raw_name or "").strip()
    if not name or name == "blank" or name.startswith("blank_"):
        return Cards.BLANK, True
    normed = re.sub(r"[^a-z0-9]", "", name.lower())
    if normed in by_norm:
        return by_norm[normed], False
    base = re.sub(r"_(ev\d+|star\d+)$", "", name.lower())
    base_norm = re.sub(r"[^a-z0-9]", "", base)
    if base_norm in by_norm:
        return by_norm[base_norm], False
    return Card(name, False, 0, [], -1), False


class CardEmbedderHandDetector:
    """Open-set hand recognition using PBatch's `card_embedder.onnx` + bank.

    Unlike `DeckHandDetector`, this identifies cards outside any fixed 8-card
    pool (e.g. Knight, Firecracker, Mini P.E.K.K.A) instead of clamping them
    to `Cards.BLANK` (`Unknown`), while letting downstream policy guards flag
    off-deck cards honestly rather than substituting another card.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        bank_path: Path | str | None = None,
        *,
        threads: int = 2,
        min_score: float = MIN_EMBED_SCORE,
    ):
        import re  # noqa: PLC0415
        import onnxruntime as ort  # noqa: PLC0415

        self.model_path = Path(model_path) if model_path else DEFAULT_EMBEDDER_MODEL
        self.bank_path = Path(bank_path) if bank_path else DEFAULT_EMBEDDER_BANK
        if not self.model_path.is_file():
            raise FileNotFoundError(f"missing card_embedder.onnx at {self.model_path}")
        if not self.bank_path.is_file():
            raise FileNotFoundError(f"missing card_embeddings.npz at {self.bank_path}")

        self.min_score = float(min_score)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self.sess.get_inputs()[0].name

        bank = np.load(self.bank_path)
        raw_names = [str(n) for n in bank["names"]]
        vecs = np.asarray(bank["vectors"], dtype=np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-6)
        self._vectors = vecs
        self._names = raw_names

        by_norm: dict[str, Card] = {}
        for card in vars(Cards).values():
            if isinstance(card, Card) and card is not Cards.BLANK:
                by_norm[re.sub(r"[^a-z0-9]", "", card.name.lower())] = card

        resolved = [_resolve_embed_card(n, by_norm) for n in raw_names]
        self._cards = [c for c, _ in resolved]
        self._is_blank = np.array([b for _, b in resolved], dtype=bool)
        self.last_reads: tuple[SlotRead, ...] = ()

    def warmup(self) -> None:
        dummy = np.zeros((5, 72, 56, 3), dtype=np.uint8)
        self.sess.run(None, {self._input_name: dummy})

    def _embed_batch(self, rgb_crops: list[np.ndarray]) -> np.ndarray:
        batch = np.stack(
            [cv2.resize(crop, (56, 72), interpolation=cv2.INTER_AREA) for crop in rgb_crops],
            axis=0,
        ).astype(np.uint8, copy=False)
        emb = self.sess.run(None, {self._input_name: batch})[0]
        emb = np.asarray(emb, dtype=np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-6)
        return emb @ self._vectors.T

    def _slot_stats(self, rgb: np.ndarray, bgr: np.ndarray) -> tuple[list[np.ndarray], list[bool], list[float], list[bool]]:
        crops_rgb: list[np.ndarray] = []
        badges: list[bool] = []
        colours: list[float] = []
        presents: list[bool] = []
        for x0, y0, x1, y1 in CARD_CONFIG:
            crop_bgr = bgr[y0:y1, x0:x1]
            badge = has_cost_badge(crop_bgr)
            colour = float(np.mean(np.std(crop_bgr.astype(np.float32), axis=2)))
            present = badge or colour < GREY_STD_THRESHOLD
            crops_rgb.append(rgb[y0:y1, x0:x1])
            badges.append(badge)
            colours.append(colour)
            presents.append(present)
        return crops_rgb, badges, colours, presents

    def _pick_from_scores(self, scores: np.ndarray, badge: bool) -> SlotRead:
        order = np.argsort(scores)[::-1]
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else best_idx
        best = float(scores[best_idx])
        second = float(scores[second_idx])
        if self._is_blank[best_idx] or best < self.min_score:
            return SlotRead(Cards.BLANK, best, second, badge)
        return SlotRead(self._cards[best_idx], best, second, badge)

    def run(self, image):
        if isinstance(image, np.ndarray):
            rgb = image
            if rgb.shape[1] != SCREENSHOT_WIDTH or rgb.shape[0] != SCREENSHOT_HEIGHT:
                rgb = cv2.resize(rgb, (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT),
                                 interpolation=cv2.INTER_AREA)
            if not rgb.flags["C_CONTIGUOUS"]:
                rgb = np.ascontiguousarray(rgb)
        else:
            if image.size != (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT):
                image = image.resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT))
            rgb = np.ascontiguousarray(np.array(image.convert("RGB")))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        crops_rgb, badges, colours, presents = self._slot_stats(rgb, bgr)
        sim_matrix = self._embed_batch(crops_rgb)

        # Handle selected/lifted hand slots (`LIFT_SEARCH`) when score dips on live card.
        lift_indices = []
        lift_crops = []
        for i in range(1, len(CARD_CONFIG)):
            top_idx = int(np.argmax(sim_matrix[i]))
            if not self._is_blank[top_idx] and float(sim_matrix[i, top_idx]) < 0.72:
                x0, y0, x1, y1 = CARD_CONFIG[i]
                h = y1 - y0
                top = max(0, y0 - 10)
                lift_indices.append(i)
                lift_crops.append(rgb[top:top + h, x0:x1])
        if lift_crops:
            lifted_sims = self._embed_batch(lift_crops)
            for idx, l_row in zip(lift_indices, lifted_sims):
                if float(np.max(l_row)) > float(np.max(sim_matrix[idx])) + 0.04:
                    sim_matrix[idx] = l_row

        reads: list[SlotRead] = [self._pick_from_scores(sim_matrix[0], badges[0])]
        # Hand slots 1..4: resolve live non-blank slots without duplicating distinct cards.
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        live_slots: list[int] = []
        hand_reads: dict[int, SlotRead] = {}
        for slot_i in range(1, len(CARD_CONFIG)):
            top_idx = int(np.argmax(sim_matrix[slot_i]))
            best = float(sim_matrix[slot_i, top_idx])
            if (not presents[slot_i] and best < 0.80) or self._is_blank[top_idx] or best < self.min_score:
                second = float(np.partition(sim_matrix[slot_i], -2)[-2]) if sim_matrix.shape[1] > 1 else 0.0
                hand_reads[slot_i] = SlotRead(Cards.BLANK, best, second, badges[slot_i])
            else:
                live_slots.append(slot_i)

        if live_slots:
            nonblank_cols = np.where(~self._is_blank)[0]
            sub = sim_matrix[np.ix_(live_slots, nonblank_cols)]
            r_ind, c_ind = linear_sum_assignment(-sub)
            for r, c in zip(r_ind, c_ind):
                slot_i = live_slots[r]
                col_idx = int(nonblank_cols[c])
                best = float(sim_matrix[slot_i, col_idx])
                row_nb = sub[r]
                second = max((float(v) for j, v in enumerate(row_nb) if j != c), default=0.0)
                card = self._cards[col_idx] if best >= self.min_score else Cards.BLANK
                hand_reads[slot_i] = SlotRead(card, best, second, badges[slot_i])

        for slot_i in range(1, len(CARD_CONFIG)):
            reads.append(hand_reads[slot_i])

        self.last_reads = tuple(reads)
        ready = [i for i, c in enumerate(colours[1:]) if c > GREY_STD_THRESHOLD]
        return [r.card for r in reads], ready
