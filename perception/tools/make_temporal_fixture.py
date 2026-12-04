"""Build a controlled temporal fixture from one real battle frame.

SYNTHETIC, and labelled as such wherever it is used: the arena pixels come from
a real Google Play Games capture (tests/assets/tower_numerals_2030_549x976.jpg),
but the *timing* is manufactured. One detected enemy body is covered with a
background patch for the first frames and then revealed, so the sequence is
"empty board -> a unit appears". That is the one thing a still cannot provide,
and it is what the deployment tracker consumes.

The patch is copied from elsewhere in the same frame, so no foreign pixels are
introduced. It is not a substitute for a recorded match; it is a fixture that
proves the pixels -> detector -> adapter -> tracker -> event chain runs, and
that a body appearing is reported exactly once.

    python perception/tools/make_temporal_fixture.py \
        --frame perception/tests/assets/tower_numerals_2030_549x976.jpg \
        --out integration/frames_appear --reveal-at 6 --frames 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_ENGINE = _ROOT.parent / "python_ai"
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

from clashroyalebuildabot.constants import (  # noqa: E402
    SCREENSHOT_HEIGHT,
    SCREENSHOT_WIDTH,
)
from clashroyalebuildabot.detectors.detector import Detector  # noqa: E402
from clashroyalebuildabot.namespaces.cards import Cards  # noqa: E402


def _deck():
    """The eight card objects the detector must be built with."""
    names = ("hog_rider", "musketeer", "cannon", "ice_golem",
             "skeletons", "ice_spirit", "the_log", "fireball")
    by_name = {getattr(c, "name", ""): c for c in vars(Cards).values()}
    return [by_name[n] for n in names]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--reveal-at", type=int, default=6)
    ap.add_argument("--pad", type=int, default=8)
    args = ap.parse_args()

    native = Image.open(args.frame).convert("RGB")
    small = native.resize((SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT), Image.LANCZOS)
    state = Detector(_deck(), onnx_cpu_threads=2).run(small)
    if state is None or not state.enemies:
        raise SystemExit("no enemy unit detected in this frame; choose another")

    best = max(state.enemies, key=lambda u: float(u.position.conf))
    left, top, right, bottom = best.position.bbox
    sx = native.width / SCREENSHOT_WIDTH
    sy = native.height / SCREENSHOT_HEIGHT
    box = (max(0, int(left * sx) - args.pad),
           max(0, int(top * sy) - args.pad),
           min(native.width, int(right * sx) + args.pad),
           min(native.height, int(bottom * sy) + args.pad))
    width, height = box[2] - box[0], box[3] - box[1]
    print(f"masking {best.unit.name} conf={best.position.conf:.2f} box={box}")

    image = np.array(native)
    # A patch from directly below the body: same arena floor, no other unit in
    # this frame (the detector's own boxes were checked for overlap).
    patch_top = min(native.height - 1, box[3] + height)
    patch = image[patch_top:patch_top + height, box[0]:box[2]].copy()
    if patch.shape[:2] != (height, width):
        patch = np.resize(patch, (height, width, 3))

    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.frames):
        frame = image.copy()
        if i < args.reveal_at:
            frame[box[1]:box[3], box[0]:box[2]] = patch
        Image.fromarray(frame).save(args.out / f"f{i:03d}.jpg", quality=92)
    print(f"wrote {args.frames} frames to {args.out}; "
          f"body revealed at frame {args.reveal_at}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
