"""Capture one live Windows frame and render an annotated calibration overlay (read-only).

Use this before enabling real-time control on Windows 11 to verify:
  1. The exact window title matches a visible top-level window.
  2. The WGC surface size matches Win32 physical bounds unambiguous to DPI scaling.
  3. The four hand slot click centers and sample arena tile points land accurately
     on the game UI without sending any mouse input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PERCEPTION = Path(__file__).resolve().parents[1]
if str(_PERCEPTION) not in sys.path:
    sys.path.insert(0, str(_PERCEPTION))

from actuator_windows import WindowsActuator, list_visible_windows  # noqa: E402
from calib.gpg import game_crop_profile  # noqa: E402
from calib.homography import homography_from_profile, load_profile  # noqa: E402
from capture.window import WindowSource  # noqa: E402

SAMPLE_TILES: tuple[tuple[str, int, int], ...] = (
    ("own_back_left", 2, 3),
    ("own_back_right", 15, 3),
    ("own_king", 9, 3),
    ("own_princess_l", 3, 6),
    ("own_princess_r", 14, 6),
    ("own_center", 9, 8),
    ("left_bridge", 3, 16),
    ("right_bridge", 14, 16),
    ("opp_princess_l", 3, 27),
    ("opp_princess_r", 14, 27),
    ("opp_king", 9, 30),
)


def render_overlay(image_bgr, profile, output_path: Path) -> None:
    """Save a cropped game frame annotated with hand slots and sample tile centers."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    rgb = image_bgr[:, :, ::-1].copy()
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    height, width = image_bgr.shape[:2]
    mapping = homography_from_profile(profile, (height, width))

    for slot in range(4):
        key = f"hand_slot_{slot}"
        if key not in profile.rois:
            continue
        x, y, w, h = profile.rois[key]
        cx, cy = x + w / 2, y + h / 2
        draw.rectangle((x, y, x + w, y + h), outline=(0, 255, 0), width=2)
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=(0, 255, 0))
        draw.text((x + 4, y + 4), f"S{slot}", fill=(0, 255, 0))

    for label, tx, ty in SAMPLE_TILES:
        px, py = mapping.tile_to_screen([[tx, ty]])[0]
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), outline=(255, 220, 0), width=2)
        draw.text((px + 8, py - 8), f"{label} ({tx},{ty})", fill=(255, 220, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-windows", action="store_true",
                        help="print visible top-level window titles and exit")
    parser.add_argument("--window", help="exact title of the Clash Royale / emulator window")
    parser.add_argument("--calibration", type=Path,
                        help="optional calibration profile JSON; defaults to GPG crop profile")
    parser.add_argument("--out", type=Path,
                        default=Path("runs") / "windows-calibration" / "overlay.png",
                        help="output path for the annotated PNG overlay")
    args = parser.parse_args()

    if args.list_windows:
        for title in list_visible_windows():
            print(title)
        return 0
    if not args.window:
        parser.error("--window is required unless --list-windows is set")

    source = WindowSource(args.window)
    try:
        frame = source.read()
        surface, (left, top, width, height) = source.capture_geometry()
        print(f"Window: {args.window!r}")
        print(f"WGC surface: {surface[0]}x{surface[1]}, game rect: (x={left}, y={top}, w={width}, h={height})")

        profile = load_profile(args.calibration) if args.calibration else game_crop_profile((width, height))
        render_overlay(frame.image, profile, args.out)
        print(f"Saved overlay: {args.out}")

        actuator = WindowsActuator(args.window, source, dry_run=True, calibration=args.calibration)
        try:
            print("Verified desktop click coordinates (dry run - no input sent):")
            for slot in range(4):
                card, _ = actuator.points(slot, 9, 8)
                print(f"  hand_slot_{slot}: ({card.x}, {card.y})")
            for label, tx, ty in SAMPLE_TILES:
                _, target = actuator.points(0, tx, ty)
                print(f"  {label:<16} tile=({tx:>2}, {ty:>2}) -> ({target.x}, {target.y})")
        finally:
            actuator.close()
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
