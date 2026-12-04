"""Shared geometry and title for the local GUI simulator test surface.

The surface draws in these client-relative fractions, so changing window size
or DPI does not change the calibration.  Both the Tk surface and the input
controller import this module; there is no second copy of the coordinates.
"""
from __future__ import annotations

TITLE = "ELIXIRMIND GUI TEST SURFACE"

# (left, top, right, bottom), client fractions.  The board's y=0 row is at
# `bottom` (our side), matching ClashEnv's coordinate convention.
ARENA = (0.055, 0.105, 0.945, 0.755)
CARD_Y = 0.875
CARD_XS = (0.16, 0.385, 0.61, 0.835)
CARDS = tuple((x, CARD_Y) for x in CARD_XS)


def arena_rect(width: int, height: int):
    left, top, right, bottom = ARENA
    return (left * width, top * height, right * width, bottom * height)


def card_centres(width: int, height: int):
    return [(x * width, CARD_Y * height) for x in CARD_XS]


def client_to_tile(x: float, y: float, width: int, height: int):
    """Client pixels -> engine tile (18x34), or None outside the arena."""
    ax0, ay0, ax1, ay1 = arena_rect(width, height)
    if not (ax0 <= x <= ax1 and ay0 <= y <= ay1):
        return None
    tx = int((x - ax0) / max(1.0, ax1 - ax0) * 18)
    ty = int((ay1 - y) / max(1.0, ay1 - ay0) * 34)
    return max(0, min(17, tx)), max(0, min(33, ty))


def client_to_slot(x: float, y: float, width: int, height: int):
    """Client pixels -> hand slot 0-3, or None outside the four card hitboxes."""
    card_w = 0.175 * width
    card_h = 0.095 * height
    cy = CARD_Y * height
    if abs(y - cy) > card_h / 2:
        return None
    for slot, cx in enumerate(x * width for x in CARD_XS):
        if abs(x - cx) <= card_w / 2:
            return slot
    return None
