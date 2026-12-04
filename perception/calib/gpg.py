"""Google Play Games reference calibration and its game content bounds."""
from pathlib import Path

from calib.homography import load_profile, profile_for_game_crop
from contracts import CalibrationProfile

REFERENCE_PROFILE = Path(__file__).resolve().parents[1] / "config" / "profile_gpg_1920x1080.json"
# Bounds of the portrait game within the reference desktop recording.
GAME_RECT = (686, 40, 1236, 1012)


def game_crop_profile(size: tuple[int, int]) -> CalibrationProfile:
    return profile_for_game_crop(load_profile(REFERENCE_PROFILE), size, GAME_RECT)
