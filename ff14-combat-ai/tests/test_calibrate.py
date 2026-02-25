"""Tests for calibration wizard auto-detection and parsing helpers."""

from __future__ import annotations

import numpy as np

from tools.calibrate import CalibrationWizard


def _synthetic_ui_frame(width: int = 1920, height: int = 1080) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Player HP bar.
    frame[860:878, 600:920] = (0, 220, 0)  # BGR green

    # Target info frame with border.
    x, y, w, h = 760, 20, 340, 24
    frame[y : y + h, x : x + w] = (35, 35, 35)
    frame[y : y + 2, x : x + w] = (240, 240, 240)
    frame[y + h - 2 : y + h, x : x + w] = (240, 240, 240)
    frame[y : y + h, x : x + 2] = (240, 240, 240)
    frame[y : y + h, x + w - 2 : x + w] = (240, 240, 240)

    # Hotbar slots (12 squares).
    sx, sy, slot, spacing = 560, 980, 40, 2
    for idx in range(12):
        px = sx + idx * (slot + spacing)
        frame[sy : sy + slot, px : px + slot] = (65, 65, 65)
        frame[sy : sy + 1, px : px + slot] = (210, 210, 210)
        frame[sy + slot - 1 : sy + slot, px : px + slot] = (210, 210, 210)
        frame[sy : sy + slot, px : px + 1] = (210, 210, 210)
        frame[sy : sy + slot, px + slot - 1 : px + slot] = (210, 210, 210)

    # Party list bars.
    for i in range(8):
        py = 300 + i * 28
        frame[py : py + 12, 120:340] = (0, 190, 0)

    return frame


def test_auto_detection_on_screenshot_with_known_ui_positions() -> None:
    wizard = CalibrationWizard()
    frame = _synthetic_ui_frame()

    rois = wizard.auto_detect_rois(frame)

    assert "player_hp_bar" in rois
    assert "target_info" in rois
    assert "hotbar_1" in rois
    assert "party_list" in rois

    hp = rois["player_hp_bar"]
    assert abs(hp[0] - 600) < 120
    assert abs(hp[1] - 860) < 120

    hotbar = rois["hotbar_1"]
    assert hotbar[2] > 300
    assert hotbar[1] > 900


def test_manual_fallback_flow() -> None:
    wizard = CalibrationWizard()
    frame = _synthetic_ui_frame()
    wizard.manual_roi_provider = lambda _name, _frame: (10, 20, 30, 40)
    wizard._ask_yes_no = lambda _q, default=True: False  # type: ignore[assignment]

    chosen = wizard._confirm_or_manual("player_hp_bar", (600, 860, 320, 18), frame)  # noqa: SLF001

    assert chosen == (10, 20, 30, 40)


def test_color_sampling_produces_valid_hsv_ranges() -> None:
    wizard = CalibrationWizard()
    roi = np.zeros((40, 200, 3), dtype=np.uint8)
    roi[:, :] = (0, 200, 0)

    profile = wizard.sample_hsv_range(roi)

    low = profile["filled_hsv_low"]
    high = profile["filled_hsv_high"]
    assert len(low) == 3
    assert len(high) == 3
    assert 0 <= low[0] <= high[0] <= 179
    assert 0 <= low[1] <= high[1] <= 255
    assert 0 <= low[2] <= high[2] <= 255


def test_keybind_capture_works_with_modifiers() -> None:
    wizard = CalibrationWizard()

    parsed = wizard.parse_keybind_input("Ctrl+Shift+5")

    assert parsed["key"] == "5"
    assert parsed["modifier"] == "ctrl"
    assert parsed["modifiers"] == ["ctrl", "shift"]
