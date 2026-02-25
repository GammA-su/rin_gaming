"""Synthetic-image tests for HSV-based bar reading."""

from __future__ import annotations

import numpy as np

from src.perception.bar_reader import BarReader, load_color_profiles


def _make_horizontal_bar(
    width: int,
    height: int,
    filled_pct: float,
    filled_color_bgr: tuple[int, int, int],
    empty_color_bgr: tuple[int, int, int] = (30, 30, 30),
) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = np.array(empty_color_bgr, dtype=np.uint8)
    filled_width = int(round(width * max(0.0, min(1.0, filled_pct))))
    if filled_width > 0:
        image[:, :filled_width] = np.array(filled_color_bgr, dtype=np.uint8)
    return image


def _make_segmented_bar(
    segments: int,
    filled_segments: int,
    segment_width: int = 24,
    height: int = 12,
    fill_color_bgr: tuple[int, int, int] = (255, 0, 0),
    empty_color_bgr: tuple[int, int, int] = (20, 20, 20),
) -> np.ndarray:
    total_width = segments * segment_width
    image = np.zeros((height, total_width, 3), dtype=np.uint8)
    image[:, :] = np.array(empty_color_bgr, dtype=np.uint8)
    for index in range(max(0, min(segments, filled_segments))):
        x1 = index * segment_width
        x2 = x1 + segment_width
        image[:, x1:x2] = np.array(fill_color_bgr, dtype=np.uint8)
    return image


def test_read_bar_100_percent_within_two_percent() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_horizontal_bar(
        width=200,
        height=16,
        filled_pct=1.0,
        filled_color_bgr=(0, 255, 0),
    )
    value = reader.read_bar(roi, "player_hp")
    assert abs(value - 1.0) <= 0.02


def test_read_bar_50_percent_within_two_percent() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_horizontal_bar(
        width=200,
        height=16,
        filled_pct=0.5,
        filled_color_bgr=(0, 255, 0),
    )
    value = reader.read_bar(roi, "player_hp")
    assert abs(value - 0.5) <= 0.02


def test_read_bar_0_percent_within_two_percent() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_horizontal_bar(
        width=200,
        height=16,
        filled_pct=0.0,
        filled_color_bgr=(0, 255, 0),
    )
    value = reader.read_bar(roi, "player_hp")
    assert abs(value - 0.0) <= 0.02


def test_segmented_bar_detection_1_of_3() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_segmented_bar(segments=3, filled_segments=1)
    assert reader.read_bar_segmented(roi, segments=3) == [True, False, False]


def test_segmented_bar_detection_2_of_3() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_segmented_bar(segments=3, filled_segments=2)
    assert reader.read_bar_segmented(roi, segments=3) == [True, True, False]


def test_segmented_bar_detection_3_of_3() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    roi = _make_segmented_bar(segments=3, filled_segments=3)
    assert reader.read_bar_segmented(roi, segments=3) == [True, True, True]


def test_color_phase_detection_red_blue_green() -> None:
    reader = BarReader(load_color_profiles("config/color_profiles.yaml"))
    red = np.full((18, 40, 3), (0, 0, 255), dtype=np.uint8)
    blue = np.full((18, 40, 3), (255, 0, 0), dtype=np.uint8)
    green = np.full((18, 40, 3), (0, 255, 0), dtype=np.uint8)

    assert reader.detect_bar_color_phase(red) == "red"
    assert reader.detect_bar_color_phase(blue) == "blue"
    assert reader.detect_bar_color_phase(green) == "green"
