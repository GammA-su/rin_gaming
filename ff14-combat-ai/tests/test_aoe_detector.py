"""Tests for AoE detection fallback and overlap heuristics."""

from __future__ import annotations

import cv2
import numpy as np

from src.perception.aoe_detector import AOEDetector


def test_detects_synthetic_orange_circle_as_circle() -> None:
    detector = AOEDetector(
        model_path="",
        config={"enable_yolo": False, "fallback_min_contour_area": 120.0},
    )

    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    cv2.circle(frame, (110, 110), 38, (0, 140, 255), -1)  # BGR orange

    detections = detector.detect(frame)

    assert any(item.shape == "circle" for item in detections)


def test_color_fallback_detects_orange_region() -> None:
    detector = AOEDetector(
        model_path="",
        config={"enable_yolo": False, "fallback_min_contour_area": 100.0},
    )

    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    cv2.rectangle(frame, (30, 80), (270, 120), (0, 140, 255), -1)

    detections = detector.detect(frame)

    assert len(detections) >= 1


def test_threatens_player_overlap_heuristic() -> None:
    detector = AOEDetector(model_path="", config={"enable_yolo": False})

    assert detector.threatens_player((10, 10, 60, 60), (20, 25)) is True
    assert detector.threatens_player((10, 10, 60, 60), (70, 70)) is False
