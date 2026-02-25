"""Tests for screen capture buffer behavior and ROI cropping."""

from __future__ import annotations

import numpy as np

from src.capture.screen import ScreenCapture


def test_get_frame_returns_latest_synthetic_frame() -> None:
    capture = ScreenCapture(config={"target_fps": 15, "monitor_index": 1})
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :, 0] = 123

    capture._push_frame(frame, timestamp=42.0)  # noqa: SLF001 - intentional white-box test
    latest, timestamp = capture.get_frame()

    assert latest.shape == (48, 64, 3)
    assert timestamp == 42.0
    assert int(latest[0, 0, 0]) == 123


def test_capture_crop_dimensions_from_synthetic_frame() -> None:
    capture = ScreenCapture(
        config={
            "target_fps": 15,
            "monitor_index": 1,
            "crop": {"x": 10, "y": 20, "w": 30, "h": 15},
        }
    )
    frame = np.zeros((80, 120, 3), dtype=np.uint8)

    cropped = capture._apply_capture_crop(frame)  # noqa: SLF001 - intentional white-box test

    assert cropped.shape == (15, 30, 3)


def test_get_roi_crops_expected_region() -> None:
    capture = ScreenCapture(
        config={
            "target_fps": 15,
            "monitor_index": 1,
            "rois": {
                "player_hp_bar": {"x": 5, "y": 4, "w": 10, "h": 6},
            },
        }
    )

    frame = np.zeros((24, 24, 3), dtype=np.uint8)
    frame[4:10, 5:15] = 255

    roi = capture.get_roi(frame, "player_hp_bar")

    assert roi.shape == (6, 10, 3)
    assert int(roi.mean()) == 255
