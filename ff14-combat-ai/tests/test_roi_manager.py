"""Tests for ROIManager loading, cropping, and hotbar slot extraction."""

from __future__ import annotations

import numpy as np
import yaml

from src.perception.roi_manager import ROIManager


def test_roi_extraction_and_dimensions(tmp_path) -> None:
    rois = {
        "settings": {
            "hotbar_slot_size": 10,
            "hotbar_slot_spacing": 1,
            "hotbar_slot_count": 12,
        },
        "player_hp_bar": {"x": 4, "y": 6, "w": 30, "h": 8},
        "hotbar_1": {"x": 20, "y": 20, "w": 131, "h": 10},
    }
    rois_path = tmp_path / "rois.yaml"
    with rois_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(rois, handle, sort_keys=False)

    manager = ROIManager(rois_path)
    frame = np.zeros((80, 180, 3), dtype=np.uint8)
    frame[6:14, 4:34] = 255

    hp_roi = manager.get_roi(frame, "player_hp_bar")
    assert hp_roi.shape == (8, 30, 3)
    assert int(hp_roi.mean()) == 255

    all_rois = manager.get_all_rois(frame)
    assert "player_hp_bar" in all_rois
    assert "hotbar_1" in all_rois

    slots = manager.get_hotbar_slots(frame, hotbar=1)
    assert len(slots) == 12
    assert all(slot.shape == (10, 10, 3) for slot in slots)
