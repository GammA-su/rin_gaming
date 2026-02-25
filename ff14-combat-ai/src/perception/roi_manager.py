"""Region-of-interest loader and crop utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


Rect = tuple[int, int, int, int]

REQUIRED_ROI_NAMES = [
    "player_hp_bar",
    "player_mp_bar",
    "player_job_gauge",
    "target_hp_bar",
    "target_cast_bar",
    "target_info",
    "focus_target_hp_bar",
    "focus_target_cast_bar",
    "party_list",
    "enemy_list",
    "hotbar_1",
    "hotbar_2",
    "hotbar_3",
    "buff_bar",
    "debuff_bar",
    "game_world",
]


class ROIManager:
    """Provide named ROI crops from frame data."""

    def __init__(self, roi_config_path: str | Path | Mapping[str, Any]) -> None:
        """Load ROI definitions from `config/rois.yaml` or a mapping."""
        self.source_path: Path | None = None

        if isinstance(roi_config_path, Mapping):
            raw = dict(roi_config_path)
        else:
            self.source_path = Path(roi_config_path)
            raw = self._load_yaml(self.source_path)

        if "rois" in raw and isinstance(raw["rois"], Mapping):
            roi_data = dict(raw["rois"])
            settings = dict(raw.get("settings", {}))
        else:
            roi_data = dict(raw)
            settings = dict(raw.get("settings", {})) if isinstance(raw.get("settings"), Mapping) else {}

        self._regions: dict[str, Rect] = self._parse_regions(roi_data)

        self.hotbar_slot_size = int(settings.get("hotbar_slot_size", raw.get("hotbar_slot_size", 40)))
        self.hotbar_slot_spacing = int(
            settings.get("hotbar_slot_spacing", raw.get("hotbar_slot_spacing", 2))
        )
        self.hotbar_slot_count = int(settings.get("hotbar_slot_count", raw.get("hotbar_slot_count", 12)))
        self.hotbar_slot_offset_x = int(
            settings.get("hotbar_slot_offset_x", raw.get("hotbar_slot_offset_x", 0))
        )
        self.hotbar_slot_offset_y = int(
            settings.get("hotbar_slot_offset_y", raw.get("hotbar_slot_offset_y", 0))
        )

    @property
    def region_names(self) -> list[str]:
        """Return configured ROI names in deterministic order."""
        return sorted(self._regions.keys())

    @property
    def regions(self) -> dict[str, Rect]:
        """Return a copy of all named ROI rectangles."""
        return dict(self._regions)

    def get_region(self, name: str) -> Rect | None:
        """Return an ROI rectangle as `(x, y, w, h)` if configured."""
        return self._regions.get(name)

    def get_roi(self, frame: np.ndarray, name: str) -> np.ndarray:
        """Crop and return a named ROI from `frame`."""
        rect = self.get_region(name)
        if rect is None:
            raise KeyError(f"ROI '{name}' is not defined")
        return self._crop(frame, rect)

    def get_all_rois(self, frame: np.ndarray) -> dict[str, np.ndarray]:
        """Return all configured ROI crops."""
        return {name: self._crop(frame, rect) for name, rect in self._regions.items()}

    def get_hotbar_slots(self, frame: np.ndarray, hotbar: int = 1) -> list[np.ndarray]:
        """Return 12 slot crops for `hotbar_n`, based on slot size and spacing."""
        slots: list[np.ndarray] = []
        for rect in self.get_hotbar_slot_regions(hotbar):
            slots.append(self._crop(frame, rect))
        return slots

    def get_hotbar_slot_regions(self, hotbar: int = 1) -> list[Rect]:
        """Return per-slot rectangles for a hotbar ROI."""
        hotbar_rect = self.get_region(f"hotbar_{int(hotbar)}")
        if hotbar_rect is None:
            return []

        x, y, w, h = hotbar_rect
        slot_count = max(1, self.hotbar_slot_count)
        slot_spacing = max(0, self.hotbar_slot_spacing)
        slot_size = max(1, self.hotbar_slot_size)

        available_width = max(1, w - (slot_count - 1) * slot_spacing)
        if slot_size * slot_count > available_width:
            slot_size = max(1, available_width // slot_count)

        y_top = y + self.hotbar_slot_offset_y
        if self.hotbar_slot_offset_y == 0:
            y_top = y + max(0, (h - slot_size) // 2)
        x_left_start = x + self.hotbar_slot_offset_x

        regions: list[Rect] = []
        for index in range(slot_count):
            left = x_left_start + index * (slot_size + slot_spacing)
            regions.append((int(left), int(y_top), int(slot_size), int(slot_size)))
        return regions

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if isinstance(data, Mapping):
            return dict(data)
        return {}

    @staticmethod
    def _parse_regions(raw: Mapping[str, Any]) -> dict[str, Rect]:
        regions: dict[str, Rect] = {}
        for name, value in raw.items():
            if str(name) == "settings":
                continue
            parsed = ROIManager._parse_rect(value)
            if parsed is not None:
                regions[str(name)] = parsed
        return regions

    @staticmethod
    def _parse_rect(value: Any) -> Rect | None:
        if isinstance(value, Mapping):
            keys = {"x", "y", "w", "h"}
            if keys.issubset(value.keys()):
                return int(value["x"]), int(value["y"]), int(value["w"]), int(value["h"])
            return None
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return int(value[0]), int(value[1]), int(value[2]), int(value[3])
        return None

    @staticmethod
    def _crop(frame: np.ndarray, rect: Rect) -> np.ndarray:
        x, y, w, h = rect
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(frame.shape[1], x1 + max(0, int(w)))
        y2 = min(frame.shape[0], y1 + max(0, int(h)))
        if x1 >= x2 or y1 >= y2:
            channels = frame.shape[2] if frame.ndim == 3 else 1
            return np.empty((0, 0, channels), dtype=frame.dtype)
        return frame[y1:y2, x1:x2].copy()
