"""Read FF14 horizontal bars using HSV color masking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


HSVRange = tuple[tuple[int, int, int], tuple[int, int, int]]


DEFAULT_COLOR_PROFILES: dict[str, dict[str, list[int]]] = {
    "player_hp": {
        "filled_hsv_low": [35, 100, 100],
        "filled_hsv_high": [85, 255, 255],
    },
    "player_mp": {
        "filled_hsv_low": [140, 80, 100],
        "filled_hsv_high": [170, 255, 255],
    },
    "target_hp": {
        "filled_hsv_low": [0, 100, 100],
        "filled_hsv_high": [90, 255, 255],
    },
    "segmented": {
        "filled_hsv_low": [0, 60, 80],
        "filled_hsv_high": [179, 255, 255],
    },
}


def load_color_profiles(path: str | Path) -> dict[str, dict[str, list[int]]]:
    """Load bar color profiles from a YAML file."""
    profile_path = Path(path)
    if not profile_path.exists():
        return {}
    with profile_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        return {}

    parsed: dict[str, dict[str, list[int]]] = {}
    for bar_name, profile in data.items():
        if not isinstance(profile, dict):
            continue
        low = profile.get("filled_hsv_low")
        high = profile.get("filled_hsv_high")
        if not _looks_like_hsv_triplet(low) or not _looks_like_hsv_triplet(high):
            continue
        parsed[str(bar_name)] = {
            "filled_hsv_low": [int(low[0]), int(low[1]), int(low[2])],
            "filled_hsv_high": [int(high[0]), int(high[1]), int(high[2])],
        }
    return parsed


class BarReader:
    """Reads horizontal percentage bars, segmented gauges, and dominant bar color."""

    def __init__(self, color_profiles: dict[str, Any]) -> None:
        """`color_profiles` maps bar names to HSV ranges for filled/empty regions."""
        self.roi_manager = None
        if color_profiles is None:
            color_profiles = {}
        elif not isinstance(color_profiles, dict):
            # Legacy compatibility: existing scaffold passes ROIManager as arg0.
            self.roi_manager = color_profiles
            color_profiles = {}

        self.color_profiles: dict[str, dict[str, list[int]]] = {
            key: dict(value) for key, value in DEFAULT_COLOR_PROFILES.items()
        }
        for name, profile in color_profiles.items():
            if isinstance(profile, dict):
                self.color_profiles[str(name)] = dict(profile)

        self.confidence_threshold: float = float(color_profiles.get("confidence_threshold", 0.35))
        self.calibration_mode: bool = bool(color_profiles.get("calibration_mode", False))
        self.calibration_window_name: str = str(
            color_profiles.get("calibration_window_name", "BarReader Mask")
        )
        self.last_confidence: float = 0.0
        self.last_is_confident: bool = False
        self.last_confidence_by_bar: dict[str, float] = {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BarReader":
        """Construct a reader from `config/color_profiles.yaml`."""
        return cls(load_color_profiles(path))

    def read_bar(self, roi_image: np.ndarray, bar_type: str) -> float:
        """Return a 0.0-1.0 estimate using horizontal scanlines in the center region."""
        percentage, confidence, mask = self._read_bar_with_confidence(roi_image, bar_type)
        self.last_confidence = confidence
        self.last_is_confident = confidence >= self.confidence_threshold
        self.last_confidence_by_bar[bar_type] = confidence

        if self.calibration_mode:
            self._show_mask_debug(roi_image, mask, title=f"{bar_type} p={percentage:.2f} c={confidence:.2f}")

        return float(np.clip(percentage, 0.0, 1.0))

    def read_bar_segmented(self, roi_image: np.ndarray, segments: int) -> list[bool]:
        """Return filled/not-filled state for each horizontal segment."""
        if segments <= 0 or roi_image.size == 0:
            return []

        hsv = cv2.cvtColor(roi_image, cv2.COLOR_BGR2HSV)
        mask = self._filled_mask(hsv, "segmented")

        h, w = mask.shape[:2]
        y1 = int(h * 0.2)
        y2 = max(y1 + 1, int(h * 0.8))
        center_mask = mask[y1:y2, :]

        segment_width = max(w / float(segments), 1.0)
        result: list[bool] = []
        for index in range(segments):
            start = int(index * segment_width)
            end = int((index + 1) * segment_width)
            if end <= start:
                end = min(start + 1, w)
            chunk = center_mask[:, start:end]
            if chunk.size == 0:
                result.append(False)
                continue
            fill_ratio = float(np.count_nonzero(chunk)) / float(chunk.size)
            result.append(fill_ratio >= 0.20)
        return result

    def detect_bar_color_phase(self, roi_image: np.ndarray) -> str:
        """Return dominant phase color among green/yellow/red/blue/magenta."""
        if roi_image.size == 0:
            return "unknown"

        hsv = cv2.cvtColor(roi_image, cv2.COLOR_BGR2HSV)
        phase_ranges: dict[str, list[HSVRange]] = {
            "green": [((35, 80, 80), (85, 255, 255))],
            "yellow": [((20, 80, 80), (35, 255, 255))],
            "red": [((0, 80, 80), (10, 255, 255)), ((170, 80, 80), (179, 255, 255))],
            "blue": [((95, 80, 80), (130, 255, 255))],
            "magenta": [((131, 80, 80), (169, 255, 255))],
        }

        best_phase = "unknown"
        best_ratio = 0.0
        total_pixels = float(hsv.shape[0] * hsv.shape[1])
        for phase, ranges in phase_ranges.items():
            phase_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for low, high in ranges:
                phase_mask = cv2.bitwise_or(
                    phase_mask,
                    cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8)),
                )
            ratio = float(np.count_nonzero(phase_mask)) / total_pixels
            if ratio > best_ratio:
                best_ratio = ratio
                best_phase = phase

        if best_ratio < 0.05:
            return "unknown"
        return best_phase

    def extract(self, frame: np.ndarray) -> dict[str, float | None]:
        """Backward-compatible helper that reads player HP/MP if ROIs are configured."""
        if frame.size == 0 or self.roi_manager is None:
            return {"hp_percent": None, "mp_percent": None}

        hp_roi = self._crop_named_roi(frame, "hp_bar")
        if hp_roi is None:
            hp_roi = self._crop_named_roi(frame, "player_hp_bar")
        mp_roi = self._crop_named_roi(frame, "mp_bar")
        if mp_roi is None:
            mp_roi = self._crop_named_roi(frame, "player_mp_bar")

        hp_percent = self.read_bar(hp_roi, "player_hp") if hp_roi is not None else None
        mp_percent = self.read_bar(mp_roi, "player_mp") if mp_roi is not None else None
        return {"hp_percent": hp_percent, "mp_percent": mp_percent}

    def _read_bar_with_confidence(
        self, roi_image: np.ndarray, bar_type: str
    ) -> tuple[float, float, np.ndarray]:
        if roi_image.size == 0:
            return 0.0, 0.0, np.empty((0, 0), dtype=np.uint8)

        hsv = cv2.cvtColor(roi_image, cv2.COLOR_BGR2HSV)
        mask = self._filled_mask(hsv, bar_type)
        if mask.size == 0:
            return 0.0, 0.0, mask

        h, w = mask.shape[:2]
        y1 = int(h * 0.2)
        y2 = max(y1 + 1, int(h * 0.8))
        center = mask[y1:y2, :]

        column_strength = center.mean(axis=0) / 255.0
        if column_strength.size == 0:
            return 0.0, 0.0, mask

        kernel_width = max(3, min(11, (column_strength.size // 10) | 1))
        kernel = np.ones(kernel_width, dtype=np.float32) / float(kernel_width)
        smoothed = np.convolve(column_strength, kernel, mode="same")

        threshold = float(self.color_profiles.get(bar_type, {}).get("column_threshold", 0.35))
        filled_columns = smoothed >= threshold
        percentage = self._estimate_transition_percentage(filled_columns, smoothed)

        signal_span = float(np.clip(smoothed.max() - smoothed.min(), 0.0, 1.0))
        run_quality = self._longest_run_ratio(filled_columns)
        consistency = 1.0 - float(np.std(smoothed))
        confidence = float(np.clip((0.5 * signal_span) + (0.3 * run_quality) + (0.2 * consistency), 0.0, 1.0))

        return percentage, confidence, mask

    def _filled_mask(self, hsv_image: np.ndarray, bar_type: str) -> np.ndarray:
        profile = self.color_profiles.get(bar_type) or self.color_profiles.get("segmented", {})
        low = profile.get("filled_hsv_low")
        high = profile.get("filled_hsv_high")
        if not _looks_like_hsv_triplet(low) or not _looks_like_hsv_triplet(high):
            # Generic fallback for colorful non-background pixels.
            sat_mask = cv2.inRange(hsv_image[:, :, 1], 60, 255)
            val_mask = cv2.inRange(hsv_image[:, :, 2], 80, 255)
            return cv2.bitwise_and(sat_mask, val_mask)

        return cv2.inRange(
            hsv_image,
            np.array(low, dtype=np.uint8),
            np.array(high, dtype=np.uint8),
        )

    @staticmethod
    def _estimate_transition_percentage(filled_columns: np.ndarray, smoothed: np.ndarray) -> float:
        if filled_columns.size == 0:
            return 0.0

        idx = np.where(filled_columns)[0]
        if idx.size == 0:
            return 0.0

        start = int(idx[0])
        end = start
        gap = 0
        max_gap = 2
        for col in range(start, filled_columns.size):
            if filled_columns[col]:
                end = col
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break

        # Blend contiguous-transition and average-fill estimators for stability.
        transition_pct = float(end + 1) / float(filled_columns.size)
        average_pct = float(np.mean(smoothed))
        return float(np.clip((0.75 * transition_pct) + (0.25 * average_pct), 0.0, 1.0))

    @staticmethod
    def _longest_run_ratio(filled_columns: np.ndarray) -> float:
        total_filled = int(np.count_nonzero(filled_columns))
        if total_filled <= 0:
            return 0.0

        best = 0
        current = 0
        for value in filled_columns:
            if value:
                current += 1
                if current > best:
                    best = current
            else:
                current = 0
        return float(best) / float(total_filled)

    def _crop_named_roi(self, frame: np.ndarray, roi_name: str) -> np.ndarray | None:
        get_region = getattr(self.roi_manager, "get_region", None)
        if not callable(get_region):
            return None

        region = get_region(roi_name)
        if region is None:
            return None
        x, y, w, h = region
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(frame.shape[1], x1 + max(0, int(w)))
        y2 = min(frame.shape[0], y1 + max(0, int(h)))
        if x1 >= x2 or y1 >= y2:
            return None
        return frame[y1:y2, x1:x2]

    def _show_mask_debug(self, roi_image: np.ndarray, mask: np.ndarray, title: str) -> None:
        if roi_image.size == 0 or mask.size == 0:
            return
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        panel = np.hstack([roi_image, mask_bgr])
        cv2.imshow(self.calibration_window_name, panel)
        if hasattr(cv2, "displayOverlay"):
            cv2.displayOverlay(self.calibration_window_name, title, 300)
        cv2.waitKey(1)


def _looks_like_hsv_triplet(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    return all(isinstance(item, (int, float)) for item in value)
