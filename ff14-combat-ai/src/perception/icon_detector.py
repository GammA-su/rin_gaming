"""Hotbar icon detection with template matching and pixel heuristics."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


Rect = tuple[int, int, int, int]


class IconDetector:
    """Detect ability readiness, cooldown, and procs from hotbar slot icons."""

    def __init__(self, template_dir: str | Path | Any, config: dict[str, Any] | None = None) -> None:
        """Load icon templates and configure slot/cooldown detection heuristics."""
        self.roi_manager = None

        # Backward compatibility: existing scaffold passes ROIManager first.
        if config is None and not isinstance(template_dir, (str, Path)):
            self.roi_manager = template_dir
            config = {}
            template_dir = Path(__file__).resolve().parents[2] / "training" / "templates"

        self.config = dict(config or {})
        self.template_dir = Path(template_dir)

        self.template_size = int(self.config.get("template_size", 40))
        self.match_threshold = float(self.config.get("match_threshold", 0.75))
        self.proc_border_px = int(self.config.get("proc_border_px", 4))
        self.proc_brightness_threshold = float(self.config.get("proc_brightness_threshold", 0.82))
        self.cooldown_brightness_threshold = float(self.config.get("cooldown_brightness_threshold", 0.52))
        self.cooldown_dark_min = float(self.config.get("cooldown_dark_min", 0.12))
        self.cooldown_max_seconds = float(self.config.get("cooldown_max_seconds", 30.0))
        self.slot_count = int(self.config.get("slot_count", 12))
        self.slot_spacing = int(self.config.get("slot_spacing", 2))
        self.slot_size = int(self.config.get("slot_size", 40))
        self.job = str(self.config.get("job", "default"))

        self.hotbar_rois = self._parse_hotbar_rois(self.config.get("hotbar_rois", {}))

        # Optional OCR hook for cooldown numbers: callable(np.ndarray) -> str | None
        self.cooldown_ocr_fn = self.config.get("cooldown_ocr_fn")

        self.templates: dict[str, np.ndarray] = {}
        self._load_templates()

    def detect_slot_state(self, slot_roi: np.ndarray) -> dict[str, Any]:
        """Analyze one hotbar slot and return usability/cooldown/proc fields."""
        if slot_roi.size == 0:
            return {
                "ready": False,
                "on_cooldown": False,
                "cooldown_pct": 0.0,
                "is_proc": False,
                "matched_ability": "unknown",
                "match_confidence": 0.0,
            }

        normalized = self._normalize_slot(slot_roi)
        matched_ability, match_confidence = self._match_template(normalized)
        brightness = self._mean_brightness(normalized)
        is_proc = self._detect_proc_border(normalized)

        cooldown_number_visible = self._detect_cooldown_number_overlay(normalized)
        on_cooldown = (brightness < self.cooldown_brightness_threshold) or cooldown_number_visible

        if on_cooldown:
            cooldown_pct = float(
                np.clip(
                    (brightness - self.cooldown_dark_min)
                    / max(self.cooldown_brightness_threshold - self.cooldown_dark_min, 1e-6),
                    0.0,
                    1.0,
                )
            )
        else:
            cooldown_pct = 1.0

        ready = bool((not on_cooldown) and ((match_confidence >= self.match_threshold) or is_proc))

        return {
            "ready": ready,
            "on_cooldown": bool(on_cooldown),
            "cooldown_pct": cooldown_pct,
            "is_proc": bool(is_proc),
            "matched_ability": matched_ability,
            "match_confidence": float(match_confidence),
        }

    def detect_all_slots(self, frame: np.ndarray, hotbar_rois: dict[str, Any]) -> list[dict[str, Any]]:
        """Process all provided slot ROIs and return per-slot icon states."""
        states: list[dict[str, Any]] = []
        for index, slot_name in enumerate(self._sorted_slot_names(hotbar_rois), start=1):
            rect = self._parse_rect(hotbar_rois[slot_name])
            if rect is None:
                continue
            slot_roi = self._crop(frame, rect)
            slot_state = self.detect_slot_state(slot_roi)
            slot_state["slot_name"] = slot_name
            slot_state["slot_index"] = index
            states.append(slot_state)
        return states

    def capture_template(self, slot_roi: np.ndarray, ability_name: str) -> Path:
        """Save a template image for `ability_name` into training/templates/{job}/."""
        if slot_roi.size == 0:
            raise ValueError("Cannot capture template from empty ROI")
        if not ability_name.strip():
            raise ValueError("ability_name must be non-empty")

        normalized = self._normalize_slot(slot_roi)
        safe_name = self._sanitize_name(ability_name)

        target_dir = self.template_dir / self.job
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{safe_name}.png"
        if not cv2.imwrite(str(target_path), normalized):
            raise RuntimeError(f"Failed to write template image: {target_path}")

        self.templates[safe_name] = self._preprocess_for_matching(normalized)
        return target_path

    def detect(self, frame: np.ndarray) -> dict[str, float]:
        """Backward-compatible helper returning cooldown-seconds by ability name."""
        rois = self.hotbar_rois
        if not rois:
            rois = self._fallback_hotbar_rois(frame)
        if not rois:
            return {}

        results: dict[str, float] = {}
        used_keys: set[str] = set()
        for slot_state in self.detect_all_slots(frame, rois):
            ability_name = str(slot_state.get("matched_ability", "unknown"))
            if ability_name == "unknown":
                base_key = str(slot_state.get("slot_name", f"slot_{slot_state.get('slot_index', 0)}"))
            else:
                base_key = ability_name

            key = base_key
            suffix = 2
            while key in used_keys:
                key = f"{base_key}_{suffix}"
                suffix += 1
            used_keys.add(key)

            if bool(slot_state.get("ready", False)):
                results[key] = 0.0
            else:
                cooldown_pct = float(slot_state.get("cooldown_pct", 0.0))
                remaining = max(0.0, (1.0 - cooldown_pct) * self.cooldown_max_seconds)
                results[key] = round(remaining, 2)
        return results

    def _load_templates(self) -> None:
        self.templates.clear()
        if not self.template_dir.exists():
            return

        for path in sorted(self.template_dir.rglob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            key = self._template_key_for_path(path)
            self.templates[key] = self._preprocess_for_matching(self._normalize_slot(image))

    def _template_key_for_path(self, path: Path) -> str:
        stem = self._sanitize_name(path.stem)
        if stem not in self.templates:
            return stem

        parent = self._sanitize_name(path.parent.name)
        composite = f"{parent}_{stem}" if parent else stem
        if composite not in self.templates:
            return composite

        suffix = 2
        key = composite
        while key in self.templates:
            key = f"{composite}_{suffix}"
            suffix += 1
        return key

    def _match_template(self, slot_roi: np.ndarray) -> tuple[str, float]:
        if not self.templates:
            return "unknown", 0.0

        query = self._preprocess_for_matching(slot_roi)
        best_name = "unknown"
        best_score = -1.0
        for ability_name, template in self.templates.items():
            score = float(cv2.matchTemplate(query, template, cv2.TM_CCOEFF_NORMED)[0][0])
            if score > best_score:
                best_score = score
                best_name = ability_name

        if best_score < self.match_threshold:
            return "unknown", max(0.0, best_score)
        return best_name, best_score

    def _preprocess_for_matching(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        masked = gray.copy()
        neutral_value = int(np.median(masked))

        center_w = int(w * 0.4)
        center_h = int(h * 0.4)
        x1 = (w - center_w) // 2
        y1 = (h - center_h) // 2
        x2 = x1 + center_w
        y2 = y1 + center_h

        border = max(1, int(min(h, w) * 0.075))
        masked[0:border, :] = neutral_value
        masked[h - border : h, :] = neutral_value
        masked[:, 0:border] = neutral_value
        masked[:, w - border : w] = neutral_value
        masked[y1:y2, x1:x2] = neutral_value
        return masked

    def _detect_proc_border(self, image: np.ndarray) -> bool:
        h, w = image.shape[:2]
        border_px = max(1, min(self.proc_border_px, min(h, w) // 4))

        top = image[0:border_px, :, :]
        bottom = image[h - border_px : h, :, :]
        left = image[border_px : h - border_px, 0:border_px, :]
        right = image[border_px : h - border_px, w - border_px : w, :]

        if top.size == 0 or bottom.size == 0:
            return False
        border_pixels = np.concatenate([top.reshape(-1, 3), bottom.reshape(-1, 3), left.reshape(-1, 3), right.reshape(-1, 3)], axis=0)
        brightness = float(np.mean(np.max(border_pixels, axis=1))) / 255.0
        return brightness >= self.proc_brightness_threshold

    def _detect_cooldown_number_overlay(self, image: np.ndarray) -> bool:
        h, w = image.shape[:2]
        y1 = int(h * 0.55)
        y2 = int(h * 0.88)
        x1 = int(w * 0.30)
        x2 = int(w * 0.70)
        number_roi = image[y1:y2, x1:x2]
        if number_roi.size == 0:
            return False

        if callable(self.cooldown_ocr_fn):
            text = self.cooldown_ocr_fn(number_roi)
            if isinstance(text, str) and text.strip():
                return True

        hsv = cv2.cvtColor(number_roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 170], dtype=np.uint8),
            np.array([179, 60, 255], dtype=np.uint8),
        )
        white_ratio = float(np.count_nonzero(white_mask)) / float(white_mask.size)
        return white_ratio >= 0.12

    @staticmethod
    def _mean_brightness(image: np.ndarray) -> float:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return float(np.mean(hsv[:, :, 2])) / 255.0

    def _normalize_slot(self, slot_roi: np.ndarray) -> np.ndarray:
        if slot_roi.shape[0] == self.template_size and slot_roi.shape[1] == self.template_size:
            return slot_roi.copy()
        return cv2.resize(
            slot_roi,
            (self.template_size, self.template_size),
            interpolation=cv2.INTER_AREA,
        )

    def _fallback_hotbar_rois(self, frame: np.ndarray) -> dict[str, Rect]:
        if self.roi_manager is None:
            return {}

        get_region = getattr(self.roi_manager, "get_region", None)
        if not callable(get_region):
            return {}

        hotbar = get_region("hotbar_area")
        if hotbar is None:
            return {}

        x, y, w, h = hotbar
        slot_size = min(self.slot_size, max(1, h))
        spacing = self.slot_spacing
        available = max(1, w - (self.slot_count - 1) * spacing)
        if self.slot_count > 0 and slot_size * self.slot_count > available:
            slot_size = max(1, available // self.slot_count)

        y_top = y + max(0, (h - slot_size) // 2)
        rois: dict[str, Rect] = {}
        for index in range(self.slot_count):
            x_left = x + index * (slot_size + spacing)
            if x_left + slot_size > frame.shape[1]:
                break
            rois[f"slot_{index + 1}"] = (x_left, y_top, slot_size, slot_size)
        return rois

    def _parse_hotbar_rois(self, value: Any) -> dict[str, Rect]:
        if not isinstance(value, dict):
            return {}
        parsed: dict[str, Rect] = {}
        for key, rect in value.items():
            parsed_rect = self._parse_rect(rect)
            if parsed_rect is not None:
                parsed[str(key)] = parsed_rect
        return parsed

    @staticmethod
    def _sorted_slot_names(hotbar_rois: dict[str, Any]) -> list[str]:
        def sort_key(name: str) -> tuple[int, str]:
            match = re.search(r"(\d+)$", name)
            if match:
                return int(match.group(1)), name
            return 10_000, name

        return sorted(hotbar_rois.keys(), key=sort_key)

    @staticmethod
    def _parse_rect(value: Any) -> Rect | None:
        if isinstance(value, dict):
            if {"x", "y", "w", "h"}.issubset(value.keys()):
                return (int(value["x"]), int(value["y"]), int(value["w"]), int(value["h"]))
            return None
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return int(value[0]), int(value[1]), int(value[2]), int(value[3])
        return None

    @staticmethod
    def _crop(frame: np.ndarray, rect: Rect) -> np.ndarray:
        x, y, w, h = rect
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame.shape[1], x1 + max(0, w))
        y2 = min(frame.shape[0], y1 + max(0, h))
        if x1 >= x2 or y1 >= y2:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _sanitize_name(name: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_\\-]+", "_", name.strip().lower())
        safe = safe.strip("_")
        return safe or "unknown"
