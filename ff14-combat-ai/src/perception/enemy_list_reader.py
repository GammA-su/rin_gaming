"""Enemy list perception for multi-target group content."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.models.game_state import EntityState


Rect = tuple[int, int, int, int]


class EnemyListReader:
    """Read engaged enemies list and derive targeting priorities."""

    def __init__(self, config: dict):
        """Config for enemy list ROI."""
        self.config = dict(config or {})
        self.enemy_list_roi = self._parse_rect(self.config.get("enemy_list_roi"))
        self.max_enemies = int(self.config.get("max_enemies", 8))
        self.row_height = int(self.config.get("row_height", 28))
        self.min_row_brightness = float(self.config.get("min_row_brightness", 8.0))

        self.name_roi = self._rect_with_default(self.config.get("name_roi"), (20, 2, 150, 14))
        self.hp_bar_roi = self._rect_with_default(self.config.get("hp_bar_roi"), (20, 18, 140, 8))
        self.enmity_roi = self._rect_with_default(self.config.get("enmity_roi"), (2, 2, 12, 12))
        self.marker_roi = self._rect_with_default(self.config.get("marker_roi"), (164, 2, 14, 14))

        self.enmity_threshold = float(self.config.get("enmity_threshold", 0.08))
        self.similar_hp_threshold = float(self.config.get("similar_hp_threshold", 0.08))
        self.add_keywords = {
            str(word).strip().lower()
            for word in self.config.get("add_keywords", ["add", "orb", "clone", "soldier", "crystal", "helper"])
        }

        self.name_reader = self.config.get("name_reader")
        self.marker_reader = self.config.get("marker_reader")
        self.marker_color_map = self._normalize_marker_map(
            self.config.get(
                "marker_color_map",
                {
                    1: [0, 0, 255],
                    2: [0, 255, 255],
                    3: [0, 255, 0],
                    4: [255, 0, 0],
                },
            )
        )

    def read_enemy_list(self, frame: np.ndarray) -> list[EntityState]:
        """Read enemy list rows and produce EntityState list."""
        if frame.size == 0:
            return []

        enemy_image = self._crop_enemy_area(frame)
        if enemy_image.size == 0:
            return []

        enemies: list[EntityState] = []
        for idx in range(max(0, self.max_enemies)):
            y1 = idx * self.row_height
            y2 = y1 + self.row_height
            if y1 >= enemy_image.shape[0]:
                break
            row = enemy_image[y1:min(y2, enemy_image.shape[0]), :]
            if row.size == 0:
                continue
            if float(np.mean(row)) < self.min_row_brightness:
                continue

            hp_pct = self._read_bar_pct(row, self.hp_bar_roi)
            name = self._read_name(row) or f"enemy_{idx+1}"
            has_aggro = self._detect_enmity(row)
            marker = self._detect_marker(row)
            is_add = self._is_add_name(name)

            enemies.append(
                EntityState(
                    name=name,
                    hp_pct=hp_pct,
                    casting=None,
                    cast_progress=0.0,
                    cast_remaining=0.0,
                    distance="ranged",
                    debuffs=[],
                    has_aggro=has_aggro,
                    target_marker=marker,
                    is_add=is_add,
                )
            )
        return enemies

    def suggest_target_priority(self, enemies: list[EntityState], player_role: str) -> int:
        """Return target index based on role and enemy list heuristics."""
        if not enemies:
            return -1

        role = str(player_role).strip().lower()

        if role in {"dps", "melee_dps", "ranged_dps", "caster_dps"}:
            add_indices = [idx for idx, enemy in enumerate(enemies) if enemy.is_add]
            if add_indices:
                return min(add_indices, key=lambda i: enemies[i].hp_pct)

        hp_values = [enemy.hp_pct for enemy in enemies]
        if hp_values and (max(hp_values) - min(hp_values)) <= self.similar_hp_threshold:
            marked = [
                (idx, int(enemy.target_marker))
                for idx, enemy in enumerate(enemies)
                if enemy.target_marker is not None
            ]
            if marked:
                marked.sort(key=lambda item: item[1])
                return marked[0][0]

        if role == "tank":
            stray = [idx for idx, enemy in enumerate(enemies) if not enemy.has_aggro]
            if stray:
                return stray[0]

        return min(range(len(enemies)), key=lambda idx: enemies[idx].hp_pct)

    def _crop_enemy_area(self, frame: np.ndarray) -> np.ndarray:
        if self.enemy_list_roi is None:
            return frame
        return self._crop(frame, self.enemy_list_roi)

    def _read_name(self, row: np.ndarray) -> str | None:
        name_roi = self._crop(row, self.name_roi)
        if name_roi.size == 0:
            return None
        if callable(self.name_reader):
            try:
                value = self.name_reader(name_roi)
                text = str(value).strip() if value is not None else ""
                return text or None
            except Exception:
                return None
        return None

    def _detect_enmity(self, row: np.ndarray) -> bool:
        roi = self._crop(row, self.enmity_roi)
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        red_mask_a = cv2.inRange(
            hsv,
            np.array([0, 90, 90], dtype=np.uint8),
            np.array([10, 255, 255], dtype=np.uint8),
        )
        red_mask_b = cv2.inRange(
            hsv,
            np.array([165, 90, 90], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        red_mask = cv2.bitwise_or(red_mask_a, red_mask_b)
        ratio = float(np.count_nonzero(red_mask)) / float(red_mask.size)
        return ratio >= self.enmity_threshold

    def _detect_marker(self, row: np.ndarray) -> int | None:
        marker_roi = self._crop(row, self.marker_roi)
        if marker_roi.size == 0:
            return None

        if callable(self.marker_reader):
            try:
                value = self.marker_reader(marker_roi)
                if value is None:
                    return None
                marker = int(value)
                return marker if 1 <= marker <= 8 else None
            except Exception:
                return None

        avg = np.mean(marker_roi.reshape(-1, 3), axis=0)
        best_marker = None
        best_dist = float("inf")
        for marker, bgr in self.marker_color_map.items():
            dist = float(np.linalg.norm(avg - bgr))
            if dist < best_dist:
                best_dist = dist
                best_marker = marker
        if best_marker is None:
            return None
        return int(best_marker) if best_dist <= 80.0 else None

    def _is_add_name(self, name: str) -> bool:
        lower = name.strip().lower()
        return any(keyword in lower for keyword in self.add_keywords if keyword)

    @staticmethod
    def _read_bar_pct(row: np.ndarray, rect: Rect) -> float:
        bar = EnemyListReader._crop(row, rect)
        if bar.size == 0:
            return 0.0
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        filled = (sat >= 45) & (val >= 45)
        h = filled.shape[0]
        y1 = int(h * 0.2)
        y2 = max(y1 + 1, int(h * 0.8))
        scan = filled[y1:y2, :]
        if scan.size == 0:
            return 0.0
        column_fill = np.mean(scan, axis=0)
        active = np.where(column_fill >= 0.25)[0]
        if active.size == 0:
            return 0.0
        return float((active[-1] + 1) / scan.shape[1])

    @staticmethod
    def _normalize_marker_map(value: Any) -> dict[int, np.ndarray]:
        if not isinstance(value, dict):
            return {}
        out: dict[int, np.ndarray] = {}
        for key, item in value.items():
            try:
                marker = int(key)
            except (TypeError, ValueError):
                continue
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue
            out[marker] = np.array([float(item[0]), float(item[1]), float(item[2])], dtype=np.float32)
        return out

    @staticmethod
    def _rect_with_default(value: Any, default: Rect) -> Rect:
        parsed = EnemyListReader._parse_rect(value)
        return parsed if parsed is not None else default

    @staticmethod
    def _parse_rect(value: Any) -> Rect | None:
        if isinstance(value, dict):
            keys = {"x", "y", "w", "h"}
            if keys.issubset(value.keys()):
                return int(value["x"]), int(value["y"]), int(value["w"]), int(value["h"])
            return None
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return int(value[0]), int(value[1]), int(value[2]), int(value[3])
        return None

    @staticmethod
    def _crop(image: np.ndarray, rect: Rect) -> np.ndarray:
        x, y, w, h = rect
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(image.shape[1], x1 + max(0, int(w)))
        y2 = min(image.shape[0], y1 + max(0, int(h)))
        if x1 >= x2 or y1 >= y2:
            channels = image.shape[2] if image.ndim == 3 else 1
            return np.empty((0, 0, channels), dtype=image.dtype)
        return image[y1:y2, x1:x2].copy()
