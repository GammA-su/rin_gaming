"""Party list perception for group-content awareness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.models.game_state import Buff, PartyMember


Rect = tuple[int, int, int, int]


class PartyReader:
    """Read party list rows and derive role/HP/debuff/aggro/death signals."""

    def __init__(self, config: dict):
        """Config for party list ROI and layout."""
        self.config = dict(config or {})
        self.party_list_roi = self._parse_rect(self.config.get("party_list_roi"))
        self.member_count = int(self.config.get("member_count", 8))
        self.row_height = int(self.config.get("row_height", 36))
        self.min_row_brightness = float(self.config.get("min_row_brightness", 10.0))

        self.role_icon_roi = self._rect_with_default(self.config.get("role_icon_roi"), (0, 0, 24, 24))
        self.hp_bar_roi = self._rect_with_default(self.config.get("hp_bar_roi"), (28, 4, 140, 10))
        self.mp_bar_roi = self._rect_with_default(self.config.get("mp_bar_roi"), (28, 18, 100, 8))
        self.aggro_roi = self._rect_with_default(self.config.get("aggro_roi"), (0, 0, 10, 10))
        self.debuff_roi = self._rect_with_default(self.config.get("debuff_roi"), (172, 4, 140, 24))
        self.name_roi = self._rect_with_default(self.config.get("name_roi"), (28, 0, 120, 16))

        self.aggro_threshold = float(self.config.get("aggro_threshold", 0.06))
        self.doom_threshold = float(self.config.get("doom_threshold", 0.04))
        self.debuff_threshold = float(self.config.get("debuff_threshold", 0.05))
        self.dead_sat_threshold = float(self.config.get("dead_sat_threshold", 35.0))
        self.dead_value_threshold = float(self.config.get("dead_value_threshold", 120.0))

        self.role_templates = self._load_role_templates(self.config.get("role_templates", {}))
        self.template_match_threshold = float(self.config.get("template_match_threshold", 0.72))

        self.name_reader = self.config.get("name_reader")
        self.ocr_reader = self.config.get("ocr_reader")

    def read_party_list(self, frame: np.ndarray) -> list[PartyMember]:
        """Read party list rows into PartyMember models."""
        if frame.size == 0:
            return []

        party_image = self._crop_party_area(frame)
        if party_image.size == 0:
            return []

        rows: list[PartyMember] = []
        for idx in range(max(0, self.member_count)):
            y1 = idx * self.row_height
            y2 = y1 + self.row_height
            if y1 >= party_image.shape[0]:
                break
            row = party_image[y1:min(y2, party_image.shape[0]), :]
            if row.size == 0:
                continue
            if float(np.mean(row)) < self.min_row_brightness:
                continue

            role = self._detect_role(row)
            hp_pct = self._read_bar_pct(row, self.hp_bar_roi)
            mp_pct = self._read_bar_pct(row, self.mp_bar_roi)
            has_aggro = self._detect_aggro(row)
            debuffs = self._detect_debuffs(row)
            is_dead = self._detect_dead(row, hp_pct)
            name = self._read_name(row)

            rows.append(
                PartyMember(
                    role=role,
                    hp_pct=hp_pct,
                    has_aggro=has_aggro,
                    name=name,
                    mp_pct=mp_pct,
                    is_dead=is_dead,
                    debuffs=debuffs,
                )
            )
        return rows

    def detect_party_emergency(self, party: list[PartyMember]) -> str | None:
        """Identify party-wide emergencies in fixed priority order."""
        if not party:
            return None

        if any(member.role == "tank" and member.is_dead for member in party):
            return "tank_dead"
        if any(member.role == "healer" and member.is_dead for member in party):
            return "healer_dead"
        if any(
            any(buff.name.strip().lower() == "doom" for buff in member.debuffs)
            for member in party
        ):
            return "doom_cleanse_needed"

        low_members = sum(1 for member in party if member.hp_pct < 0.5 and not member.is_dead)
        if low_members >= 2:
            return "party_low_hp"
        return None

    def _crop_party_area(self, frame: np.ndarray) -> np.ndarray:
        if self.party_list_roi is None:
            return frame
        return self._crop(frame, self.party_list_roi)

    def _read_name(self, row: np.ndarray) -> str | None:
        name_region = self._crop(row, self.name_roi)
        if name_region.size == 0:
            return None

        if callable(self.name_reader):
            try:
                value = self.name_reader(name_region)
                text = str(value).strip() if value is not None else ""
                return text or None
            except Exception:
                return None

        if self.ocr_reader is not None and hasattr(self.ocr_reader, "read_text"):
            try:
                value = self.ocr_reader.read_text(name_region, preprocess="light_on_dark")
                text = str(value).strip()
                return text or None
            except Exception:
                return None
        return None

    def _detect_role(self, row: np.ndarray) -> str:
        icon = self._crop(row, self.role_icon_roi)
        if icon.size == 0:
            return "dps"

        if self.role_templates:
            gray = cv2.cvtColor(self._normalize_icon(icon), cv2.COLOR_BGR2GRAY)
            best_role = "dps"
            best_score = -1.0
            for role, template in self.role_templates.items():
                score = float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)[0][0])
                if score > best_score:
                    best_score = score
                    best_role = role
            if best_score >= self.template_match_threshold:
                return best_role

        hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
        hue = float(np.mean(hsv[:, :, 0]))
        sat = float(np.mean(hsv[:, :, 1]))
        if sat < 25.0:
            return "dps"
        if 80 <= hue <= 130:
            return "tank"
        if 35 <= hue <= 85:
            return "healer"
        return "dps"

    def _detect_aggro(self, row: np.ndarray) -> bool:
        aggro_region = self._crop(row, self.aggro_roi)
        if aggro_region.size == 0:
            return False
        hsv = cv2.cvtColor(aggro_region, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(
            hsv,
            np.array([18, 80, 80], dtype=np.uint8),
            np.array([40, 255, 255], dtype=np.uint8),
        )
        ratio = float(np.count_nonzero(yellow_mask)) / float(yellow_mask.size)
        return ratio >= self.aggro_threshold

    def _detect_dead(self, row: np.ndarray, hp_pct: float) -> bool:
        hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
        sat_mean = float(np.mean(hsv[:, :, 1]))
        val_mean = float(np.mean(hsv[:, :, 2]))
        if hp_pct <= 0.01:
            return True
        return sat_mean <= self.dead_sat_threshold and val_mean <= self.dead_value_threshold

    def _detect_debuffs(self, row: np.ndarray) -> list[Buff]:
        debuff_region = self._crop(row, self.debuff_roi)
        if debuff_region.size == 0:
            return []
        hsv = cv2.cvtColor(debuff_region, cv2.COLOR_BGR2HSV)

        doom_mask = cv2.inRange(
            hsv,
            np.array([120, 60, 60], dtype=np.uint8),
            np.array([165, 255, 255], dtype=np.uint8),
        )
        doom_ratio = float(np.count_nonzero(doom_mask)) / float(doom_mask.size)
        if doom_ratio >= self.doom_threshold:
            return [Buff(name="doom", remaining=0.0, stacks=1)]

        debuff_mask = cv2.inRange(
            hsv,
            np.array([0, 50, 60], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        )
        debuff_ratio = float(np.count_nonzero(debuff_mask)) / float(debuff_mask.size)
        if debuff_ratio >= self.debuff_threshold:
            return [Buff(name="debuff", remaining=0.0, stacks=1)]
        return []

    @staticmethod
    def _read_bar_pct(row: np.ndarray, rect: Rect) -> float:
        bar = PartyReader._crop(row, rect)
        if bar.size == 0:
            return 0.0
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        filled = (sat >= 50) & (val >= 40)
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
    def _normalize_icon(icon: np.ndarray, size: int = 24) -> np.ndarray:
        if icon.shape[0] == size and icon.shape[1] == size:
            return icon
        return cv2.resize(icon, (size, size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _load_role_templates(source: Any) -> dict[str, np.ndarray]:
        if not isinstance(source, dict):
            return {}
        out: dict[str, np.ndarray] = {}
        for role_name, path_value in source.items():
            role = str(role_name).strip().lower()
            if role not in {"tank", "healer", "dps"}:
                continue
            path = Path(str(path_value))
            if not path.exists():
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            if image.shape[0] != 24 or image.shape[1] != 24:
                image = cv2.resize(image, (24, 24), interpolation=cv2.INTER_AREA)
            out[role] = image
        return out

    @staticmethod
    def _rect_with_default(value: Any, default: Rect) -> Rect:
        parsed = PartyReader._parse_rect(value)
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
