"""OCR utilities for FF14 cast bars, buff timers, and cooldown numbers."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
import difflib
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class _PreprocessConfig:
    threshold: int = 140
    scale_factor: float = 2.0
    morph_kernel: int = 2


class _OCREngineBase:
    """Small engine abstraction for easyocr/paddleocr/fallback backends."""

    def read_text(self, image: np.ndarray, allowlist: str | None = None) -> str:
        raise NotImplementedError


class _EasyOCREngine(_OCREngineBase):
    def __init__(self, lang: str, gpu: bool) -> None:
        import easyocr  # type: ignore

        self.reader = easyocr.Reader([lang], gpu=gpu)

    def read_text(self, image: np.ndarray, allowlist: str | None = None) -> str:
        kwargs: dict[str, Any] = {"detail": 0, "paragraph": False}
        if allowlist:
            kwargs["allowlist"] = allowlist
        result = self.reader.readtext(image, **kwargs)
        if not result:
            return ""
        return " ".join(str(part) for part in result if str(part).strip())


class _PaddleOCREngine(_OCREngineBase):
    def __init__(self, lang: str, gpu: bool) -> None:
        from paddleocr import PaddleOCR  # type: ignore

        self.reader = PaddleOCR(
            use_angle_cls=False,
            lang=lang,
            use_gpu=gpu,
            show_log=False,
        )

    def read_text(self, image: np.ndarray, allowlist: str | None = None) -> str:
        # PaddleOCR does not expose a simple per-call allowlist in this API path.
        _ = allowlist
        try:
            result = self.reader.ocr(image, det=False, cls=False)
        except TypeError:
            result = self.reader.ocr(image, cls=False)
        if not result:
            return ""

        tokens: list[str] = []
        first = result[0] if isinstance(result, list) else result
        if isinstance(first, list):
            for row in first:
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    text_info = row[1]
                    if isinstance(text_info, (list, tuple)) and text_info:
                        text = str(text_info[0]).strip()
                        if text:
                            tokens.append(text)
        return " ".join(tokens)


class _TemplateOCREngine(_OCREngineBase):
    """Fallback OCR engine using glyph template matching for synthetic/small text."""

    def __init__(self) -> None:
        self.template_size = 24
        self.templates = self._build_templates()

    def read_text(self, image: np.ndarray, allowlist: str | None = None) -> str:
        binary = self._ensure_binary(image)
        boxes = self._extract_glyph_boxes(binary)
        if not boxes:
            return ""

        if allowlist:
            candidates = {char: self.templates[char] for char in allowlist if char in self.templates}
        else:
            candidates = self.templates
        if not candidates:
            return ""

        widths = [w for _, _, w, _ in boxes]
        median_w = float(np.median(widths)) if widths else 0.0

        output: list[str] = []
        prev_right: int | None = None
        for x, y, w, h in boxes:
            if prev_right is not None and median_w > 0:
                if (x - prev_right) > (median_w * 1.2):
                    output.append(" ")

            patch = binary[y : y + h, x : x + w]
            glyph = cv2.resize(patch, (self.template_size, self.template_size), interpolation=cv2.INTER_AREA)

            best_char = ""
            best_score = -1.0
            for char, template in candidates.items():
                score = float(cv2.matchTemplate(glyph, template, cv2.TM_CCOEFF_NORMED)[0][0])
                if score > best_score:
                    best_score = score
                    best_char = char

            if best_score >= 0.15 and best_char:
                output.append(best_char)
            prev_right = x + w

        text = "".join(output)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _build_templates(self) -> dict[str, np.ndarray]:
        templates: dict[str, np.ndarray] = {}
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-:/%"
        for char in chars:
            canvas = np.zeros((64, 64), dtype=np.uint8)
            cv2.putText(
                canvas,
                char,
                (6, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                255,
                2,
                cv2.LINE_AA,
            )
            _, binary = cv2.threshold(canvas, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            ys, xs = np.where(binary > 0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            crop = binary[y1 : y2 + 1, x1 : x2 + 1]
            templates[char] = cv2.resize(
                crop,
                (self.template_size, self.template_size),
                interpolation=cv2.INTER_AREA,
            )
        return templates

    @staticmethod
    def _ensure_binary(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        white_ratio = float(np.count_nonzero(binary)) / float(binary.size)
        if white_ratio > 0.60:
            binary = cv2.bitwise_not(binary)
        return binary

    @staticmethod
    def _extract_glyph_boxes(binary: np.ndarray) -> list[tuple[int, int, int, int]]:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < 16 or h < 4:
                continue
            boxes.append((x, y, w, h))
        boxes.sort(key=lambda row: row[0])
        return boxes


class OCRReader:
    """Extract FF14 text fields from configured ROI images."""

    def __init__(self, config: dict[str, Any] | Any) -> None:
        """Initialize OCR engine and preprocessing settings."""
        self.roi_manager = None
        if not isinstance(config, dict):
            # Backward compatibility with scaffold callsites passing ROIManager.
            self.roi_manager = config
            config = {}

        self.config = dict(config)
        self.engine_name = str(self.config.get("engine", "easyocr")).lower()
        self.lang = str(self.config.get("lang", "en"))
        self.gpu = bool(self.config.get("gpu", False))
        preprocessing = dict(self.config.get("preprocessing", {}))
        self.pre_cfg = _PreprocessConfig(
            threshold=int(preprocessing.get("threshold", 140)),
            scale_factor=float(preprocessing.get("scale_factor", 2.0)),
            morph_kernel=int(preprocessing.get("morph_kernel", 2)),
        )
        self.buff_slot_width = int(self.config.get("buff_slot_width", 32))
        self.known_terms: list[str] = list(
            self.config.get(
                "known_terms",
                [
                    "Fire IV",
                    "Blizzard IV",
                    "Paradox",
                    "Xenoglossy",
                    "Despair",
                ],
            )
        )
        self.last_latency_ms: float = 0.0

        self._engine = self._create_engine(self.engine_name)

    def read_text(self, roi_image: np.ndarray, preprocess: str = "default") -> str:
        """Extract text from an ROI using mode-specific preprocessing."""
        start = time.perf_counter()
        if roi_image.size == 0:
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0
            return ""

        processed = self.preprocess_image(roi_image, mode=preprocess)
        if processed.size == 0:
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0
            return ""

        allowlist = "0123456789." if preprocess == "number_only" else None
        text = self._engine.read_text(processed, allowlist=allowlist)
        if preprocess in ("light_on_dark", "dark_on_light") and len(self._alnum_lower(text)) < 2:
            fallback_processed = self.preprocess_image(roi_image, mode="default")
            fallback_text = self._engine.read_text(fallback_processed, allowlist=allowlist)
            if len(self._alnum_lower(fallback_text)) > len(self._alnum_lower(text)):
                text = fallback_text
        text = self._normalize_text(text, preprocess)
        if preprocess != "number_only":
            text = self._maybe_correct_known_term(text)

        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return text

    def preprocess_image(self, roi_image: np.ndarray, mode: str = "default") -> np.ndarray:
        """Apply FF14-focused OCR preprocessing for the given mode."""
        if roi_image.size == 0:
            return np.empty((0, 0), dtype=np.uint8)

        if roi_image.ndim == 3:
            gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_image.copy()

        if mode == "number_only":
            scale = max(self.pre_cfg.scale_factor, 3.0)
        elif mode in ("light_on_dark", "dark_on_light"):
            scale = max(self.pre_cfg.scale_factor, 2.0)
        else:
            scale = max(self.pre_cfg.scale_factor, 1.5)

        upscaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        if mode == "light_on_dark":
            denoised = cv2.GaussianBlur(upscaled, (3, 3), 0)
            equalized = cv2.equalizeHist(denoised)
            _, binary = cv2.threshold(equalized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        elif mode == "dark_on_light":
            denoised = cv2.GaussianBlur(upscaled, (3, 3), 0)
            binary = cv2.adaptiveThreshold(
                denoised,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                31,
                8,
            )
        elif mode == "number_only":
            denoised = cv2.bilateralFilter(upscaled, 5, 60, 60)
            _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            denoised = cv2.GaussianBlur(upscaled, (3, 3), 0)
            _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        kernel_size = max(1, self.pre_cfg.morph_kernel)
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        return clean

    def read_cast_bar(self, cast_bar_roi: np.ndarray) -> tuple[str, float]:
        """Read cast bar text and estimate fill progress percentage."""
        if cast_bar_roi.size == 0:
            return "", 0.0

        h = cast_bar_roi.shape[0]
        text_roi = cast_bar_roi[0 : max(1, int(h * 0.7)), :]
        bar_roi = cast_bar_roi[max(0, int(h * 0.68)) :, :]

        spell_name = self.read_text(text_roi, preprocess="light_on_dark")

        gray_bar = cv2.cvtColor(bar_roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_bar, (3, 3), 0)
        column_values = blurred.mean(axis=0)
        threshold = float(np.mean(column_values) + (0.10 * np.std(column_values)))
        filled = column_values >= threshold

        progress = 0.0
        if filled.size:
            indices = np.where(filled)[0]
            if indices.size:
                progress = float(indices.max() + 1) / float(filled.size)
        progress = float(np.clip(progress, 0.0, 1.0))
        return spell_name, progress

    def read_buff_bar(self, buff_bar_roi: np.ndarray, max_buffs: int = 30) -> list[dict[str, Any]]:
        """Read buff timer/name snippets from a horizontal buff bar area."""
        if buff_bar_roi.size == 0:
            return []

        h, w = buff_bar_roi.shape[:2]
        slot_w = max(8, self.buff_slot_width)
        slots = min(max_buffs, max(0, w // slot_w))
        results: list[dict[str, Any]] = []

        for position in range(slots):
            x1 = position * slot_w
            x2 = min(w, x1 + slot_w)
            slot = buff_bar_roi[:, x1:x2]
            if slot.size == 0:
                continue

            timer_roi = slot[int(h * 0.55) :, :]
            icon_text_roi = slot[0 : int(h * 0.50), :]
            remaining = self.read_number(timer_roi)
            if remaining is None:
                continue

            name = self.read_text(icon_text_roi, preprocess="light_on_dark")
            results.append(
                {
                    "name": name if name else "unknown",
                    "remaining": float(remaining),
                    "position": int(position),
                }
            )
        return results

    def read_number(self, roi_image: np.ndarray) -> float | None:
        """Read one integer/float from an ROI; returns None if absent/invalid."""
        text = self.read_text(roi_image, preprocess="number_only")
        if not text:
            return None
        match = re.search(r"\d+(?:\.\d+)?", text)
        if not match:
            return None
        try:
            return float(match.group(0))
        except ValueError:
            return None

    def read(self, frame: np.ndarray) -> dict[str, Any]:
        """Backward-compatible aggregate read used by current scaffold callsites."""
        if frame.size == 0:
            return {"cast_name": None, "cast_remaining_seconds": None, "buffs": []}

        cast_roi = self._crop_named_roi(frame, "cast_bar")
        buff_roi = self._crop_named_roi(frame, "buff_area")

        cast_name = None
        cast_progress: float | None = None
        if cast_roi is not None:
            name, progress = self.read_cast_bar(cast_roi)
            cast_name = name or None
            cast_progress = progress

        buffs = self.read_buff_bar(buff_roi, max_buffs=30) if buff_roi is not None else []
        return {
            "cast_name": cast_name,
            # We currently estimate progress, not absolute remaining time.
            "cast_remaining_seconds": cast_progress,
            "buffs": [entry["name"] for entry in buffs],
        }

    def _create_engine(self, engine_name: str) -> _OCREngineBase:
        if engine_name == "easyocr":
            try:
                return _EasyOCREngine(lang=self.lang, gpu=self.gpu)
            except Exception:
                return _TemplateOCREngine()
        if engine_name == "paddleocr":
            try:
                return _PaddleOCREngine(lang=self.lang, gpu=self.gpu)
            except Exception:
                return _TemplateOCREngine()
        if engine_name == "template":
            return _TemplateOCREngine()
        return _TemplateOCREngine()

    def _crop_named_roi(self, frame: np.ndarray, roi_name: str) -> np.ndarray | None:
        if self.roi_manager is None:
            return None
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

    @staticmethod
    def _normalize_text(text: str, mode: str) -> str:
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        if not cleaned:
            return ""
        if mode == "number_only":
            cleaned = cleaned.replace(",", ".")
        return cleaned

    def _maybe_correct_known_term(self, text: str) -> str:
        if not text or not self.known_terms:
            return text

        normalized_text = self._alnum_lower(text)
        if not normalized_text:
            return text

        best_term = text
        best_ratio = 0.0
        for term in self.known_terms:
            ratio = difflib.SequenceMatcher(
                None,
                normalized_text,
                self._alnum_lower(term),
            ).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_term = term

        if best_ratio >= 0.58:
            return best_term
        return text

    @staticmethod
    def _alnum_lower(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())
