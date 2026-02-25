"""Ground AoE detector using YOLOv8 with a color-contour fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.models.game_state import GroundAoE


AOE_CLASSES: dict[int, str] = {
    0: "circle_aoe",
    1: "cone_aoe",
    2: "line_aoe",
    3: "donut_aoe",
    4: "stack_marker",
    5: "spread_marker",
    6: "proximity_marker",
    7: "gaze_marker",
}

YOLO_NAME_TO_SHAPE: dict[str, str] = {
    "circle_aoe": "circle",
    "cone_aoe": "cone",
    "line_aoe": "line",
    "donut_aoe": "donut",
    "stack_marker": "stack_marker",
    "spread_marker": "spread_marker",
    "proximity_marker": "proximity_marker",
    "gaze_marker": "gaze_marker",
}


Rect = tuple[int, int, int, int]
BBox = tuple[int, int, int, int]


class AOEDetector:
    """Detect dynamic in-world AoE markers from the arena region."""

    def __init__(self, model_path: str | Path | Any, config: dict[str, Any] | None = None) -> None:
        """Initialize YOLO detector and immediate color-based fallback settings."""
        self.roi_manager = None

        # Backward compatibility with current scaffold passing ROIManager first.
        if config is None and not isinstance(model_path, (str, Path)):
            self.roi_manager = model_path
            model_path = Path(__file__).resolve().parents[2] / "training" / "yolo" / "best.pt"
            config = {}

        self.config = dict(config or {})
        self.model_path = Path(model_path) if str(model_path) else Path("")

        self.confidence_threshold = float(self.config.get("confidence_threshold", 0.5))
        self.nms_threshold = float(self.config.get("nms_threshold", 0.4))
        self.input_size = int(self.config.get("input_size", 640))
        self.device = str(self.config.get("device", "cpu"))
        self.enable_yolo = bool(self.config.get("enable_yolo", True))
        self.min_contour_area = float(self.config.get("fallback_min_contour_area", 280.0))
        self.player_position_norm = self._parse_point(
            self.config.get("player_position_norm", (0.5, 0.8))
        )

        self.world_roi = self._parse_rect(self.config.get("world_roi"))
        self.model: Any = None
        self.last_raw_detections: list[dict[str, Any]] = []

        self._try_load_yolo_model()

    def detect(self, frame: np.ndarray) -> list[GroundAoE]:
        """Run YOLO inference or fallback contour detection on the frame."""
        if frame.size == 0:
            self.last_raw_detections = []
            return []

        world_roi = self._resolve_world_roi(frame)
        arena, offset_x, offset_y = self._crop_with_offset(frame, world_roi)
        if arena.size == 0:
            self.last_raw_detections = []
            return []

        detections = self._detect_with_yolo(arena)
        if not detections:
            detections = self._detect_with_color_fallback(arena)

        player_pos = self._resolve_player_position(arena.shape[1], arena.shape[0])
        results: list[GroundAoE] = []
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            threatens = self.threatens_player((x1, y1, x2, y2), player_pos)
            shape = detection["shape"]
            if shape not in YOLO_NAME_TO_SHAPE.values():
                continue

            results.append(
                GroundAoE(
                    shape=shape,
                    threatens_player=threatens,
                    time_to_resolve=None,
                )
            )
            detection["bbox_global"] = (
                int(x1 + offset_x),
                int(y1 + offset_y),
                int(x2 + offset_x),
                int(y2 + offset_y),
            )
            detection["threatens_player"] = threatens

        self.last_raw_detections = detections
        return results

    def threatens_player(self, aoe_bbox: tuple[int, int, int, int], player_position: tuple[int, int]) -> bool:
        """Estimate AoE-player overlap via axis-aligned bounding-box inclusion."""
        x1, y1, x2, y2 = aoe_bbox
        px, py = player_position
        return bool(x1 <= px <= x2 and y1 <= py <= y2)

    def _try_load_yolo_model(self) -> None:
        if not self.enable_yolo:
            return
        if not self.model_path or not self.model_path.exists():
            return
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception:
            return
        try:
            self.model = YOLO(str(self.model_path))
        except Exception:
            self.model = None

    def _detect_with_yolo(self, image: np.ndarray) -> list[dict[str, Any]]:
        if self.model is None:
            return []

        try:
            outputs = self.model.predict(
                source=image,
                conf=self.confidence_threshold,
                iou=self.nms_threshold,
                imgsz=self.input_size,
                device=self.device,
                verbose=False,
            )
        except Exception:
            return []

        if not outputs:
            return []
        result = outputs[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        model_names = getattr(result, "names", {}) or {}
        detections: list[dict[str, Any]] = []
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        clses = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

        for coords, conf, cls_idx in zip(xyxy, confs, clses):
            if float(conf) < self.confidence_threshold:
                continue
            class_name = self._resolve_class_name(int(cls_idx), model_names)
            shape = YOLO_NAME_TO_SHAPE.get(class_name)
            if shape is None:
                continue
            x1, y1, x2, y2 = [int(v) for v in coords.tolist()]
            detections.append(
                {
                    "shape": shape,
                    "class_name": class_name,
                    "confidence": float(conf),
                    "bbox": (x1, y1, x2, y2),
                    "source": "yolo",
                }
            )
        return detections

    def _detect_with_color_fallback(self, image: np.ndarray) -> list[dict[str, Any]]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # FF14 orange AoE range (approx): hue around 10-25.
        mask_1 = cv2.inRange(
            hsv,
            np.array([5, 120, 120], dtype=np.uint8),
            np.array([30, 255, 255], dtype=np.uint8),
        )
        mask_2 = cv2.inRange(
            hsv,
            np.array([0, 140, 180], dtype=np.uint8),
            np.array([8, 255, 255], dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask_1, mask_2)

        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[dict[str, Any]] = []

        for index, contour in enumerate(contours):
            area = float(cv2.contourArea(contour))
            if area < self.min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            has_hole = bool(hierarchy is not None and hierarchy[0][index][2] != -1)
            shape = self._classify_contour_shape(contour, has_hole)

            confidence = float(np.clip(area / max(1.0, image.shape[0] * image.shape[1] * 0.20), 0.20, 0.90))
            detections.append(
                {
                    "shape": shape,
                    "class_name": f"{shape}_aoe" if shape in ("circle", "cone", "line", "donut") else shape,
                    "confidence": confidence,
                    "bbox": (int(x), int(y), int(x + w), int(y + h)),
                    "source": "fallback",
                }
            )

        return self._nms(detections, iou_threshold=self.nms_threshold)

    @staticmethod
    def _classify_contour_shape(contour: np.ndarray, has_hole: bool) -> str:
        if has_hole:
            return "donut"

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            return "circle"

        x, y, w, h = cv2.boundingRect(contour)
        aspect = max(float(w) / max(1.0, float(h)), float(h) / max(1.0, float(w)))
        circularity = float((4.0 * math.pi * area) / max(perimeter * perimeter, 1e-6))
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)

        if aspect >= 2.8:
            return "line"
        if circularity >= 0.60:
            return "circle"
        if len(approx) <= 4:
            return "cone"
        return "circle"

    @staticmethod
    def _nms(detections: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
        if not detections:
            return []

        sorted_dets = sorted(detections, key=lambda item: float(item["confidence"]), reverse=True)
        kept: list[dict[str, Any]] = []

        while sorted_dets:
            current = sorted_dets.pop(0)
            kept.append(current)
            filtered: list[dict[str, Any]] = []
            for candidate in sorted_dets:
                if AOEDetector._iou(current["bbox"], candidate["bbox"]) <= iou_threshold:
                    filtered.append(candidate)
            sorted_dets = filtered
        return kept

    @staticmethod
    def _iou(box_a: BBox, box_b: BBox) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
            return 0.0

        inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
        area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
        area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    def _resolve_world_roi(self, frame: np.ndarray) -> Rect | None:
        if self.world_roi is not None:
            return self.world_roi

        if self.roi_manager is not None:
            get_region = getattr(self.roi_manager, "get_region", None)
            if callable(get_region):
                region = get_region("arena_area")
                if region is not None:
                    return region

        h, w = frame.shape[:2]
        return (0, 0, w, h)

    @staticmethod
    def _crop_with_offset(frame: np.ndarray, rect: Rect | None) -> tuple[np.ndarray, int, int]:
        if rect is None:
            return frame, 0, 0
        x, y, w, h = rect
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(frame.shape[1], x1 + max(0, int(w)))
        y2 = min(frame.shape[0], y1 + max(0, int(h)))
        if x1 >= x2 or y1 >= y2:
            return np.empty((0, 0, 3), dtype=np.uint8), x1, y1
        return frame[y1:y2, x1:x2].copy(), x1, y1

    def _resolve_player_position(self, width: int, height: int) -> tuple[int, int]:
        nx, ny = self.player_position_norm
        px = int(np.clip(nx, 0.0, 1.0) * max(0, width - 1))
        py = int(np.clip(ny, 0.0, 1.0) * max(0, height - 1))
        return px, py

    @staticmethod
    def _parse_point(value: Any) -> tuple[float, float]:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return float(value[0]), float(value[1])
        if isinstance(value, dict) and {"x", "y"}.issubset(value.keys()):
            return float(value["x"]), float(value["y"])
        return 0.5, 0.8

    @staticmethod
    def _parse_rect(value: Any) -> Rect | None:
        if value is None:
            return None
        if isinstance(value, dict) and {"x", "y", "w", "h"}.issubset(value.keys()):
            return int(value["x"]), int(value["y"]), int(value["w"]), int(value["h"])
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return int(value[0]), int(value[1]), int(value[2]), int(value[3])
        return None

    @staticmethod
    def _resolve_class_name(class_id: int, model_names: dict[int, str] | list[str]) -> str:
        if isinstance(model_names, list):
            if 0 <= class_id < len(model_names):
                return str(model_names[class_id])
        if isinstance(model_names, dict):
            if class_id in model_names:
                return str(model_names[class_id])
            if str(class_id) in model_names:
                return str(model_names[str(class_id)])
        return AOE_CLASSES.get(class_id, "circle_aoe")
