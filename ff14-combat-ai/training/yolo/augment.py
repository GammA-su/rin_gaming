"""Augmentation and synthetic-data generation utilities for FF14 AoE YOLO training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np


CLASS_NAMES = [
    "circle_aoe",
    "cone_aoe",
    "line_aoe",
    "donut_aoe",
    "stack_marker",
    "spread_marker",
    "proximity_marker",
    "gaze_marker",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


@dataclass
class BoxLabel:
    """Absolute bbox label."""

    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int


class AoEAugmentor:
    """Generate synthetic and augmented AoE training samples."""

    def __init__(self, output_root: str | Path):
        self.output_root = Path(output_root)
        self.synthetic_images_dir = self.output_root / "synthetic" / "images"
        self.synthetic_labels_dir = self.output_root / "synthetic" / "labels"
        self.augmented_images_dir = self.output_root / "augmented" / "images"
        self.augmented_labels_dir = self.output_root / "augmented" / "labels"

        self.synthetic_images_dir.mkdir(parents=True, exist_ok=True)
        self.synthetic_labels_dir.mkdir(parents=True, exist_ok=True)
        self.augmented_images_dir.mkdir(parents=True, exist_ok=True)
        self.augmented_labels_dir.mkdir(parents=True, exist_ok=True)

        self.rng = random.Random(42)

    def generate_synthetic(
        self,
        background_images: list[Any],
        count_per_class: int = 50,
        classes: list[str] | None = None,
    ) -> list[tuple[Path, Path]]:
        """Generate synthetic AoE markers on game backgrounds."""
        if not background_images:
            raise ValueError("background_images must not be empty")

        class_names = classes or CLASS_NAMES
        records: list[tuple[Path, Path]] = []
        image_index = 0

        loaded_backgrounds = [self._load_background(item) for item in background_images]
        for bg in loaded_backgrounds:
            if bg is None or bg.size == 0:
                raise ValueError("One or more background images are invalid")

        for class_name in class_names:
            class_id = CLASS_TO_ID[class_name]
            for sample_idx in range(max(1, int(count_per_class))):
                background = loaded_backgrounds[self.rng.randrange(len(loaded_backgrounds))].copy()
                label = self._draw_synthetic_marker(background, class_name)

                stem = f"synthetic_{class_name}_{sample_idx:04d}_{image_index:06d}"
                image_path = self.synthetic_images_dir / f"{stem}.png"
                label_path = self.synthetic_labels_dir / f"{stem}.txt"

                cv2.imwrite(str(image_path), background)
                yolo_line = self._to_yolo_line(label.class_id, (label.x1, label.y1, label.x2, label.y2), background.shape)
                label_path.write_text(yolo_line + "\n", encoding="utf-8")
                records.append((image_path, label_path))
                image_index += 1
        return records

    def augment_existing(
        self,
        images_dir: str,
        labels_dir: str,
        multiplier: int = 3,
        include_classes: set[int] | None = None,
    ) -> list[tuple[Path, Path]]:
        """Apply augmentations to existing labeled data and emit new image/label pairs."""
        src_images_dir = Path(images_dir)
        src_labels_dir = Path(labels_dir)
        if not src_images_dir.exists() or not src_labels_dir.exists():
            return []

        created: list[tuple[Path, Path]] = []
        image_paths = sorted(p for p in src_images_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        for image_path in image_paths:
            label_path = src_labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            labels = self._read_yolo_labels(label_path, image.shape)
            if not labels:
                continue

            if include_classes is not None and not any(label.class_id in include_classes for label in labels):
                continue

            for idx in range(max(1, int(multiplier))):
                aug_img, aug_labels = self._augment_image_with_labels(image.copy(), labels)
                stem = f"{image_path.stem}_aug_{idx:02d}"
                out_img = self.augmented_images_dir / f"{stem}.png"
                out_lbl = self.augmented_labels_dir / f"{stem}.txt"
                cv2.imwrite(str(out_img), aug_img)
                with out_lbl.open("w", encoding="utf-8") as handle:
                    for label in aug_labels:
                        handle.write(
                            self._to_yolo_line(
                                label.class_id,
                                (label.x1, label.y1, label.x2, label.y2),
                                aug_img.shape,
                            )
                            + "\n"
                        )
                created.append((out_img, out_lbl))
        return created

    def _draw_synthetic_marker(self, image: np.ndarray, class_name: str) -> BoxLabel:
        h, w = image.shape[:2]
        cx = self.rng.randint(int(w * 0.2), int(w * 0.8))
        cy = self.rng.randint(int(h * 0.2), int(h * 0.8))
        size = self.rng.randint(max(16, min(h, w) // 14), max(28, min(h, w) // 6))
        color = self._random_aoe_orange()

        overlay = image.copy()
        if class_name == "circle_aoe":
            cv2.circle(overlay, (cx, cy), size, color, thickness=3)
            bbox = (cx - size, cy - size, cx + size, cy + size)
        elif class_name == "cone_aoe":
            angle = self.rng.uniform(0, 360)
            pts = self._cone_points(cx, cy, size, angle)
            cv2.fillConvexPoly(overlay, np.array(pts, dtype=np.int32), color)
            bbox = self._bbox_from_points(pts)
        elif class_name == "line_aoe":
            angle = self.rng.uniform(0, 360)
            pts = self._rotated_rect_points(cx, cy, width=size * 2, height=max(10, size // 2), angle_deg=angle)
            cv2.fillConvexPoly(overlay, np.array(pts, dtype=np.int32), color)
            bbox = self._bbox_from_points(pts)
        elif class_name == "donut_aoe":
            cv2.circle(overlay, (cx, cy), size, color, thickness=4)
            cv2.circle(overlay, (cx, cy), max(4, size // 2), (0, 0, 0), thickness=-1)
            bbox = (cx - size, cy - size, cx + size, cy + size)
        elif class_name in {"stack_marker", "spread_marker"}:
            self._draw_arrow_marker(overlay, cx, cy, size, inward=(class_name == "stack_marker"), color=color)
            bbox = (cx - size, cy - size, cx + size, cy + size)
        elif class_name == "proximity_marker":
            cv2.circle(overlay, (cx, cy), size, color, thickness=2)
            cv2.circle(overlay, (cx, cy), max(4, size // 2), color, thickness=2)
            bbox = (cx - size, cy - size, cx + size, cy + size)
        else:  # gaze_marker
            cv2.ellipse(overlay, (cx, cy), (size, max(8, size // 2)), 0, 0, 360, color, 3)
            cv2.circle(overlay, (cx, cy), max(2, size // 4), color, -1)
            bbox = (cx - size, cy - size, cx + size, cy + size)

        # Soft glow/pulse effect.
        blur = cv2.GaussianBlur(overlay, (0, 0), sigmaX=3, sigmaY=3)
        cv2.addWeighted(overlay, 0.65, blur, 0.35, 0.0, image)

        x1, y1, x2, y2 = self._clamp_bbox(bbox, image.shape)
        return BoxLabel(class_id=CLASS_TO_ID[class_name], x1=x1, y1=y1, x2=x2, y2=y2)

    def _augment_image_with_labels(self, image: np.ndarray, labels: list[BoxLabel]) -> tuple[np.ndarray, list[BoxLabel]]:
        h, w = image.shape[:2]

        # Color jitter and brightness/contrast.
        alpha = self.rng.uniform(0.85, 1.20)
        beta = self.rng.uniform(-20, 20)
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + self.rng.uniform(-5, 5)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * self.rng.uniform(0.85, 1.25), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * self.rng.uniform(0.85, 1.20), 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Rotation/scale.
        angle = self.rng.uniform(-18, 18)
        scale = self.rng.uniform(0.90, 1.15)
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        aug = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        aug_labels: list[BoxLabel] = []
        for label in labels:
            pts = np.array(
                [[label.x1, label.y1], [label.x2, label.y1], [label.x2, label.y2], [label.x1, label.y2]],
                dtype=np.float32,
            )
            pts = cv2.transform(np.array([pts]), matrix)[0]
            x1, y1, x2, y2 = self._bbox_from_points([(int(x), int(y)) for x, y in pts])
            x1, y1, x2, y2 = self._clamp_bbox((x1, y1, x2, y2), aug.shape)
            if (x2 - x1) >= 2 and (y2 - y1) >= 2:
                aug_labels.append(BoxLabel(class_id=label.class_id, x1=x1, y1=y1, x2=x2, y2=y2))

        # Partial occlusion.
        if self.rng.random() < 0.45:
            occ_w = self.rng.randint(max(6, w // 20), max(10, w // 8))
            occ_h = self.rng.randint(max(6, h // 20), max(10, h // 8))
            ox = self.rng.randint(0, max(0, w - occ_w))
            oy = self.rng.randint(0, max(0, h - occ_h))
            color = tuple(int(v) for v in np.mean(aug[max(0, oy - 4) : oy + occ_h + 4, max(0, ox - 4) : ox + occ_w + 4], axis=(0, 1)))
            cv2.rectangle(aug, (ox, oy), (ox + occ_w, oy + occ_h), color, thickness=-1)

        return aug, aug_labels

    @staticmethod
    def _load_background(item: Any) -> np.ndarray | None:
        if isinstance(item, np.ndarray):
            return item.copy()
        path = Path(item)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        return image

    @staticmethod
    def _to_yolo_line(class_id: int, bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> str:
        x1, y1, x2, y2 = bbox
        h, w = image_shape[:2]
        left, right = sorted((max(0, x1), min(w, x2)))
        top, bottom = sorted((max(0, y1), min(h, y2)))
        bw = max(1, right - left)
        bh = max(1, bottom - top)
        cx = left + (bw / 2.0)
        cy = top + (bh / 2.0)
        return (
            f"{int(class_id)} "
            f"{cx / w:.6f} {cy / h:.6f} "
            f"{bw / w:.6f} {bh / h:.6f}"
        )

    @staticmethod
    def _read_yolo_labels(path: Path, image_shape: tuple[int, int, int]) -> list[BoxLabel]:
        h, w = image_shape[:2]
        labels: list[BoxLabel] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                class_id = int(parts[0])
                cx = float(parts[1]) * w
                cy = float(parts[2]) * h
                bw = float(parts[3]) * w
                bh = float(parts[4]) * h
            except ValueError:
                continue
            x1 = int(round(cx - bw / 2.0))
            y1 = int(round(cy - bh / 2.0))
            x2 = int(round(cx + bw / 2.0))
            y2 = int(round(cy + bh / 2.0))
            labels.append(BoxLabel(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))
        return labels

    def _random_aoe_orange(self) -> tuple[int, int, int]:
        # Base FF14-like orange around #FF8C00 with jitter.
        r = min(255, max(180, int(self.rng.gauss(255, 10))))
        g = min(220, max(90, int(self.rng.gauss(140, 20))))
        b = min(90, max(0, int(self.rng.gauss(15, 12))))
        return (b, g, r)

    @staticmethod
    def _cone_points(cx: int, cy: int, size: int, angle_deg: float) -> list[tuple[int, int]]:
        angle = np.deg2rad(angle_deg)
        spread = np.deg2rad(38)
        p1 = (cx, cy)
        p2 = (int(cx + np.cos(angle - spread) * size * 1.6), int(cy + np.sin(angle - spread) * size * 1.6))
        p3 = (int(cx + np.cos(angle + spread) * size * 1.6), int(cy + np.sin(angle + spread) * size * 1.6))
        return [p1, p2, p3]

    @staticmethod
    def _rotated_rect_points(cx: int, cy: int, width: int, height: int, angle_deg: float) -> list[tuple[int, int]]:
        rect = ((float(cx), float(cy)), (float(width), float(height)), float(angle_deg))
        points = cv2.boxPoints(rect)
        return [(int(x), int(y)) for x, y in points]

    def _draw_arrow_marker(self, image: np.ndarray, cx: int, cy: int, size: int, inward: bool, color: tuple[int, int, int]) -> None:
        for i in range(4):
            angle = np.deg2rad(90 * i)
            outer = (int(cx + np.cos(angle) * size), int(cy + np.sin(angle) * size))
            inner = (int(cx + np.cos(angle) * max(4, size // 3)), int(cy + np.sin(angle) * max(4, size // 3)))
            tip = inner if inward else outer
            base = outer if inward else inner
            cv2.arrowedLine(image, base, tip, color, 2, tipLength=0.35)

    @staticmethod
    def _bbox_from_points(points: list[tuple[int, int]]) -> tuple[int, int, int, int]:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _clamp_bbox(bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        h, w = image_shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        return x1, y1, x2, y2
