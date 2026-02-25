"""Review and correction tool for collected dataset auto-labels and YOLO boxes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import cv2


AOE_CLASS_TO_ID = {
    "circle_aoe": 0,
    "cone_aoe": 1,
    "line_aoe": 2,
    "donut_aoe": 3,
    "stack_marker": 4,
    "spread_marker": 5,
    "proximity_marker": 6,
    "gaze_marker": 7,
}


@dataclass
class YoloAnnotation:
    """Absolute pixel-space bbox annotation with class id."""

    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int

    def to_yolo(self, image_w: int, image_h: int) -> str:
        return DatasetLabeler.yolo_line(
            class_id=self.class_id,
            bbox=(self.x1, self.y1, self.x2, self.y2),
            image_shape=(image_h, image_w, 3),
        )


class DatasetLabeler:
    """Interactive label reviewer and YOLO annotation utility."""

    WINDOW_NAME = "FF14 Dataset Labeler"

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = dict(config or {})
        self.project_root = Path(cfg.get("project_root", Path(__file__).resolve().parents[1]))
        self.dataset_dir = Path(cfg.get("dataset_dir", self.project_root / "training" / "dataset"))
        self.raw_dir = self.dataset_dir / "raw"
        self.yolo_labels_dir = Path(cfg.get("yolo_labels_dir", self.project_root / "training" / "yolo" / "labels"))
        self.yolo_images_dir = Path(cfg.get("yolo_images_dir", self.project_root / "training" / "yolo" / "images"))
        self.yolo_labels_dir.mkdir(parents=True, exist_ok=True)
        self.yolo_images_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> None:
        """Minimal interactive review loop over dataset raw captures."""
        image_paths = sorted(self.raw_dir.glob("*.png"))
        if not image_paths:
            print(f"No raw images found in {self.raw_dir}")
            return

        print("Dataset labeler controls:")
        print("  n=next, p=previous, s=save, b=add yolo bbox, q=quit")
        idx = 0
        payload_cache: dict[Path, dict[str, Any]] = {}

        while 0 <= idx < len(image_paths):
            image_path = image_paths[idx]
            image, label = self.load_record(image_path)
            if image is None:
                idx += 1
                continue
            payload_cache[image_path] = label

            preview = self.render_overlay(image.copy(), label)
            cv2.imshow(self.WINDOW_NAME, preview)
            key = cv2.waitKey(0) & 0xFF

            if key == ord("q"):
                break
            if key == ord("n"):
                idx = min(len(image_paths) - 1, idx + 1)
                continue
            if key == ord("p"):
                idx = max(0, idx - 1)
                continue
            if key == ord("s"):
                self.save_record(image_path, payload_cache[image_path])
                print(f"Saved corrected label: {image_path.with_suffix('.json').name}")
                idx = min(len(image_paths) - 1, idx + 1)
                continue
            if key == ord("b"):
                ann = self._interactive_bbox(image)
                if ann is not None:
                    self.append_yolo_annotation(payload_cache[image_path], ann)
                    self.save_yolo_label_file(image_path, payload_cache[image_path], image.shape)
                    print("Added YOLO annotation")
                continue

        cv2.destroyAllWindows()

    def load_record(self, image_path: Path) -> tuple[Any, dict[str, Any]]:
        """Load image and paired JSON label payload (creating skeleton if missing)."""
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            return None, {}

        json_path = image_path.with_suffix(".json")
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle) or {}
            if not isinstance(payload, dict):
                payload = {}
        else:
            payload = {}

        payload.setdefault("auto_labels", {})
        payload.setdefault("corrected", {})
        payload.setdefault("yolo_annotations", [])
        return image, payload

    def save_record(self, image_path: Path, payload: dict[str, Any]) -> None:
        """Persist corrected JSON payload next to image."""
        json_path = image_path.with_suffix(".json")
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)

    def render_overlay(self, image: Any, payload: dict[str, Any]) -> Any:
        """Draw label summary and YOLO bboxes onto image."""
        auto = payload.get("auto_labels", {})
        corrected = payload.get("corrected", {})
        yolo_anns = payload.get("yolo_annotations", [])

        lines = [
            f"Bars: {corrected.get('bar_percentages', auto.get('bar_percentages', {}))}",
            f"Cast: {corrected.get('target_cast_text', auto.get('target_cast_text', ''))}",
            f"YOLO anns: {len(yolo_anns)}",
        ]
        y = 20
        for line in lines:
            cv2.putText(image, str(line)[:120], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 220), 1, cv2.LINE_AA)
            y += 18

        for ann in yolo_anns:
            class_id = int(ann.get("class_id", -1))
            x1, y1, x2, y2 = [int(ann.get(k, 0)) for k in ("x1", "y1", "x2", "y2")]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 140, 255), 2)
            cv2.putText(
                image,
                f"id={class_id}",
                (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 140, 255),
                1,
                cv2.LINE_AA,
            )
        return image

    def correct_bar_percentage(self, payload: dict[str, Any], bar_name: str, percentage: float) -> dict[str, Any]:
        """Set corrected bar percentage in payload."""
        corrected = payload.setdefault("corrected", {})
        bars = corrected.setdefault("bar_percentages", {})
        bars[str(bar_name)] = float(max(0.0, min(1.0, percentage)))
        return payload

    def fix_ocr_text(self, payload: dict[str, Any], cast_text: str) -> dict[str, Any]:
        """Set corrected target cast bar text."""
        corrected = payload.setdefault("corrected", {})
        corrected["target_cast_text"] = str(cast_text)
        return payload

    def append_yolo_annotation(self, payload: dict[str, Any], annotation: YoloAnnotation) -> dict[str, Any]:
        """Append one YOLO annotation in absolute pixel form to payload."""
        anns = payload.setdefault("yolo_annotations", [])
        anns.append(
            {
                "class_id": int(annotation.class_id),
                "x1": int(annotation.x1),
                "y1": int(annotation.y1),
                "x2": int(annotation.x2),
                "y2": int(annotation.y2),
            }
        )
        return payload

    @staticmethod
    def yolo_line(class_id: int, bbox: tuple[int, int, int, int], image_shape: tuple[int, int, int]) -> str:
        """Convert absolute bbox to normalized YOLO `class cx cy w h` string."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = int(image_shape[0]), int(image_shape[1])
        left, right = sorted((max(0, x1), max(0, x2)))
        top, bottom = sorted((max(0, y1), max(0, y2)))
        right = min(right, w)
        bottom = min(bottom, h)

        bw = max(1, right - left)
        bh = max(1, bottom - top)
        cx = left + (bw / 2.0)
        cy = top + (bh / 2.0)
        return (
            f"{int(class_id)} "
            f"{cx / w:.6f} {cy / h:.6f} "
            f"{bw / w:.6f} {bh / h:.6f}"
        )

    def save_yolo_label_file(self, image_path: Path, payload: dict[str, Any], image_shape: tuple[int, int, int]) -> Path:
        """Save YOLO label txt for image payload annotations."""
        txt_path = self.yolo_labels_dir / f"{image_path.stem}.txt"
        annotations = payload.get("yolo_annotations", [])
        with txt_path.open("w", encoding="utf-8") as handle:
            for ann in annotations:
                line = self.yolo_line(
                    class_id=int(ann["class_id"]),
                    bbox=(int(ann["x1"]), int(ann["y1"]), int(ann["x2"]), int(ann["y2"])),
                    image_shape=image_shape,
                )
                handle.write(line + "\n")
        return txt_path

    def split_train_val(self, train_ratio: float = 0.8, seed: int = 42) -> dict[str, list[str]]:
        """Split YOLO-labeled samples into train/val lists."""
        train_ratio = max(0.05, min(0.95, float(train_ratio)))
        label_files = sorted(self.yolo_labels_dir.glob("*.txt"))
        stems = [path.stem for path in label_files]
        rng = random.Random(seed)
        rng.shuffle(stems)

        pivot = int(len(stems) * train_ratio)
        train_stems = stems[:pivot]
        val_stems = stems[pivot:]

        train_list = [str((self.yolo_images_dir / f"{stem}.png").resolve()) for stem in train_stems]
        val_list = [str((self.yolo_images_dir / f"{stem}.png").resolve()) for stem in val_stems]

        split_dir = self.yolo_labels_dir.parent
        (split_dir / "train.txt").write_text("\n".join(train_list), encoding="utf-8")
        (split_dir / "val.txt").write_text("\n".join(val_list), encoding="utf-8")
        return {"train": train_list, "val": val_list}

    def _interactive_bbox(self, image: Any) -> YoloAnnotation | None:
        rect = cv2.selectROI(self.WINDOW_NAME, image, fromCenter=False, showCrosshair=True)
        x, y, w, h = [int(v) for v in rect]
        if w <= 1 or h <= 1:
            return None

        class_name = input(
            "AoE class (circle_aoe/cone_aoe/line_aoe/donut_aoe/stack_marker/spread_marker/proximity_marker/gaze_marker): "
        ).strip().lower()
        class_id = AOE_CLASS_TO_ID.get(class_name)
        if class_id is None:
            print("Invalid class; annotation ignored.")
            return None
        return YoloAnnotation(class_id=class_id, x1=x, y1=y, x2=x + w, y2=y + h)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review and correct dataset labels")
    parser.add_argument("--dataset-dir", default=None, help="Dataset root (default training/dataset)")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    cfg: dict[str, Any] = {}
    if args.dataset_dir:
        cfg["dataset_dir"] = Path(args.dataset_dir)
    DatasetLabeler(cfg).run()


if __name__ == "__main__":
    main()
