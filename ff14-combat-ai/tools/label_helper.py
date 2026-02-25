"""Capture and label FF14 AoE screenshots in YOLO format."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.capture.screen import ScreenCapture
from src.perception.aoe_detector import AOE_CLASSES


@dataclass
class Annotation:
    """Single label in absolute pixel coordinates."""

    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int

    def to_yolo(self, image_w: int, image_h: int) -> str:
        """Serialize as `class cx cy w h` with normalized coordinates."""
        left = max(0, min(self.x1, self.x2))
        right = min(image_w, max(self.x1, self.x2))
        top = max(0, min(self.y1, self.y2))
        bottom = min(image_h, max(self.y1, self.y2))

        width = max(1, right - left)
        height = max(1, bottom - top)
        cx = left + (width / 2.0)
        cy = top + (height / 2.0)

        return (
            f"{self.class_id} "
            f"{cx / image_w:.6f} {cy / image_h:.6f} "
            f"{width / image_w:.6f} {height / image_h:.6f}"
        )


class LabelHelper:
    """Interactive screenshot capture and YOLO box annotation utility."""

    WINDOW_CAPTURE = "FF14 Label Helper - Capture"
    WINDOW_LABEL = "FF14 Label Helper - Label"

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.images_dir = self.project_root / "training" / "yolo" / "images"
        self.labels_dir = self.project_root / "training" / "yolo" / "labels"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)

        capture_config = self._load_capture_config()
        self.capture = ScreenCapture(capture_config)

        self.class_map = dict(AOE_CLASSES)

    def run(self) -> None:
        """Start live capture loop. Press `c` to capture a frame for labeling."""
        self.capture.start()
        cv2.namedWindow(self.WINDOW_CAPTURE, cv2.WINDOW_NORMAL)

        print("Label helper started.")
        print("Capture controls: c=capture frame, q=quit.")
        print("Label controls: drag bbox, [0-7]=class, u=undo, s=save labels, x=cancel image.")
        print(self._class_legend())

        try:
            while True:
                frame, ts = self.capture.get_frame()
                if frame.size == 0 or ts == 0.0:
                    cv2.waitKey(10)
                    continue

                view = frame.copy()
                cv2.putText(
                    view,
                    "c=capture | q=quit",
                    (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (20, 230, 240),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(self.WINDOW_CAPTURE, view)
                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    image_path = self._save_capture(frame)
                    self._label_image(image_path)
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()

    def _label_image(self, image_path: Path) -> None:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return

        annotations: list[Annotation] = []
        current_class = 0
        drag_start: tuple[int, int] | None = None
        draft_box: tuple[int, int, int, int] | None = None

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            nonlocal drag_start, draft_box, annotations
            if event == cv2.EVENT_LBUTTONDOWN:
                drag_start = (x, y)
                draft_box = (x, y, x, y)
                return
            if drag_start is None:
                return
            sx, sy = drag_start
            draft_box = (sx, sy, x, y)
            if event == cv2.EVENT_LBUTTONUP:
                drag_start = None
                x1, y1, x2, y2 = draft_box
                if abs(x2 - x1) < 3 or abs(y2 - y1) < 3:
                    draft_box = None
                    return
                annotations.append(Annotation(current_class, x1, y1, x2, y2))
                draft_box = None

        cv2.namedWindow(self.WINDOW_LABEL, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_LABEL, on_mouse)

        try:
            while True:
                canvas = image.copy()
                self._draw_annotations(canvas, annotations, current_class, draft_box)
                cv2.imshow(self.WINDOW_LABEL, canvas)

                key = cv2.waitKey(20) & 0xFF
                if key == ord("s"):
                    self._save_labels(image_path, image.shape[1], image.shape[0], annotations)
                    print(f"Saved {len(annotations)} labels for {image_path.name}")
                    break
                if key == ord("x"):
                    print(f"Canceled labeling for {image_path.name}")
                    break
                if key == ord("u"):
                    if annotations:
                        annotations.pop()
                    continue
                if ord("0") <= key <= ord("7"):
                    current_class = key - ord("0")
                    continue
        finally:
            cv2.destroyWindow(self.WINDOW_LABEL)

    def _draw_annotations(
        self,
        canvas: Any,
        annotations: list[Annotation],
        current_class: int,
        draft_box: tuple[int, int, int, int] | None,
    ) -> None:
        cv2.putText(
            canvas,
            f"class={current_class}:{self.class_map[current_class]} | boxes={len(annotations)}",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (50, 240, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "0-7 class, drag box, u undo, s save, x cancel",
            (12, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (50, 240, 255),
            1,
            cv2.LINE_AA,
        )

        for annotation in annotations:
            color = self._class_color(annotation.class_id)
            x1, y1 = annotation.x1, annotation.y1
            x2, y2 = annotation.x2, annotation.y2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = self.class_map.get(annotation.class_id, str(annotation.class_id))
            cv2.putText(
                canvas,
                label,
                (min(x1, x2), max(14, min(y1, y2) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        if draft_box is not None:
            x1, y1, x2, y2 = draft_box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), self._class_color(current_class), 1)

    def _save_capture(self, frame: Any) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.images_dir / f"ff14_{timestamp}.png"
        cv2.imwrite(str(image_path), frame)
        print(f"Captured: {image_path}")
        return image_path

    def _save_labels(
        self,
        image_path: Path,
        image_w: int,
        image_h: int,
        annotations: list[Annotation],
    ) -> None:
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        with label_path.open("w", encoding="utf-8") as handle:
            for annotation in annotations:
                handle.write(annotation.to_yolo(image_w, image_h))
                handle.write("\n")

    def _load_capture_config(self) -> dict[str, Any]:
        default_cfg_path = self.project_root / "config" / "default.yaml"
        if not default_cfg_path.exists():
            return {}
        with default_cfg_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        return dict(config.get("capture", {}))

    @staticmethod
    def _class_color(class_id: int) -> tuple[int, int, int]:
        palette = [
            (0, 165, 255),
            (0, 200, 255),
            (0, 140, 255),
            (0, 180, 200),
            (255, 220, 0),
            (255, 120, 0),
            (200, 200, 255),
            (255, 255, 255),
        ]
        return palette[class_id % len(palette)]

    def _class_legend(self) -> str:
        rows = [f"{index}:{name}" for index, name in self.class_map.items()]
        return "Classes -> " + ", ".join(rows)


def main() -> None:
    """Entrypoint for frame capture + manual YOLO labeling workflow."""
    project_root = Path(__file__).resolve().parents[1]
    helper = LabelHelper(project_root)
    helper.run()


if __name__ == "__main__":
    main()
