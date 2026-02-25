"""Interactive ROI calibration tool for selecting named screen regions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.capture.screen import ScreenCapture


@dataclass
class Rect:
    """Simple rectangle with top-left origin and width/height."""

    x: int
    y: int
    w: int
    h: int

    def as_dict(self) -> dict[str, int]:
        """Return YAML-friendly dict."""
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


class ROICalibrator:
    """Interactive click-and-drag ROI definition workflow."""

    WINDOW_NAME = "FF14 ROI Calibrator"

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.default_config_path = self.project_root / "config" / "default.yaml"
        self.output_path = self.project_root / "config" / "rois.yaml"

        config = self._load_default_config()
        capture_cfg = dict(config.get("capture", {}))
        capture_cfg["rois"] = self._load_existing_rois()

        self.capture = ScreenCapture(capture_cfg)
        self.rois: dict[str, Rect] = {
            name: Rect(**values) for name, values in capture_cfg["rois"].items()
        }
        self._order: list[str] = list(self.rois.keys())

        self._drag_start: tuple[int, int] | None = None
        self._active_rect: Rect | None = None
        self._selection_complete = False
        self._done = False

    def run(self) -> None:
        """Start calibration UI and persist selected ROIs."""
        self.capture.start()
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        print("ROI calibration started.")
        print("Controls: drag to select, q=finish, r=redo last, s=skip current selection.")
        print("After releasing mouse, enter a name or command: skip, redo, done")

        try:
            while not self._done:
                frame, _ = self.capture.get_frame()
                if frame.size == 0:
                    cv2.waitKey(10)
                    continue

                canvas = frame.copy()
                self._draw_saved_rois(canvas)
                self._draw_active_rect(canvas)
                cv2.imshow(self.WINDOW_NAME, canvas)

                if self._selection_complete:
                    self._handle_selection()

                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    self._done = True
                elif key == ord("r"):
                    self._redo_last()
                elif key == ord("s"):
                    self._clear_active_selection()
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()

        self._save_rois()
        self._print_summary()

    def _load_default_config(self) -> dict[str, Any]:
        if not self.default_config_path.exists():
            return {}
        with self.default_config_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def _load_existing_rois(self) -> dict[str, dict[str, int]]:
        if not self.output_path.exists():
            return {}
        with self.output_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            return {}
        result: dict[str, dict[str, int]] = {}
        for name, rect in data.items():
            if not isinstance(rect, dict):
                continue
            keys = {"x", "y", "w", "h"}
            if keys.issubset(rect.keys()):
                result[str(name)] = {
                    "x": int(rect["x"]),
                    "y": int(rect["y"]),
                    "w": int(rect["w"]),
                    "h": int(rect["h"]),
                }
        return result

    def _save_rois(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: self.rois[name].as_dict() for name in self._order if name in self.rois}
        with self.output_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
        print(f"Saved ROI definitions to {self.output_path}")

    def _print_summary(self) -> None:
        print("\nROI summary:")
        if not self._order:
            print("- (none defined)")
            return
        for name in self._order:
            rect = self.rois[name]
            print(f"- {name}: x={rect.x} y={rect.y} w={rect.w} h={rect.h}")

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag_start = (x, y)
            self._active_rect = Rect(x=x, y=y, w=0, h=0)
            self._selection_complete = False
            return

        if self._drag_start is None:
            return

        start_x, start_y = self._drag_start
        min_x = min(start_x, x)
        min_y = min(start_y, y)
        width = abs(x - start_x)
        height = abs(y - start_y)
        self._active_rect = Rect(x=min_x, y=min_y, w=width, h=height)

        if event == cv2.EVENT_LBUTTONUP:
            self._drag_start = None
            self._selection_complete = True

    def _handle_selection(self) -> None:
        if self._active_rect is None or self._active_rect.w < 2 or self._active_rect.h < 2:
            self._clear_active_selection()
            return

        command = input("Name ROI (or skip/redo/done): ").strip()
        lowered = command.lower()

        if lowered == "skip":
            self._clear_active_selection()
            return
        if lowered == "redo":
            self._redo_last()
            self._clear_active_selection()
            return
        if lowered == "done":
            self._done = True
            self._clear_active_selection()
            return
        if not command:
            print("Empty name ignored. Use a name, skip, redo, or done.")
            self._clear_active_selection()
            return

        self.rois[command] = self._active_rect
        if command not in self._order:
            self._order.append(command)
        print(f"Saved ROI '{command}' -> {self._active_rect.as_dict()}")
        self._clear_active_selection()

    def _redo_last(self) -> None:
        if not self._order:
            print("No ROI to redo.")
            return
        last_name = self._order.pop()
        self.rois.pop(last_name, None)
        print(f"Removed last ROI: {last_name}")

    def _clear_active_selection(self) -> None:
        self._active_rect = None
        self._selection_complete = False

    def _draw_saved_rois(self, frame: Any) -> None:
        for name in self._order:
            rect = self.rois.get(name)
            if rect is None:
                continue
            x1, y1 = rect.x, rect.y
            x2, y2 = rect.x + rect.w, rect.y + rect.h
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
            cv2.putText(
                frame,
                name,
                (x1, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

    def _draw_active_rect(self, frame: Any) -> None:
        if self._active_rect is None:
            return
        x1, y1 = self._active_rect.x, self._active_rect.y
        x2, y2 = self._active_rect.x + self._active_rect.w, self._active_rect.y + self._active_rect.h
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)


def main() -> None:
    """Launch ROI calibration with live capture preview."""
    project_root = Path(__file__).resolve().parents[1]
    calibrator = ROICalibrator(project_root=project_root)
    calibrator.run()


if __name__ == "__main__":
    main()
