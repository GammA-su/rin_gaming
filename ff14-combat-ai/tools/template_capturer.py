"""Interactive template capture tool for hotbar ability icons."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import yaml

from src.capture.screen import ScreenCapture
from src.perception.icon_detector import IconDetector


class TemplateCapturer:
    """Capture hotbar icon templates via point-and-click workflow."""

    WINDOW_NAME = "FF14 Template Capturer"

    def __init__(
        self,
        project_root: Path,
        job: str,
        batch_hotbar1: bool = False,
        slot_size: int = 40,
        slot_spacing: int = 2,
    ) -> None:
        self.project_root = project_root
        self.job = job
        self.batch_hotbar1 = batch_hotbar1
        self.slot_size = slot_size
        self.slot_spacing = slot_spacing

        self.capture = ScreenCapture(self._load_capture_config())
        self.detector = IconDetector(
            self.project_root / "training" / "templates",
            {
                "job": self.job,
                "template_size": self.slot_size,
                "slot_size": self.slot_size,
                "slot_spacing": self.slot_spacing,
            },
        )

        self._pending_click: tuple[int, int] | None = None
        self._last_frame = None
        self._done = False
        self._captured_count = 0

    def run(self) -> None:
        """Run interactive UI until user quits."""
        self.capture.start()
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)

        if self.batch_hotbar1:
            print("Batch mode enabled: click center of slot 1 on hotbar 1.")
            print("Then enter 12 comma-separated ability names (use '-' to skip).")
        else:
            print("Click a hotbar slot, then enter ability name. Press q to quit.")

        try:
            while not self._done:
                frame, _ = self.capture.get_frame()
                if frame.size == 0:
                    cv2.waitKey(10)
                    continue
                self._last_frame = frame

                display = frame.copy()
                cv2.putText(
                    display,
                    f"Captured: {self._captured_count} | FPS: {self.capture.fps:.1f} | q=quit",
                    (16, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(self.WINDOW_NAME, display)

                if self._pending_click is not None:
                    self._process_click(self._pending_click)
                    self._pending_click = None

                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    self._done = True
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()

    def _process_click(self, point: tuple[int, int]) -> None:
        if self._last_frame is None:
            return
        if self.batch_hotbar1:
            self._capture_batch_hotbar(point)
            self._done = True
        else:
            x, y = point
            roi = self._crop_slot(self._last_frame, x, y)
            if roi.size == 0:
                print("Invalid slot selection. Try again.")
                return
            ability_name = input("Ability name (or 'skip'): ").strip()
            if not ability_name or ability_name.lower() == "skip":
                return
            saved = self.detector.capture_template(roi, ability_name)
            self._captured_count += 1
            print(f"Saved template: {saved}")

    def _capture_batch_hotbar(self, point: tuple[int, int]) -> None:
        if self._last_frame is None:
            return

        names_raw = input("Enter 12 names (comma-separated, '-' to skip): ").strip()
        names = [token.strip() for token in names_raw.split(",")]
        if len(names) < 12:
            names.extend(["-"] * (12 - len(names)))
        names = names[:12]

        x0, y0 = point
        for index in range(12):
            center_x = x0 + index * (self.slot_size + self.slot_spacing)
            roi = self._crop_slot(self._last_frame, center_x, y0)
            if roi.size == 0:
                continue
            ability_name = names[index]
            if not ability_name or ability_name == "-":
                continue
            saved = self.detector.capture_template(roi, ability_name)
            self._captured_count += 1
            print(f"[{index + 1}/12] Saved {saved}")

    def _crop_slot(self, frame: Any, center_x: int, center_y: int) -> Any:
        half = self.slot_size // 2
        x1 = max(0, center_x - half)
        y1 = max(0, center_y - half)
        x2 = min(frame.shape[1], x1 + self.slot_size)
        y2 = min(frame.shape[0], y1 + self.slot_size)
        if x2 - x1 != self.slot_size or y2 - y1 != self.slot_size:
            return frame[0:0, 0:0]
        return frame[y1:y2, x1:x2].copy()

    def _load_capture_config(self) -> dict[str, Any]:
        default_config_path = self.project_root / "config" / "default.yaml"
        if not default_config_path.exists():
            return {}
        with default_config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        capture_cfg = dict(data.get("capture", {}))
        capture_cfg["target_fps"] = int(capture_cfg.get("target_fps", 15))
        return capture_cfg

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)


def main() -> None:
    """CLI entrypoint for capturing ability icon templates."""
    parser = argparse.ArgumentParser(description="Capture FF14 hotbar icon templates.")
    parser.add_argument("--job", default="unknown_job", help="Job folder name under training/templates/")
    parser.add_argument(
        "--batch-hotbar1",
        action="store_true",
        help="Capture all 12 slots from hotbar 1 after clicking slot 1 center.",
    )
    parser.add_argument("--slot-size", type=int, default=40, help="Template slot width/height in pixels")
    parser.add_argument("--slot-spacing", type=int, default=2, help="Pixels between neighboring slots")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    capturer = TemplateCapturer(
        project_root=project_root,
        job=args.job,
        batch_hotbar1=bool(args.batch_hotbar1),
        slot_size=int(args.slot_size),
        slot_spacing=int(args.slot_spacing),
    )
    capturer.run()


if __name__ == "__main__":
    main()
