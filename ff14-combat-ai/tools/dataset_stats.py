"""Dataset statistics reporter for FF14 data collection and YOLO readiness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.perception.aoe_detector import AOE_CLASSES


class DatasetStats:
    """Compute frame/label distributions and data quality recommendations."""

    def __init__(self, config: dict[str, Any] | None = None):
        cfg = dict(config or {})
        self.project_root = Path(cfg.get("project_root", Path(__file__).resolve().parents[1]))
        self.dataset_dir = Path(cfg.get("dataset_dir", self.project_root / "training" / "dataset"))
        self.yolo_labels_dir = Path(cfg.get("yolo_labels_dir", self.project_root / "training" / "yolo" / "labels"))

    def compute(self) -> dict[str, Any]:
        """Return dataset stats and recommendations."""
        frame_files = self._all_frame_paths()
        total_frames = len(frame_files)

        encounter_counts: dict[str, int] = {}
        encounters_root = self.dataset_dir / "encounters"
        if encounters_root.exists():
            for encounter_dir in sorted(encounters_root.iterdir()):
                if not encounter_dir.is_dir():
                    continue
                encounter_counts[encounter_dir.name] = len(list(encounter_dir.glob("*.png")))

        yolo_distribution = self._yolo_class_distribution()
        completeness = self._label_completeness(frame_files)

        recommendations = self._recommendations(
            total_yolo_frames=sum(yolo_distribution.values()),
            class_distribution=yolo_distribution,
            bar_frames=completeness["bar_validation_frames"],
            ocr_frames=completeness["ocr_validation_frames"],
        )

        return {
            "total_frames_collected": total_frames,
            "frames_per_encounter": encounter_counts,
            "aoe_class_distribution": yolo_distribution,
            "label_completeness_percent": completeness["label_completeness_percent"],
            "bar_validation_frames": completeness["bar_validation_frames"],
            "ocr_validation_frames": completeness["ocr_validation_frames"],
            "recommendations": recommendations,
        }

    def print_report(self) -> None:
        """Print human-readable stats report."""
        stats = self.compute()
        print(json.dumps(stats, ensure_ascii=True, indent=2))

    def _all_frame_paths(self) -> list[Path]:
        frame_files: list[Path] = []
        raw_dir = self.dataset_dir / "raw"
        if raw_dir.exists():
            frame_files.extend(sorted(raw_dir.glob("*.png")))
        encounters_dir = self.dataset_dir / "encounters"
        if encounters_dir.exists():
            frame_files.extend(sorted(encounters_dir.rglob("*.png")))
        return frame_files

    def _yolo_class_distribution(self) -> dict[str, int]:
        counts = {name: 0 for name in AOE_CLASSES.values()}
        if not self.yolo_labels_dir.exists():
            return counts

        for txt in self.yolo_labels_dir.glob("*.txt"):
            for line in txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if not parts:
                    continue
                try:
                    class_id = int(parts[0])
                except ValueError:
                    continue
                class_name = AOE_CLASSES.get(class_id)
                if class_name is not None:
                    counts[class_name] += 1
        return counts

    def _label_completeness(self, frame_files: list[Path]) -> dict[str, Any]:
        if not frame_files:
            return {
                "label_completeness_percent": 0.0,
                "bar_validation_frames": 0,
                "ocr_validation_frames": 0,
            }

        with_json = 0
        bar_frames = 0
        ocr_frames = 0
        for frame in frame_files:
            json_path = frame.with_suffix(".json")
            if not json_path.exists():
                continue
            with_json += 1
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except Exception:
                continue

            auto = payload.get("auto_labels", {}) if isinstance(payload, dict) else {}
            corrected = payload.get("corrected", {}) if isinstance(payload, dict) else {}

            bars = corrected.get("bar_percentages") or auto.get("bar_percentages") or {}
            cast_text = corrected.get("target_cast_text")
            if cast_text is None:
                cast_text = auto.get("target_cast_text")

            if isinstance(bars, dict) and bars:
                bar_frames += 1
            if isinstance(cast_text, str) and cast_text.strip():
                ocr_frames += 1

        completeness_pct = (with_json / len(frame_files)) * 100.0
        return {
            "label_completeness_percent": round(completeness_pct, 2),
            "bar_validation_frames": bar_frames,
            "ocr_validation_frames": ocr_frames,
        }

    @staticmethod
    def _recommendations(
        total_yolo_frames: int,
        class_distribution: dict[str, int],
        bar_frames: int,
        ocr_frames: int,
    ) -> list[str]:
        recs: list[str] = []
        if total_yolo_frames < 200:
            recs.append(f"Need more YOLO frames ({total_yolo_frames}/200+).")

        for class_name, count in sorted(class_distribution.items()):
            if count < 50:
                recs.append(f"Need more {class_name} samples ({count}/50+).")

        if bar_frames < 100:
            recs.append(f"Need more bar validation frames ({bar_frames}/100+).")
        if ocr_frames < 50:
            recs.append(f"Need more OCR validation frames ({ocr_frames}/50+).")
        if not recs:
            recs.append("Dataset looks healthy for initial training.")
        return recs


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Report FF14 dataset statistics")
    parser.add_argument("--dataset-dir", default=None, help="Dataset root (default training/dataset)")
    parser.add_argument("--yolo-labels-dir", default=None, help="YOLO labels dir (default training/yolo/labels)")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    cfg: dict[str, Any] = {}
    if args.dataset_dir:
        cfg["dataset_dir"] = Path(args.dataset_dir)
    if args.yolo_labels_dir:
        cfg["yolo_labels_dir"] = Path(args.yolo_labels_dir)
    DatasetStats(cfg).print_report()


if __name__ == "__main__":
    main()
