"""Benchmark OCR latency/accuracy on a chosen FF14 ROI across 100 frames."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.capture.screen import ScreenCapture
from src.perception.ocr_reader import OCRReader


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _load_labels(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle.readlines() if line.strip()]


def _normalize(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _compute_accuracy(predictions: list[str], labels: list[str]) -> float | None:
    if not labels:
        return None
    count = min(len(predictions), len(labels))
    if count == 0:
        return None
    correct = 0
    for index in range(count):
        if _normalize(predictions[index]) == _normalize(labels[index]):
            correct += 1
    return correct / float(count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OCR on live FF14 ROI capture.")
    parser.add_argument("--roi-name", default="cast_bar", help="Named ROI key from capture config rois/roi map")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to sample")
    parser.add_argument("--labels", type=Path, default=None, help="Optional text file: one expected label per line")
    parser.add_argument("--engine", default="easyocr", help="OCR engine: easyocr, paddleocr, or template")
    parser.add_argument(
        "--preprocess",
        default="light_on_dark",
        choices=["default", "light_on_dark", "dark_on_light", "number_only"],
        help="Preprocessing mode to benchmark",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    default_cfg = _load_yaml(project_root / "config" / "default.yaml")
    rois_cfg = _load_yaml(project_root / "config" / "rois.yaml")

    capture_cfg = dict(default_cfg.get("capture", {}))
    capture_cfg["rois"] = rois_cfg if isinstance(rois_cfg, dict) else default_cfg.get("roi", {})

    ocr_cfg = {
        "engine": args.engine,
        "lang": "en",
        "gpu": False,
        "preprocessing": {"scale_factor": 2.0, "threshold": 140, "morph_kernel": 2},
    }

    capture = ScreenCapture(capture_cfg)
    reader = OCRReader(ocr_cfg)
    labels = _load_labels(args.labels)

    predictions: list[str] = []
    latencies_ms: list[float] = []

    capture.start()
    try:
        collected = 0
        while collected < args.frames:
            frame, ts = capture.get_frame()
            if frame.size == 0 or ts == 0.0:
                time.sleep(0.005)
                continue

            try:
                roi = capture.get_roi(frame, args.roi_name)
            except KeyError:
                print(f"Unknown ROI '{args.roi_name}'. Available keys: {sorted(capture.rois.keys())}")
                return

            start = time.perf_counter()
            text = reader.read_text(roi, preprocess=args.preprocess)
            latency_ms = (time.perf_counter() - start) * 1000.0

            predictions.append(text)
            latencies_ms.append(latency_ms)
            collected += 1
    finally:
        capture.stop()

    accuracy = _compute_accuracy(predictions, labels)
    avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_latency = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0

    print("OCR Benchmark Results")
    print(f"frames: {len(predictions)}")
    print(f"engine: {args.engine}")
    print(f"roi: {args.roi_name}")
    print(f"avg_latency_ms: {avg_latency:.3f}")
    print(f"p95_latency_ms: {p95_latency:.3f}")
    if accuracy is None:
        print("accuracy: n/a (no labels provided)")
    else:
        print(f"accuracy: {accuracy * 100.0:.2f}%")


if __name__ == "__main__":
    main()
