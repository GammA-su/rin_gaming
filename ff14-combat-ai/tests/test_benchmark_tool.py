"""Tests for the pipeline benchmark and auto-tuning tool."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from tools.benchmark import PipelineBenchmark


def _create_dataset(root: Path) -> Path:
    dataset = root / "dataset"
    raw = dataset / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    image = np.zeros((120, 180, 3), dtype=np.uint8)
    image[:] = (15, 15, 15)
    cv2.rectangle(image, (8, 8), (44, 44), (0, 140, 255), -1)

    image_path = raw / "frame_0001.png"
    cv2.imwrite(str(image_path), image)

    payload = {
        "timestamp": 1.0,
        "auto_labels": {
            "bar_percentages": {
                "player_hp": 0.82,
                "player_mp": 0.61,
                "target_hp": 0.74,
            },
            "hotbar_states": [
                {"slot": 1, "ability": "fire_iv", "ready": True, "cooldown_remaining": 0.0, "is_proc": False}
            ],
            "target_cast_text": "Fire IV",
        },
        "yolo_annotations": [
            {"class_id": 0, "x1": 8, "y1": 8, "x2": 44, "y2": 44}
        ],
        "state": {
            "player": {"hp_pct": 0.82, "mp_pct": 0.61},
            "target": {"hp_pct": 0.74, "casting": "Fire IV"},
            "ground_aoes": [{"shape": "circle", "threatens_player": False, "time_to_resolve": None}],
        },
    }
    image_path.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")
    return dataset


def test_benchmark_runs_without_crashing_on_small_dataset(tmp_path: Path) -> None:
    dataset = _create_dataset(tmp_path)
    benchmark = PipelineBenchmark(str(dataset))
    benchmark.llm_client = None  # avoid network-dependent latency call

    accuracy = benchmark.benchmark_accuracy()
    latency = benchmark.benchmark_latency()

    assert accuracy["sample_count"] >= 1
    assert "bar_reader" in accuracy
    assert "icon_detector" in accuracy
    assert "full_loop" in latency


def test_auto_tune_produces_valid_parameter_file(tmp_path: Path) -> None:
    dataset = _create_dataset(tmp_path)
    benchmark = PipelineBenchmark(str(dataset))
    benchmark.tuned_params_path = tmp_path / "config" / "calibrated" / "tuned_params.yaml"

    tuned = benchmark.auto_tune()

    tuned_path = Path(tuned["tuned_params_path"])
    assert tuned_path.exists()
    loaded = yaml.safe_load(tuned_path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert "bar_reader" in loaded
    assert "icon_detector" in loaded


def test_report_generation_creates_markdown_file(tmp_path: Path) -> None:
    dataset = _create_dataset(tmp_path)
    benchmark = PipelineBenchmark(str(dataset))
    benchmark.reports_dir = tmp_path / "reports"

    report_path = benchmark.generate_report(
        {"Accuracy": {"sample_count": 1, "score": 0.9}},
        prefix="benchmark_test",
    )

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "# Pipeline Benchmark Report" in content
    assert "## Accuracy" in content
