"""Tests for dataset collection, labeling, and stats tools."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.models.game_state import AbilityState, EntityState, GameState, JobGauge, PlayerState
from tools.dataset_collector import DatasetCollector
from tools.dataset_labeler import DatasetLabeler, YoloAnnotation
from tools.dataset_stats import DatasetStats


class _FakeCapture:
    def __init__(self, time_provider):
        self._time = time_provider
        self.frame = np.zeros((64, 96, 3), dtype=np.uint8)
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def get_frame(self):
        return self.frame.copy(), float(self._time())


def _state(ts: float) -> GameState:
    return GameState(
        timestamp=ts,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.8,
            mp_pct=0.6,
            buffs=[],
            debuffs=[],
            abilities=[
                AbilityState(
                    name="fire_iv",
                    hotbar_slot=1,
                    ready=True,
                    cooldown_remaining=0.0,
                    is_proc=False,
                )
            ],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={}),
        target=EntityState(
            name="boss",
            hp_pct=0.9,
            casting="raidwide",
            cast_progress=0.4,
            cast_remaining=2.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=[],
        ground_aoes=[],
        fight_time_sec=10.0,
        phase=1,
    )


def test_timed_capture_saves_frames_at_correct_interval(tmp_path: Path) -> None:
    clock = {"t": 0.0}
    time_provider = lambda: clock["t"]
    capture = _FakeCapture(time_provider)
    collector = DatasetCollector(
        {
            "save_dir": tmp_path / "dataset",
            "capture_instance": capture,
            "capture_interval": 2.0,
            "mode_timed": True,
            "mode_hotkey": False,
            "mode_combat": False,
            "auto_label": True,
            "state_provider": lambda _f, ts: _state(ts),
            "time_provider": time_provider,
            "beep_on_capture": False,
        }
    )

    for value in (0.0, 1.0, 2.1, 3.0, 4.2):
        clock["t"] = value
        collector.run_step(now=value)

    assert len(collector.saved_records) == 3
    assert all(record.image_path.exists() for record in collector.saved_records)


def test_hotkey_capture_responds_to_keypress(tmp_path: Path) -> None:
    clock = {"t": 0.0}
    time_provider = lambda: clock["t"]
    capture = _FakeCapture(time_provider)
    collector = DatasetCollector(
        {
            "save_dir": tmp_path / "dataset",
            "capture_instance": capture,
            "mode_timed": False,
            "mode_hotkey": True,
            "mode_combat": False,
            "state_provider": lambda _f, ts: _state(ts),
            "time_provider": time_provider,
            "beep_on_capture": False,
        }
    )

    collector.handle_hotkey("f8")
    clock["t"] = 0.1
    record = collector.run_step(now=0.1)
    assert record is not None
    assert record.mode == "hotkey"

    collector.handle_hotkey("f7")
    clock["t"] = 0.2
    burst_record = collector.run_step(now=0.2)
    assert burst_record is not None
    assert burst_record.mode == "burst"


def test_auto_label_generation_produces_valid_json(tmp_path: Path) -> None:
    clock = {"t": 1.0}
    time_provider = lambda: clock["t"]
    capture = _FakeCapture(time_provider)
    collector = DatasetCollector(
        {
            "save_dir": tmp_path / "dataset",
            "capture_instance": capture,
            "mode_timed": True,
            "mode_hotkey": False,
            "mode_combat": False,
            "auto_label": True,
            "state_provider": lambda _f, ts: _state(ts),
            "time_provider": time_provider,
            "beep_on_capture": False,
        }
    )

    saved = collector.run_step(now=1.0)
    assert saved is not None

    payload = json.loads(saved.json_path.read_text(encoding="utf-8"))
    auto_labels = payload["auto_labels"]
    assert "bar_percentages" in auto_labels
    assert "hotbar_states" in auto_labels
    assert "target_cast_text" in auto_labels
    assert auto_labels["bar_percentages"]["player_hp"] == 0.8


def test_yolo_label_format_is_correct_normalized_coordinates(tmp_path: Path) -> None:
    labeler = DatasetLabeler(
        {
            "dataset_dir": tmp_path / "dataset",
            "yolo_labels_dir": tmp_path / "yolo" / "labels",
            "yolo_images_dir": tmp_path / "yolo" / "images",
        }
    )
    line = labeler.yolo_line(class_id=0, bbox=(10, 20, 30, 60), image_shape=(100, 200, 3))
    parts = line.split()
    assert parts[0] == "0"
    coords = [float(value) for value in parts[1:]]
    assert len(coords) == 4
    assert all(0.0 <= value <= 1.0 for value in coords)

    image_path = tmp_path / "dataset" / "raw" / "sample.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), np.zeros((100, 200, 3), dtype=np.uint8))
    payload = {"yolo_annotations": [{"class_id": 0, "x1": 10, "y1": 20, "x2": 30, "y2": 60}]}
    txt = labeler.save_yolo_label_file(image_path, payload, (100, 200, 3))
    assert txt.exists()


def test_dataset_stats_calculation(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    raw_dir = dataset_root / "raw"
    enc_dir = dataset_root / "encounters" / "enc_001"
    yolo_labels = tmp_path / "yolo" / "labels"
    raw_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)
    yolo_labels.mkdir(parents=True, exist_ok=True)

    img_a = raw_dir / "a.png"
    img_b = enc_dir / "b.png"
    cv2.imwrite(str(img_a), np.zeros((20, 20, 3), dtype=np.uint8))
    cv2.imwrite(str(img_b), np.zeros((20, 20, 3), dtype=np.uint8))

    img_a.with_suffix(".json").write_text(
        json.dumps({"auto_labels": {"bar_percentages": {"player_hp": 0.9}, "target_cast_text": "raidwide"}}),
        encoding="utf-8",
    )
    img_b.with_suffix(".json").write_text(
        json.dumps({"auto_labels": {"bar_percentages": {"player_hp": 0.8}, "target_cast_text": ""}}),
        encoding="utf-8",
    )

    (yolo_labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.6 0.6 0.2 0.2\n", encoding="utf-8")
    (yolo_labels / "b.txt").write_text("0 0.4 0.4 0.2 0.2\n", encoding="utf-8")

    stats = DatasetStats({"dataset_dir": dataset_root, "yolo_labels_dir": yolo_labels}).compute()

    assert stats["total_frames_collected"] == 2
    assert stats["frames_per_encounter"]["enc_001"] == 1
    assert stats["aoe_class_distribution"]["circle_aoe"] == 2
    assert stats["aoe_class_distribution"]["cone_aoe"] == 1
    assert stats["label_completeness_percent"] == 100.0
    assert any("Need more" in rec for rec in stats["recommendations"])
