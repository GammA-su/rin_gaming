"""Tests for AoE YOLO training and augmentation workflow."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import cv2
import numpy as np

from training.yolo.augment import AoEAugmentor
from training.yolo.train import AoETrainer


def _write_image(path: Path, width: int = 128, height: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (20, 30, 40)
    cv2.imwrite(str(path), image)


def _is_normalized_yolo_line(line: str) -> bool:
    parts = line.strip().split()
    if len(parts) != 5:
        return False
    try:
        _class_id = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:]]
    except ValueError:
        return False
    return (
        0.0 <= cx <= 1.0
        and 0.0 <= cy <= 1.0
        and 0.0 < bw <= 1.0
        and 0.0 < bh <= 1.0
        and (cx - bw / 2.0) >= 0.0
        and (cy - bh / 2.0) >= 0.0
        and (cx + bw / 2.0) <= 1.0
        and (cy + bh / 2.0) <= 1.0
    )


def test_dataset_preparation_handles_missing_labels_gracefully(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    train_img = dataset / "images" / "train" / "frame_0001.png"
    _write_image(train_img)

    trainer = AoETrainer(str(dataset), config={"device": "cpu"})
    summary = trainer.prepare_dataset()

    assert (dataset / "data.yaml").exists()
    assert summary["validation"]["missing"] >= 1
    assert isinstance(summary["class_balance"], dict)


def test_augmentation_produces_valid_labeled_images(tmp_path: Path) -> None:
    src_images = tmp_path / "images"
    src_labels = tmp_path / "labels"
    _write_image(src_images / "sample.png", width=160, height=120)
    src_labels.mkdir(parents=True, exist_ok=True)
    (src_labels / "sample.txt").write_text("0 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")

    augmentor = AoEAugmentor(tmp_path / "out")
    created = augmentor.augment_existing(str(src_images), str(src_labels), multiplier=2)

    assert len(created) >= 2
    for _image_path, label_path in created:
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert lines
        assert all(_is_normalized_yolo_line(line) for line in lines)


def test_synthetic_generation_creates_correctly_labeled_data(tmp_path: Path) -> None:
    background = np.zeros((240, 320, 3), dtype=np.uint8)
    background[:, :] = (30, 30, 30)

    augmentor = AoEAugmentor(tmp_path / "synthetic_out")
    created = augmentor.generate_synthetic(
        background_images=[background],
        count_per_class=1,
        classes=["circle_aoe", "cone_aoe"],
    )

    assert len(created) == 2
    for image_path, label_path in created:
        assert image_path.exists()
        lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        assert _is_normalized_yolo_line(lines[0])


def test_export_produces_valid_onnx_model(tmp_path: Path, monkeypatch) -> None:
    class DummyYOLO:
        def __init__(self, _model_path: str):
            self._model_path = _model_path

        def export(self, **kwargs):
            out = tmp_path / f"exported.{kwargs['format']}"
            out.write_bytes(b"dummy")
            return str(out)

        def predict(self, **_kwargs):
            return []

    fake_module = types.SimpleNamespace(YOLO=DummyYOLO)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_module)

    dataset = tmp_path / "dataset"
    trainer = AoETrainer(str(dataset), config={"export_formats": ["onnx"], "device": "cpu"})
    exports = trainer.export()

    assert "onnx" in exports
    assert Path(exports["onnx"]["path"]).exists()
