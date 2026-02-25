"""YOLOv8 training workflow for FF14 AoE detection."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import shutil
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import yaml

try:
    from training.yolo.augment import AoEAugmentor, CLASS_NAMES
except ModuleNotFoundError:  # pragma: no cover - direct script execution fallback
    from augment import AoEAugmentor, CLASS_NAMES


class AoETrainer:
    """Prepare, train, evaluate, and export AoE YOLO models."""

    def __init__(self, dataset_path: str, config: dict[str, Any]):
        self.project_root = Path(__file__).resolve().parents[2]
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.is_absolute():
            self.dataset_path = (self.project_root / self.dataset_path).resolve()

        self.config: dict[str, Any] = {
            "model_base": "yolov8n.pt",
            "epochs": 150,
            "img_size": 640,
            "batch_size": 16,
            "device": "cuda",
            "patience": 20,
            "export_formats": ["onnx", "engine"],
            **(config or {}),
        }

        self.dataset_root = self.dataset_path
        self.images_train = self.dataset_root / "images" / "train"
        self.images_val = self.dataset_root / "images" / "val"
        self.labels_train = self.dataset_root / "labels" / "train"
        self.labels_val = self.dataset_root / "labels" / "val"
        self.data_yaml_path = self.dataset_root / "data.yaml"
        self.runs_dir = self.project_root / "training" / "yolo" / "runs"
        self.best_model_path = self.project_root / "training" / "yolo" / "best.pt"
        self.eval_summary_path = self.project_root / "training" / "yolo" / "eval_summary.json"

        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def prepare_dataset(self) -> dict[str, Any]:
        """Prepare YOLO dataset structure and report class balance."""
        self._ensure_split_dataset()
        validation = self._validate_labels()
        class_balance = self._count_class_balance()
        imbalanced = self._imbalanced_classes(class_balance)

        augmentation_result: dict[str, Any] = {"applied": False, "created": 0, "classes": []}
        if imbalanced:
            augmentation_result = self._apply_augmentation_for_imbalance(imbalanced)
            class_balance = self._count_class_balance()

        self._write_data_yaml()
        summary = {
            "dataset_root": str(self.dataset_root),
            "validation": validation,
            "class_balance": class_balance,
            "imbalance_detected": imbalanced,
            "augmentation": augmentation_result,
        }
        print(json.dumps(summary, indent=2))
        return summary

    def train(self) -> dict[str, Any]:
        """Run YOLOv8 training and save/copy best weights."""
        from ultralytics import YOLO  # type: ignore

        model = YOLO(str(self.config["model_base"]))
        result = model.train(
            data=str(self.data_yaml_path),
            epochs=int(self.config["epochs"]),
            imgsz=int(self.config["img_size"]),
            batch=int(self.config["batch_size"]),
            device=str(self.config["device"]),
            patience=int(self.config["patience"]),
            project=str(self.runs_dir),
            name="aoe_train",
        )
        _ = result

        best_path = None
        trainer = getattr(model, "trainer", None)
        if trainer is not None:
            best_attr = getattr(trainer, "best", None)
            if best_attr:
                best_path = Path(best_attr)

        if best_path and best_path.exists():
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_path, self.best_model_path)

        payload = {
            "best_weights": str(best_path) if best_path else None,
            "best_copied_to": str(self.best_model_path) if self.best_model_path.exists() else None,
        }
        print(json.dumps(payload, indent=2))
        return payload

    def evaluate(self) -> dict[str, Any]:
        """Run validation metrics, confusion matrix output, and speed benchmark."""
        from ultralytics import YOLO  # type: ignore

        model_path = self.best_model_path if self.best_model_path.exists() else Path(self.config["model_base"])
        model = YOLO(str(model_path))
        val = model.val(
            data=str(self.data_yaml_path),
            imgsz=int(self.config["img_size"]),
            device=str(self.config["device"]),
        )

        metrics = getattr(val, "results_dict", {}) or {}
        class_precision = self._extract_metric_map(val, "p")
        class_recall = self._extract_metric_map(val, "r")
        confusion = self._serialize_confusion_matrix(getattr(val, "confusion_matrix", None))
        speed = self._benchmark_inference_speed(model, limit=30)

        summary = {
            "model": str(model_path),
            "metrics": {
                "map50": self._safe_float(metrics.get("metrics/mAP50(B)", metrics.get("metrics/mAP50"))),
                "map50_95": self._safe_float(metrics.get("metrics/mAP50-95(B)", metrics.get("metrics/mAP50-95"))),
                "precision": self._safe_float(metrics.get("metrics/precision(B)", metrics.get("metrics/precision"))),
                "recall": self._safe_float(metrics.get("metrics/recall(B)", metrics.get("metrics/recall"))),
            },
            "per_class_precision": class_precision,
            "per_class_recall": class_recall,
            "confusion_matrix": confusion,
            "inference_benchmark": speed,
            "worst_predictions": self._identify_worst_predictions(model, limit=15),
        }
        self.eval_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary

    def export(self) -> dict[str, Any]:
        """Export best model to requested formats and benchmark each artifact."""
        from ultralytics import YOLO  # type: ignore

        model_path = self.best_model_path if self.best_model_path.exists() else Path(self.config["model_base"])
        model = YOLO(str(model_path))
        formats = list(self.config.get("export_formats", ["onnx"]))

        exports: dict[str, Any] = {}
        for export_format in formats:
            kwargs: dict[str, Any] = {
                "format": str(export_format),
                "imgsz": int(self.config["img_size"]),
            }
            if export_format == "onnx":
                kwargs["dynamic"] = True
            export_path = model.export(**kwargs)
            benchmark = self._benchmark_exported_model(str(export_path))
            exports[str(export_format)] = {
                "path": str(export_path),
                "benchmark": benchmark,
            }

        print(json.dumps({"exports": exports}, indent=2))
        return exports

    def _ensure_split_dataset(self) -> None:
        self.images_train.mkdir(parents=True, exist_ok=True)
        self.images_val.mkdir(parents=True, exist_ok=True)
        self.labels_train.mkdir(parents=True, exist_ok=True)
        self.labels_val.mkdir(parents=True, exist_ok=True)

        # If already split with data, keep as-is.
        if any(self.images_train.glob("*")) and any(self.labels_train.glob("*.txt")):
            return

        flat_images = self._flat_image_pool()
        if not flat_images:
            return

        random.Random(42).shuffle(flat_images)
        val_count = max(1, int(len(flat_images) * 0.2)) if len(flat_images) >= 5 else max(0, len(flat_images) // 5)
        val_stems = {img.stem for img in flat_images[:val_count]}

        for image in flat_images:
            label = self._find_label_for_image(image)
            if label is None:
                continue
            split = "val" if image.stem in val_stems else "train"
            img_dst = (self.images_val if split == "val" else self.images_train) / image.name
            lbl_dst = (self.labels_val if split == "val" else self.labels_train) / f"{image.stem}.txt"
            shutil.copy2(image, img_dst)
            shutil.copy2(label, lbl_dst)

    def _flat_image_pool(self) -> list[Path]:
        roots = [
            self.dataset_root / "images",
            self.dataset_root / "raw_images",
        ]
        pool: list[Path] = []
        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    if path.parent.name in {"train", "val"}:
                        continue
                    pool.append(path)
        return sorted(pool)

    def _find_label_for_image(self, image_path: Path) -> Path | None:
        candidates = [
            self.dataset_root / "labels" / f"{image_path.stem}.txt",
            self.dataset_root / "raw_labels" / f"{image_path.stem}.txt",
            image_path.with_suffix(".txt"),
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _validate_labels(self) -> dict[str, Any]:
        ok = 0
        invalid = 0
        missing = 0
        invalid_files: list[str] = []

        for image_path in self._iter_split_images():
            label_path = self._label_path_for_split_image(image_path)
            if not label_path.exists():
                missing += 1
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                invalid += 1
                invalid_files.append(str(label_path))
                continue
            if self._label_file_valid(label_path, image.shape[1], image.shape[0]):
                ok += 1
            else:
                invalid += 1
                invalid_files.append(str(label_path))

        return {
            "ok": ok,
            "invalid": invalid,
            "missing": missing,
            "invalid_files": invalid_files[:20],
        }

    def _label_file_valid(self, path: Path, width: int, height: int) -> bool:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return False

        if not lines:
            return False

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                return False
            try:
                class_id = int(parts[0])
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
            except ValueError:
                return False
            if class_id < 0 or class_id >= len(CLASS_NAMES):
                return False
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                return False
            if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                return False
            if (cx - bw / 2.0) < 0.0 or (cy - bh / 2.0) < 0.0:
                return False
            if (cx + bw / 2.0) > 1.0 or (cy + bh / 2.0) > 1.0:
                return False
        return width > 0 and height > 0

    def _count_class_balance(self) -> dict[str, int]:
        counts: Counter[int] = Counter()
        for label_file in list(self.labels_train.glob("*.txt")) + list(self.labels_val.glob("*.txt")):
            for line in label_file.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    class_id = int(parts[0])
                except ValueError:
                    continue
                counts[class_id] += 1
        return {CLASS_NAMES[idx]: int(counts.get(idx, 0)) for idx in range(len(CLASS_NAMES))}

    def _imbalanced_classes(self, class_balance: dict[str, int]) -> list[str]:
        values = [count for count in class_balance.values() if count > 0]
        if not values:
            return []
        target = max(values)
        if target <= 0:
            return []
        cutoff = max(8, int(target * 0.5))
        return [name for name, count in class_balance.items() if count < cutoff]

    def _apply_augmentation_for_imbalance(self, class_names: list[str]) -> dict[str, Any]:
        class_ids = {CLASS_NAMES.index(name) for name in class_names}
        augmentor = AoEAugmentor(self.dataset_root)
        created = augmentor.augment_existing(
            images_dir=str(self.images_train),
            labels_dir=str(self.labels_train),
            multiplier=2,
            include_classes=class_ids,
        )
        for image_path, label_path in created:
            shutil.copy2(image_path, self.images_train / image_path.name)
            shutil.copy2(label_path, self.labels_train / label_path.name)

        return {"applied": bool(created), "created": len(created), "classes": class_names}

    def _write_data_yaml(self) -> None:
        payload: dict[str, Any] = {
            "path": str(self.dataset_root),
            "train": "images/train",
            "val": "images/val",
            "nc": len(CLASS_NAMES),
            "names": CLASS_NAMES,
        }
        self.data_yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    def _iter_split_images(self) -> list[Path]:
        paths = list(self.images_train.glob("*")) + list(self.images_val.glob("*"))
        return sorted(
            [
                p
                for p in paths
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
        )

    def _label_path_for_split_image(self, image_path: Path) -> Path:
        if image_path.parent.name == "train":
            return self.labels_train / f"{image_path.stem}.txt"
        return self.labels_val / f"{image_path.stem}.txt"

    def _extract_metric_map(self, val_result: Any, field_name: str) -> dict[str, float]:
        box = getattr(val_result, "box", None)
        values = getattr(box, field_name, None)
        if values is None:
            return {}
        try:
            iterable = list(values.tolist() if hasattr(values, "tolist") else values)
        except TypeError:
            return {}
        output: dict[str, float] = {}
        for idx, score in enumerate(iterable[: len(CLASS_NAMES)]):
            output[CLASS_NAMES[idx]] = self._safe_float(score)
        return output

    def _serialize_confusion_matrix(self, confusion: Any) -> list[list[float]]:
        matrix = getattr(confusion, "matrix", None)
        if matrix is None:
            return []
        if hasattr(matrix, "tolist"):
            try:
                return [[self._safe_float(value) for value in row] for row in matrix.tolist()]
            except Exception:
                return []
        return []

    def _benchmark_inference_speed(self, model: Any, limit: int = 30) -> dict[str, float]:
        images = self._iter_split_images()[: max(1, limit)]
        if not images:
            return {"samples": 0, "avg_ms": 0.0, "fps": 0.0}

        timings_ms: list[float] = []
        for image in images:
            start = time.perf_counter()
            _ = model.predict(
                source=str(image),
                imgsz=int(self.config["img_size"]),
                device=str(self.config["device"]),
                verbose=False,
            )
            timings_ms.append((time.perf_counter() - start) * 1000.0)

        avg_ms = sum(timings_ms) / len(timings_ms)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        return {"samples": len(timings_ms), "avg_ms": round(avg_ms, 3), "fps": round(fps, 2)}

    def _identify_worst_predictions(self, model: Any, limit: int = 15) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for image in self._iter_split_images()[:50]:
            try:
                results = model.predict(
                    source=str(image),
                    imgsz=int(self.config["img_size"]),
                    device=str(self.config["device"]),
                    verbose=False,
                )
            except Exception:
                continue

            max_conf = 0.0
            box_count = 0
            if results:
                result = results[0]
                boxes = getattr(result, "boxes", None)
                confs = getattr(boxes, "conf", None) if boxes is not None else None
                if confs is not None:
                    conf_list = confs.tolist() if hasattr(confs, "tolist") else list(confs)
                    if conf_list:
                        max_conf = max(float(value) for value in conf_list)
                        box_count = len(conf_list)

            candidates.append(
                {
                    "image": str(image),
                    "max_confidence": round(float(max_conf), 4),
                    "predicted_boxes": int(box_count),
                }
            )

        candidates.sort(key=lambda item: (item["max_confidence"], item["predicted_boxes"]))
        return candidates[: max(1, int(limit))]

    def _benchmark_exported_model(self, model_path: str) -> dict[str, float]:
        from ultralytics import YOLO  # type: ignore

        sample = self._iter_split_images()[:1]
        sample_path = None
        cleanup_temp = False
        if sample:
            sample_path = sample[0]
        else:
            sample_path = self.dataset_root / "_bench_sample.png"
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            dummy = np.zeros((int(self.config["img_size"]), int(self.config["img_size"]), 3), dtype=np.uint8)
            cv2.imwrite(str(sample_path), dummy)
            cleanup_temp = True

        try:
            exported_model = YOLO(model_path)
            timings: list[float] = []
            for _ in range(5):
                start = time.perf_counter()
                _ = exported_model.predict(source=str(sample_path), verbose=False, device=str(self.config["device"]))
                timings.append((time.perf_counter() - start) * 1000.0)
            avg_ms = sum(timings) / len(timings)
            return {"samples": len(timings), "avg_ms": round(avg_ms, 3), "fps": round(1000.0 / avg_ms, 2)}
        except Exception:
            return {"samples": 0, "avg_ms": 0.0, "fps": 0.0}
        finally:
            if cleanup_temp and sample_path and sample_path.exists():
                sample_path.unlink(missing_ok=True)

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0


def _load_backgrounds(dataset_root: Path) -> list[Path]:
    backgrounds_dir = dataset_root / "backgrounds"
    if not backgrounds_dir.exists():
        return []
    return sorted(
        [
            p
            for p in backgrounds_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
    )


def _default_dataset_path() -> str:
    root = Path(__file__).resolve().parents[2]
    return str(root / "training" / "yolo" / "dataset")


def main() -> None:
    parser = argparse.ArgumentParser(description="FF14 AoE YOLO trainer runner.")
    parser.add_argument("--dataset-path", default=_default_dataset_path())
    parser.add_argument("--prepare", action="store_true", help="Organize and validate dataset.")
    parser.add_argument("--augment", action="store_true", help="Run augmentation/synthetic generation step.")
    parser.add_argument("--train", action="store_true", help="Train YOLO model.")
    parser.add_argument("--eval", action="store_true", help="Evaluate trained model.")
    parser.add_argument("--export", action="store_true", help="Export to ONNX/TensorRT.")
    parser.add_argument("--model-base", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument(
        "--export-formats",
        default="onnx,engine",
        help="Comma-separated list, e.g. onnx,engine",
    )
    parser.add_argument("--synthetic-count-per-class", type=int, default=50)
    args = parser.parse_args()

    config = {
        "model_base": args.model_base,
        "epochs": int(args.epochs),
        "img_size": int(args.img_size),
        "batch_size": int(args.batch_size),
        "device": str(args.device),
        "patience": int(args.patience),
        "export_formats": [fmt.strip() for fmt in str(args.export_formats).split(",") if fmt.strip()],
    }
    trainer = AoETrainer(dataset_path=str(args.dataset_path), config=config)

    if args.prepare:
        trainer.prepare_dataset()

    if args.augment:
        augmentor = AoEAugmentor(trainer.dataset_root)
        created = augmentor.augment_existing(
            images_dir=str(trainer.images_train),
            labels_dir=str(trainer.labels_train),
            multiplier=3,
        )
        for image_path, label_path in created:
            shutil.copy2(image_path, trainer.images_train / image_path.name)
            shutil.copy2(label_path, trainer.labels_train / label_path.name)
        backgrounds = _load_backgrounds(trainer.dataset_root)
        synthetic = []
        if backgrounds:
            synthetic = augmentor.generate_synthetic(
                backgrounds,
                count_per_class=max(1, int(args.synthetic_count_per_class)),
            )
            for image_path, label_path in synthetic:
                shutil.copy2(image_path, trainer.images_train / image_path.name)
                shutil.copy2(label_path, trainer.labels_train / label_path.name)
        print(json.dumps({"augmented": len(created), "synthetic": len(synthetic)}, indent=2))

    if args.train:
        trainer.train()
    if args.eval:
        trainer.evaluate()
    if args.export:
        trainer.export()

    if not any((args.prepare, args.augment, args.train, args.eval, args.export)):
        parser.print_help()


if __name__ == "__main__":
    main()
