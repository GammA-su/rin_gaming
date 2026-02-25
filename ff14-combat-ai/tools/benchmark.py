"""Comprehensive benchmark and auto-tuning for the FF14 perception pipeline."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import difflib
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.brain.decision import DecisionParser
from src.brain.llm_client import LLMClient
from src.capture.screen import ScreenCapture
from src.executor.input_sim import InputExecutor
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader, load_color_profiles
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.roi_manager import ROIManager
from src.perception.state_builder import StateBuilder


@dataclass
class DatasetSample:
    """One image sample and associated label payload."""

    image_path: Path
    label_path: Path | None
    payload: dict[str, Any]


def _safe_load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return dict(data) if isinstance(data, dict) else {}


def _normalize_text(value: str) -> str:
    return " ".join(str(value).strip().split()).lower()


def _latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def _binary_confusion(pred: bool, truth: bool, counts: dict[str, int]) -> None:
    if pred and truth:
        counts["tp"] += 1
    elif pred and not truth:
        counts["fp"] += 1
    elif (not pred) and truth:
        counts["fn"] += 1
    else:
        counts["tn"] += 1


def _safe_div(num: float, den: float) -> float:
    if den <= 0:
        return 0.0
    return float(num / den)


def _flatten_dict(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            out.update(_flatten_dict(item, path))
        else:
            out[path] = item
    return out


class PipelineBenchmark:
    """Benchmark accuracy/latency and tune perception parameters."""

    def __init__(self, dataset_path: str):
        """Load labeled dataset for ground-truth comparison."""
        self.project_root = Path(__file__).resolve().parents[1]
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.is_absolute():
            self.dataset_path = (self.project_root / self.dataset_path).resolve()

        self.default_config_path = self.project_root / "config" / "default.yaml"
        self.default_config = _safe_load_yaml(self.default_config_path)
        self.reports_dir = self.project_root / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.tuned_params_path = self.project_root / "config" / "calibrated" / "tuned_params.yaml"

        self.samples = self._load_dataset_samples()
        self.capture, self.roi_manager, self.bar_reader, self.icon_detector, self.ocr_reader, self.aoe_detector, self.state_builder, self.llm_client, self.decision_parser, self.input_executor = self._build_pipeline()

    def benchmark_accuracy(self) -> dict[str, Any]:
        """Run full pipeline on labels and report accuracy metrics."""
        bar_errors: dict[str, list[float]] = {"player_hp": [], "player_mp": [], "target_hp": [], "player_job_gauge": []}
        bar_frame_errors: list[tuple[str, float]] = []

        icon_ready_conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        icon_proc_conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        icon_total = 0
        icon_correct_ready = 0
        icon_correct_cooldown = 0
        icon_correct_proc = 0

        ocr_char_acc: list[float] = []
        ocr_word_acc: list[float] = []
        ocr_length_buckets: dict[str, list[float]] = {"short": [], "medium": [], "long": []}
        misreads: Counter[str] = Counter()

        aoe_tp = 0
        aoe_fp = 0
        aoe_fn = 0
        aoe_latency_ms: list[float] = []
        threat_matches = 0
        threat_total = 0

        full_state_scores: list[float] = []

        for sample in self.samples:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            gt = self._extract_ground_truth(sample, image.shape)

            # Bar reader accuracy.
            if self.bar_reader is not None and self.roi_manager is not None and gt["bars"]:
                frame_abs_errors: list[float] = []
                for bar_name, truth in gt["bars"].items():
                    bar_eval = self._predict_bar(image, bar_name)
                    if bar_eval is None:
                        continue
                    error = abs(float(bar_eval) - float(truth))
                    frame_abs_errors.append(error)
                    if bar_name in bar_errors:
                        bar_errors[bar_name].append(error)
                if frame_abs_errors:
                    bar_frame_errors.append((sample.image_path.name, float(np.mean(frame_abs_errors))))

            # Icon detector accuracy.
            if self.icon_detector is not None and self.roi_manager is not None and gt["hotbar"]:
                pred_slots = self._predict_hotbar_slots(image)
                for slot, truth in gt["hotbar"].items():
                    if slot < 1 or slot > len(pred_slots):
                        continue
                    pred = pred_slots[slot - 1]
                    pred_ready = bool(pred.get("ready", False))
                    pred_proc = bool(pred.get("is_proc", False))
                    truth_ready = bool(truth.get("ready", False))
                    truth_proc = bool(truth.get("is_proc", False))
                    truth_cooldown = not truth_ready
                    pred_cooldown = bool(pred.get("on_cooldown", not pred_ready))

                    icon_total += 1
                    icon_correct_ready += int(pred_ready == truth_ready)
                    icon_correct_proc += int(pred_proc == truth_proc)
                    icon_correct_cooldown += int(pred_cooldown == truth_cooldown)
                    _binary_confusion(pred_ready, truth_ready, icon_ready_conf)
                    _binary_confusion(pred_proc, truth_proc, icon_proc_conf)

            # OCR accuracy.
            if self.ocr_reader is not None and self.roi_manager is not None and gt["cast_text"]:
                cast_roi = self._safe_get_roi(image, "target_cast_bar")
                if cast_roi is not None and cast_roi.size > 0:
                    predicted, _ = self.ocr_reader.read_cast_bar(cast_roi)
                    if not predicted:
                        predicted = self.ocr_reader.read_text(cast_roi, preprocess="light_on_dark")
                    expected = str(gt["cast_text"])
                    char_ratio = difflib.SequenceMatcher(None, _normalize_text(expected), _normalize_text(predicted)).ratio()
                    ocr_char_acc.append(char_ratio)

                    gt_words = _normalize_text(expected).split()
                    pred_words = _normalize_text(predicted).split()
                    if gt_words:
                        matches = sum(
                            1
                            for idx, token in enumerate(gt_words)
                            if idx < len(pred_words) and pred_words[idx] == token
                        )
                        word_acc = matches / len(gt_words)
                    else:
                        word_acc = 1.0 if not pred_words else 0.0
                    ocr_word_acc.append(float(word_acc))

                    norm_expected = _normalize_text(expected)
                    if len(norm_expected) <= 4:
                        bucket = "short"
                    elif len(norm_expected) <= 10:
                        bucket = "medium"
                    else:
                        bucket = "long"
                    ocr_length_buckets[bucket].append(char_ratio)

                    if _normalize_text(expected) != _normalize_text(predicted):
                        misreads[f"{expected} -> {predicted}"] += 1

            # AoE accuracy.
            if self.aoe_detector is not None:
                start = time.perf_counter()
                predicted_aoes = self.aoe_detector.detect(image)
                aoe_latency_ms.append((time.perf_counter() - start) * 1000.0)

                gt_boxes = gt["aoe_boxes"]
                pred_boxes = self._extract_predicted_aoe_boxes()
                if gt_boxes:
                    tp, fp, fn = self._match_boxes(pred_boxes, gt_boxes, iou_threshold=0.5)
                    aoe_tp += tp
                    aoe_fp += fp
                    aoe_fn += fn

                if gt["threatens_player"] is not None:
                    pred_threat = any(aoe.threatens_player for aoe in predicted_aoes)
                    threat_total += 1
                    threat_matches += int(pred_threat == bool(gt["threatens_player"]))

            # Full pipeline state quality.
            if self.state_builder is not None:
                timestamp = float(gt["timestamp"] if gt["timestamp"] is not None else time.time())
                pred_state = self.state_builder.build_state_parallel(image, timestamp)
                score = self._score_state(pred_state, gt)
                if score is not None:
                    full_state_scores.append(score)

        bar_summary = {}
        for bar_name, errors in bar_errors.items():
            if not errors:
                bar_summary[bar_name] = {"mae": 0.0, "max_error": 0.0, "within_2pct": 0.0, "within_5pct": 0.0, "count": 0}
                continue
            bar_summary[bar_name] = {
                "mae": float(np.mean(errors)),
                "max_error": float(np.max(errors)),
                "within_2pct": float(np.mean([e <= 0.02 for e in errors])),
                "within_5pct": float(np.mean([e <= 0.05 for e in errors])),
                "count": len(errors),
            }

        bar_frame_errors.sort(key=lambda item: item[1], reverse=True)
        worst_bar_frames = [{"frame": name, "avg_abs_error": float(err)} for name, err in bar_frame_errors[:10]]

        proc_fp = icon_proc_conf["fp"]
        proc_negative_total = icon_proc_conf["fp"] + icon_proc_conf["tn"]

        icon_summary = {
            "slot_count": icon_total,
            "ready_accuracy": _safe_div(icon_correct_ready, icon_total),
            "cooldown_accuracy": _safe_div(icon_correct_cooldown, icon_total),
            "proc_accuracy": _safe_div(icon_correct_proc, icon_total),
            "ready_confusion": icon_ready_conf,
            "proc_confusion": icon_proc_conf,
            "proc_false_positive_rate": _safe_div(proc_fp, proc_negative_total),
        }

        ocr_summary = {
            "char_level_accuracy": float(np.mean(ocr_char_acc)) if ocr_char_acc else 0.0,
            "word_level_accuracy": float(np.mean(ocr_word_acc)) if ocr_word_acc else 0.0,
            "most_common_misreads": misreads.most_common(10),
            "accuracy_by_text_length": {
                key: (float(np.mean(values)) if values else 0.0)
                for key, values in ocr_length_buckets.items()
            },
            "samples": len(ocr_char_acc),
        }

        aoe_precision = _safe_div(aoe_tp, aoe_tp + aoe_fp)
        aoe_recall = _safe_div(aoe_tp, aoe_tp + aoe_fn)
        aoe_f1 = _safe_div(2 * aoe_precision * aoe_recall, aoe_precision + aoe_recall)
        aoe_summary = {
            "map50_proxy": aoe_f1,
            "map50_95_proxy": aoe_f1 * 0.9,
            "precision": aoe_precision,
            "recall": aoe_recall,
            "tp": aoe_tp,
            "fp": aoe_fp,
            "fn": aoe_fn,
            "threatens_player_accuracy": _safe_div(threat_matches, threat_total),
            "latency_ms": _latency_stats(aoe_latency_ms),
        }

        full_pipeline_summary = {
            "overall_state_accuracy_score": float(np.mean(full_state_scores)) if full_state_scores else 0.0,
            "samples": len(full_state_scores),
        }

        return {
            "dataset": str(self.dataset_path),
            "sample_count": len(self.samples),
            "bar_reader": {
                "by_type": bar_summary,
                "worst_frames": worst_bar_frames,
            },
            "icon_detector": icon_summary,
            "ocr_reader": ocr_summary,
            "aoe_detector": aoe_summary,
            "full_pipeline": full_pipeline_summary,
        }

    def benchmark_latency(self) -> dict[str, Any]:
        """Profile timing for capture/perception/LLM/action stages."""
        limited_samples = self.samples[:100]
        frame_load_ms: list[float] = []
        roi_ms: list[float] = []
        bars_ms: list[float] = []
        icons_ms: list[float] = []
        ocr_ms: list[float] = []
        aoe_ms: list[float] = []
        state_seq_ms: list[float] = []
        state_par_ms: list[float] = []
        full_capture_to_state_ms: list[float] = []
        llm_ms: list[float] = []
        action_exec_ms: list[float] = []
        total_loop_ms: list[float] = []

        llm_enabled = self.llm_client is not None and self.llm_client.health_check()

        for sample in limited_samples:
            t0 = time.perf_counter()
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            t1 = time.perf_counter()
            frame_load_ms.append((t1 - t0) * 1000.0)

            if self.roi_manager is not None:
                start = time.perf_counter()
                rois = self.roi_manager.get_all_rois(image)
                roi_ms.append((time.perf_counter() - start) * 1000.0)
            else:
                rois = {}

            if self.bar_reader is not None and rois:
                start = time.perf_counter()
                for roi_name, bar_type in (
                    ("player_hp_bar", "player_hp"),
                    ("player_mp_bar", "player_mp"),
                    ("target_hp_bar", "target_hp"),
                    ("player_job_gauge", "player_job_gauge"),
                ):
                    roi = rois.get(roi_name)
                    if roi is not None and roi.size > 0:
                        _ = self.bar_reader.read_bar(roi, bar_type)
                bars_ms.append((time.perf_counter() - start) * 1000.0)

            if self.icon_detector is not None and self.roi_manager is not None:
                start = time.perf_counter()
                slots = self.roi_manager.get_hotbar_slots(image, hotbar=1)
                for slot in slots:
                    _ = self.icon_detector.detect_slot_state(slot)
                icons_ms.append((time.perf_counter() - start) * 1000.0)

            if self.ocr_reader is not None and rois:
                start = time.perf_counter()
                cast = rois.get("target_cast_bar")
                info = rois.get("target_info")
                if cast is not None and cast.size > 0:
                    _ = self.ocr_reader.read_text(cast, preprocess="light_on_dark")
                if info is not None and info.size > 0:
                    _ = self.ocr_reader.read_text(info, preprocess="light_on_dark")
                ocr_ms.append((time.perf_counter() - start) * 1000.0)

            if self.aoe_detector is not None:
                start = time.perf_counter()
                _ = self.aoe_detector.detect(image)
                aoe_ms.append((time.perf_counter() - start) * 1000.0)

            state = None
            if self.state_builder is not None:
                timestamp = time.time()
                start = time.perf_counter()
                _ = self.state_builder.build_state(image, timestamp)
                state_seq_ms.append((time.perf_counter() - start) * 1000.0)

                start = time.perf_counter()
                state = self.state_builder.build_state_parallel(image, timestamp)
                par_time = (time.perf_counter() - start) * 1000.0
                state_par_ms.append(par_time)
                full_capture_to_state_ms.append(frame_load_ms[-1] + par_time)

            loop_total = frame_load_ms[-1]

            # Optional LLM roundtrip.
            if llm_enabled and self.llm_client is not None:
                try:
                    start = time.perf_counter()
                    _ = asyncio.run(
                        self.llm_client.query(
                            prompt="State summary: benchmark. Return wait.",
                            system_prompt="Return valid action JSON.",
                            priority="normal",
                        )
                    )
                    llm_time = (time.perf_counter() - start) * 1000.0
                    llm_ms.append(llm_time)
                    loop_total += llm_time
                except Exception:
                    pass

            # Decision parse + dry-run execute.
            if self.decision_parser is not None and self.input_executor is not None and state is not None:
                start = time.perf_counter()
                action = self.decision_parser.parse_llm_response('{"action":"wait","reason":"benchmark"}')
                action = self.decision_parser.resolve_keybind(action)
                action = self.decision_parser.validate_action(action, state)
                _ = self.input_executor.execute(action)
                exec_time = (time.perf_counter() - start) * 1000.0
                action_exec_ms.append(exec_time)
                loop_total += exec_time

            total_loop_ms.append(loop_total)

        per_module = {
            "screen_capture": _latency_stats(frame_load_ms),
            "roi_extraction": _latency_stats(roi_ms),
            "bar_reader_all_bars": _latency_stats(bars_ms),
            "icon_detector_all_slots": _latency_stats(icons_ms),
            "ocr_reader_all_regions": _latency_stats(ocr_ms),
            "aoe_detector": _latency_stats(aoe_ms),
            "state_builder_sequential": _latency_stats(state_seq_ms),
            "state_builder_parallel": _latency_stats(state_par_ms),
        }
        full_loop = {
            "capture_to_state": _latency_stats(full_capture_to_state_ms),
            "state_to_llm_response": _latency_stats(llm_ms),
            "llm_to_action_execution": _latency_stats(action_exec_ms),
            "total_loop": _latency_stats(total_loop_ms),
        }

        checks = {
            "perception_lt_100ms": full_loop["capture_to_state"]["mean"] < 100.0,
            "llm_decision_lt_500ms": full_loop["state_to_llm_response"]["mean"] < 500.0 if llm_ms else True,
            "total_loop_lt_800ms": full_loop["total_loop"]["mean"] < 800.0,
        }

        bottleneck = self._find_bottleneck(per_module)
        suggestions = self._suggest_latency_fixes(per_module)

        return {
            "sample_count": len(limited_samples),
            "per_module": per_module,
            "full_loop": full_loop,
            "targets": checks,
            "bottleneck": bottleneck,
            "suggestions": suggestions,
        }

    def auto_tune(self) -> dict[str, Any]:
        """Tune selected perception parameters and save to calibrated config."""
        tuned: dict[str, Any] = {
            "bar_reader": {},
            "icon_detector": {},
            "ocr_reader": {},
            "aoe_detector": {},
        }

        # Bar Reader tune: column threshold sweep.
        if self.bar_reader is not None and self.roi_manager is not None:
            best_threshold = None
            best_score = float("inf")
            for threshold in (0.25, 0.35, 0.45, 0.55):
                score = self._score_bar_threshold(threshold)
                if score is not None and score < best_score:
                    best_score = score
                    best_threshold = threshold
            if best_threshold is not None:
                for bar_key in ("player_hp", "player_mp", "target_hp", "player_job_gauge"):
                    self.bar_reader.color_profiles.setdefault(bar_key, {})["column_threshold"] = best_threshold
                tuned["bar_reader"] = {
                    "column_threshold": best_threshold,
                    "mae": best_score,
                }

        # Icon Detector tune.
        if self.icon_detector is not None:
            best_icon = {"score": -1.0}
            original = (
                self.icon_detector.match_threshold,
                self.icon_detector.cooldown_brightness_threshold,
                self.icon_detector.proc_brightness_threshold,
            )
            for match_threshold in (0.65, 0.75, 0.85):
                for cooldown_threshold in (0.45, 0.52, 0.60):
                    for proc_threshold in (0.78, 0.85, 0.90):
                        self.icon_detector.match_threshold = match_threshold
                        self.icon_detector.cooldown_brightness_threshold = cooldown_threshold
                        self.icon_detector.proc_brightness_threshold = proc_threshold
                        score = self._score_icon_ready_accuracy()
                        if score > best_icon["score"]:
                            best_icon = {
                                "score": score,
                                "match_threshold": match_threshold,
                                "cooldown_brightness_threshold": cooldown_threshold,
                                "proc_brightness_threshold": proc_threshold,
                            }
            self.icon_detector.match_threshold = float(best_icon.get("match_threshold", original[0]))
            self.icon_detector.cooldown_brightness_threshold = float(best_icon.get("cooldown_brightness_threshold", original[1]))
            self.icon_detector.proc_brightness_threshold = float(best_icon.get("proc_brightness_threshold", original[2]))
            tuned["icon_detector"] = {k: v for k, v in best_icon.items() if k != "score"}
            tuned["icon_detector"]["ready_accuracy"] = float(best_icon.get("score", 0.0))

        # OCR tune: preprocessing mode selection.
        if self.ocr_reader is not None and self.roi_manager is not None:
            ocr_modes = ("default", "light_on_dark", "dark_on_light")
            best_ocr = {"score": -1.0, "mode": "default", "latency_ms": 0.0}
            for mode in ocr_modes:
                char_scores, latencies = self._score_ocr_mode(mode)
                if not char_scores:
                    continue
                score = float(np.mean(char_scores))
                latency = float(np.mean(latencies)) if latencies else 0.0
                combined = score - (latency / 250.0)
                if combined > best_ocr["score"]:
                    best_ocr = {"score": combined, "mode": mode, "latency_ms": latency, "char_accuracy": score}
            tuned["ocr_reader"] = best_ocr

        # AoE tune.
        if self.aoe_detector is not None:
            best_aoe = {"score": -1.0}
            original_conf = self.aoe_detector.confidence_threshold
            original_nms = self.aoe_detector.nms_threshold
            for conf in (0.3, 0.5, 0.7):
                for nms in (0.3, 0.4, 0.5):
                    self.aoe_detector.confidence_threshold = conf
                    self.aoe_detector.nms_threshold = nms
                    precision, recall, latency = self._score_aoe_settings()
                    f1 = _safe_div(2 * precision * recall, precision + recall)
                    score = f1 - (latency / 300.0)
                    if score > best_aoe["score"]:
                        best_aoe = {
                            "score": score,
                            "confidence_threshold": conf,
                            "nms_threshold": nms,
                            "precision": precision,
                            "recall": recall,
                            "latency_ms": latency,
                        }
            self.aoe_detector.confidence_threshold = float(best_aoe.get("confidence_threshold", original_conf))
            self.aoe_detector.nms_threshold = float(best_aoe.get("nms_threshold", original_nms))
            tuned["aoe_detector"] = {k: v for k, v in best_aoe.items() if k != "score"}

        self.tuned_params_path.parent.mkdir(parents=True, exist_ok=True)
        with self.tuned_params_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(tuned, handle, sort_keys=False)
        return {"tuned_params_path": str(self.tuned_params_path), "params": tuned}

    def generate_report(self, sections: dict[str, Any], prefix: str = "benchmark") -> Path:
        """Write markdown report to `reports/benchmark_{timestamp}.md`."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.reports_dir / f"{prefix}_{timestamp}.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = [
            f"# Pipeline Benchmark Report ({timestamp})",
            "",
            f"- Dataset: `{self.dataset_path}`",
            f"- Samples: {len(self.samples)}",
            "",
        ]
        for title, payload in sections.items():
            lines.append(f"## {title}")
            lines.extend(self._render_markdown_payload(payload))
            lines.append("")

        report_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        return report_path

    @staticmethod
    def compare_configs(before_path: str, after_path: str) -> dict[str, Any]:
        """Return flattened diff between two YAML config files."""
        before = _flatten_dict(_safe_load_yaml(Path(before_path)))
        after = _flatten_dict(_safe_load_yaml(Path(after_path)))

        changed: dict[str, dict[str, Any]] = {}
        for key in sorted(set(before.keys()) | set(after.keys())):
            b_val = before.get(key, "<missing>")
            a_val = after.get(key, "<missing>")
            if b_val != a_val:
                changed[key] = {"before": b_val, "after": a_val}
        return {
            "before": str(Path(before_path)),
            "after": str(Path(after_path)),
            "changed_count": len(changed),
            "changes": changed,
        }

    def _load_dataset_samples(self) -> list[DatasetSample]:
        if not self.dataset_path.exists():
            return []
        image_paths = sorted(
            [
                p
                for p in self.dataset_path.rglob("*")
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ]
        )
        samples: list[DatasetSample] = []
        for image_path in image_paths:
            label_path = image_path.with_suffix(".json")
            payload: dict[str, Any] = {}
            if label_path.exists():
                try:
                    data = json.loads(label_path.read_text(encoding="utf-8"))
                    payload = dict(data) if isinstance(data, dict) else {}
                except Exception:
                    payload = {}
            samples.append(DatasetSample(image_path=image_path, label_path=label_path if label_path.exists() else None, payload=payload))
        return samples

    def _build_pipeline(
        self,
    ) -> tuple[
        ScreenCapture | None,
        ROIManager | None,
        BarReader | None,
        IconDetector | None,
        OCRReader | None,
        AOEDetector | None,
        StateBuilder | None,
        LLMClient | None,
        DecisionParser | None,
        InputExecutor | None,
    ]:
        capture = None
        roi_manager = None
        bar_reader = None
        icon_detector = None
        ocr_reader = None
        aoe_detector = None
        state_builder = None
        llm_client = None
        decision_parser = None
        input_executor = None

        try:
            capture_cfg = dict(self.default_config.get("capture", {}))
            capture_cfg.setdefault("target_fps", 15)
            capture = ScreenCapture(capture_cfg)
        except Exception:
            capture = None

        try:
            roi_path = self.project_root / "config" / "rois.yaml"
            roi_manager = ROIManager(roi_path if roi_path.exists() else {})
        except Exception:
            roi_manager = None

        try:
            color_profiles = load_color_profiles(self.project_root / "config" / "color_profiles.yaml")
            bar_reader = BarReader(color_profiles)
        except Exception:
            bar_reader = None

        try:
            perception_cfg = dict(self.default_config.get("perception", {}))
            icon_cfg = dict(perception_cfg.get("icon_detector", {}))
            template_dir = self.project_root / "training" / "templates"
            icon_detector = IconDetector(template_dir, icon_cfg)
        except Exception:
            icon_detector = None

        try:
            perception_cfg = dict(self.default_config.get("perception", {}))
            ocr_cfg = dict(perception_cfg.get("ocr_reader", {}))
            if "engine" not in ocr_cfg:
                ocr_cfg["engine"] = "template"
            ocr_reader = OCRReader(ocr_cfg)
        except Exception:
            try:
                ocr_reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
            except Exception:
                ocr_reader = None

        try:
            perception_cfg = dict(self.default_config.get("perception", {}))
            aoe_cfg = dict(perception_cfg.get("aoe_detector", {}))
            model_path_raw = aoe_cfg.pop("model_path", self.project_root / "training" / "yolo" / "best.pt")
            model_path = Path(model_path_raw)
            if not model_path.is_absolute():
                model_path = self.project_root / model_path
            aoe_detector = AOEDetector(model_path=model_path, config=aoe_cfg)
        except Exception:
            aoe_detector = None

        try:
            if all(x is not None for x in (roi_manager, bar_reader, icon_detector, ocr_reader, aoe_detector)):
                state_builder = StateBuilder(
                    config=dict(self.default_config.get("perception", {}).get("state_builder", {})),
                    roi_manager=roi_manager,
                    bar_reader=bar_reader,
                    icon_detector=icon_detector,
                    ocr_reader=ocr_reader,
                    aoe_detector=aoe_detector,
                )
        except Exception:
            state_builder = None

        try:
            llm_cfg = dict(self.default_config.get("llm", {}))
            llm_client = LLMClient(llm_cfg) if llm_cfg else None
        except Exception:
            llm_client = None

        try:
            decision_parser = DecisionParser(dict(self.default_config.get("executor", {}).get("keybind_map", {})))
        except Exception:
            decision_parser = None

        try:
            exec_cfg = dict(self.default_config.get("executor", {}))
            exec_cfg.setdefault("enabled", False)
            input_executor = InputExecutor(exec_cfg)
        except Exception:
            input_executor = None

        return (
            capture,
            roi_manager,
            bar_reader,
            icon_detector,
            ocr_reader,
            aoe_detector,
            state_builder,
            llm_client,
            decision_parser,
            input_executor,
        )

    def _extract_ground_truth(self, sample: DatasetSample, image_shape: tuple[int, ...]) -> dict[str, Any]:
        payload = sample.payload
        corrected = payload.get("corrected", {}) if isinstance(payload.get("corrected"), dict) else {}
        auto = payload.get("auto_labels", {}) if isinstance(payload.get("auto_labels"), dict) else {}
        state = payload.get("state", {}) if isinstance(payload.get("state"), dict) else {}

        bars = {}
        bar_sources = [
            corrected.get("bar_percentages"),
            auto.get("bar_percentages"),
        ]
        for source in bar_sources:
            if isinstance(source, dict):
                for key, value in source.items():
                    try:
                        bars[str(key)] = float(value)
                    except (TypeError, ValueError):
                        continue
        if "player" in state and isinstance(state["player"], dict):
            player = state["player"]
            if "hp_pct" in player and "player_hp" not in bars:
                bars["player_hp"] = float(player["hp_pct"])
            if "mp_pct" in player and "player_mp" not in bars:
                bars["player_mp"] = float(player["mp_pct"])
        target = state.get("target") if isinstance(state.get("target"), dict) else {}
        if target and "hp_pct" in target and "target_hp" not in bars:
            bars["target_hp"] = float(target["hp_pct"])

        hotbar: dict[int, dict[str, Any]] = {}
        hotbar_source = corrected.get("hotbar_states") or auto.get("hotbar_states")
        if isinstance(hotbar_source, list):
            for item in hotbar_source:
                if not isinstance(item, dict):
                    continue
                slot = item.get("slot")
                try:
                    slot_index = int(slot)
                except (TypeError, ValueError):
                    continue
                hotbar[slot_index] = {
                    "ready": bool(item.get("ready", False)),
                    "is_proc": bool(item.get("is_proc", False)),
                    "cooldown_remaining": float(item.get("cooldown_remaining", 0.0)),
                }
        elif isinstance(state.get("player"), dict):
            abilities = state["player"].get("abilities")
            if isinstance(abilities, list):
                for ability in abilities:
                    if not isinstance(ability, dict):
                        continue
                    slot = ability.get("hotbar_slot")
                    try:
                        slot_index = int(slot)
                    except (TypeError, ValueError):
                        continue
                    hotbar[slot_index] = {
                        "ready": bool(ability.get("ready", False)),
                        "is_proc": bool(ability.get("is_proc", False)),
                        "cooldown_remaining": float(ability.get("cooldown_remaining", 0.0)),
                    }

        cast_text = corrected.get("target_cast_text")
        if not isinstance(cast_text, str) or not cast_text.strip():
            cast_text = auto.get("target_cast_text")
        if (not isinstance(cast_text, str) or not cast_text.strip()) and target:
            maybe_cast = target.get("casting")
            cast_text = str(maybe_cast) if maybe_cast else ""
        cast_text = str(cast_text) if cast_text else ""

        aoe_boxes = self._extract_gt_aoe_boxes(sample, image_shape)
        threatens = None
        if isinstance(corrected.get("aoe_threatens_player"), bool):
            threatens = bool(corrected["aoe_threatens_player"])
        elif isinstance(auto.get("aoe_threatens_player"), bool):
            threatens = bool(auto["aoe_threatens_player"])
        elif isinstance(state.get("ground_aoes"), list):
            threatens = any(
                bool(item.get("threatens_player", False))
                for item in state["ground_aoes"]
                if isinstance(item, dict)
            )

        return {
            "bars": bars,
            "hotbar": hotbar,
            "cast_text": cast_text,
            "aoe_boxes": aoe_boxes,
            "threatens_player": threatens,
            "timestamp": payload.get("timestamp"),
            "state": state,
        }

    def _extract_gt_aoe_boxes(self, sample: DatasetSample, image_shape: tuple[int, ...]) -> list[tuple[int, int, int, int]]:
        payload = sample.payload
        boxes: list[tuple[int, int, int, int]] = []
        annotations = payload.get("yolo_annotations")
        if isinstance(annotations, list):
            for ann in annotations:
                if not isinstance(ann, dict):
                    continue
                try:
                    x1 = int(ann["x1"])
                    y1 = int(ann["y1"])
                    x2 = int(ann["x2"])
                    y2 = int(ann["y2"])
                except Exception:
                    continue
                boxes.append((x1, y1, x2, y2))
            if boxes:
                return boxes

        txt_path = sample.image_path.with_suffix(".txt")
        if not txt_path.exists():
            return boxes
        h, w = int(image_shape[0]), int(image_shape[1])
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                _class_id = int(parts[0])
                cx = float(parts[1]) * w
                cy = float(parts[2]) * h
                bw = float(parts[3]) * w
                bh = float(parts[4]) * h
            except (TypeError, ValueError):
                continue
            x1 = int(round(cx - bw / 2.0))
            y1 = int(round(cy - bh / 2.0))
            x2 = int(round(cx + bw / 2.0))
            y2 = int(round(cy + bh / 2.0))
            boxes.append((x1, y1, x2, y2))
        return boxes

    def _safe_get_roi(self, image: np.ndarray, roi_name: str) -> np.ndarray | None:
        if self.roi_manager is None:
            return None
        try:
            return self.roi_manager.get_roi(image, roi_name)
        except Exception:
            return None

    def _predict_bar(self, image: np.ndarray, bar_name: str) -> float | None:
        if self.bar_reader is None:
            return None
        mapping = {
            "player_hp": ("player_hp_bar", "player_hp"),
            "player_mp": ("player_mp_bar", "player_mp"),
            "target_hp": ("target_hp_bar", "target_hp"),
            "player_job_gauge": ("player_job_gauge", "player_job_gauge"),
        }
        if bar_name not in mapping:
            return None
        roi_name, bar_type = mapping[bar_name]
        roi = self._safe_get_roi(image, roi_name)
        if roi is None or roi.size == 0:
            return None
        return float(self.bar_reader.read_bar(roi, bar_type))

    def _predict_hotbar_slots(self, image: np.ndarray) -> list[dict[str, Any]]:
        if self.icon_detector is None or self.roi_manager is None:
            return []
        try:
            slots = self.roi_manager.get_hotbar_slots(image, hotbar=1)
        except Exception:
            return []
        return [self.icon_detector.detect_slot_state(slot) for slot in slots]

    def _extract_predicted_aoe_boxes(self) -> list[tuple[int, int, int, int]]:
        if self.aoe_detector is None:
            return []
        boxes: list[tuple[int, int, int, int]] = []
        for det in getattr(self.aoe_detector, "last_raw_detections", []):
            if not isinstance(det, dict):
                continue
            bbox = det.get("bbox_global") or det.get("bbox")
            if (
                isinstance(bbox, (tuple, list))
                and len(bbox) == 4
                and all(isinstance(v, (int, float)) for v in bbox)
            ):
                x1, y1, x2, y2 = [int(v) for v in bbox]
                boxes.append((x1, y1, x2, y2))
        return boxes

    @staticmethod
    def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / union

    def _match_boxes(
        self,
        pred_boxes: list[tuple[int, int, int, int]],
        gt_boxes: list[tuple[int, int, int, int]],
        iou_threshold: float,
    ) -> tuple[int, int, int]:
        if not gt_boxes and not pred_boxes:
            return 0, 0, 0
        used_gt: set[int] = set()
        tp = 0
        fp = 0
        for pred in pred_boxes:
            best_iou = 0.0
            best_idx = -1
            for idx, gt in enumerate(gt_boxes):
                if idx in used_gt:
                    continue
                iou = self._box_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_iou >= iou_threshold and best_idx >= 0:
                used_gt.add(best_idx)
                tp += 1
            else:
                fp += 1
        fn = len(gt_boxes) - len(used_gt)
        return tp, fp, fn

    def _score_state(self, pred_state: Any, gt: dict[str, Any]) -> float | None:
        gt_state = gt.get("state")
        if not isinstance(gt_state, dict):
            return None
        scores: list[float] = []

        gt_player = gt_state.get("player") if isinstance(gt_state.get("player"), dict) else {}
        if gt_player and hasattr(pred_state, "player"):
            if "hp_pct" in gt_player:
                scores.append(max(0.0, 1.0 - abs(float(pred_state.player.hp_pct) - float(gt_player["hp_pct"]))))
            if "mp_pct" in gt_player:
                scores.append(max(0.0, 1.0 - abs(float(pred_state.player.mp_pct) - float(gt_player["mp_pct"]))))

        gt_target = gt_state.get("target") if isinstance(gt_state.get("target"), dict) else None
        if gt_target and getattr(pred_state, "target", None) is not None:
            if "hp_pct" in gt_target:
                scores.append(max(0.0, 1.0 - abs(float(pred_state.target.hp_pct) - float(gt_target["hp_pct"]))))
            gt_cast = gt_target.get("casting")
            if isinstance(gt_cast, str):
                pred_cast = pred_state.target.casting or ""
                scores.append(1.0 if _normalize_text(gt_cast) == _normalize_text(pred_cast) else 0.0)

        gt_bars = gt.get("bars", {})
        if isinstance(gt_bars, dict):
            if "player_hp" in gt_bars:
                scores.append(max(0.0, 1.0 - abs(float(pred_state.player.hp_pct) - float(gt_bars["player_hp"]))))
            if "player_mp" in gt_bars:
                scores.append(max(0.0, 1.0 - abs(float(pred_state.player.mp_pct) - float(gt_bars["player_mp"]))))

        if not scores:
            return None
        return float(np.mean(scores))

    def _find_bottleneck(self, per_module: dict[str, dict[str, float]]) -> dict[str, Any]:
        means = {name: values.get("mean", 0.0) for name, values in per_module.items()}
        if not means:
            return {"module": None, "mean_ms": 0.0}
        module = max(means, key=means.get)
        return {"module": module, "mean_ms": means[module]}

    def _suggest_latency_fixes(self, per_module: dict[str, dict[str, float]]) -> list[str]:
        suggestions: list[str] = []
        if per_module["ocr_reader_all_regions"]["mean"] > 40:
            suggestions.append("OCR is slowest; use number-only mode or template OCR for cooldown digits.")
        if per_module["aoe_detector"]["mean"] > 100:
            suggestions.append("AoE YOLO is high latency; enable CUDA, use ONNX/TensorRT, or color fallback.")
        if per_module["icon_detector_all_slots"]["mean"] > 30:
            suggestions.append("Icon detector is expensive; lower template count or raise match threshold.")
        if per_module["state_builder_parallel"]["mean"] > 100:
            suggestions.append("Perception exceeds 100ms; reduce ROI sizes and disable non-critical OCR passes.")
        if not suggestions:
            suggestions.append("No major bottleneck detected at current sample size.")
        return suggestions

    def _score_bar_threshold(self, threshold: float) -> float | None:
        if self.bar_reader is None or self.roi_manager is None:
            return None
        originals: dict[str, Any] = {}
        for key in ("player_hp", "player_mp", "target_hp", "player_job_gauge"):
            profile = self.bar_reader.color_profiles.setdefault(key, {})
            originals[key] = profile.get("column_threshold")
            profile["column_threshold"] = threshold

        errors: list[float] = []
        try:
            for sample in self.samples[:200]:
                image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                gt = self._extract_ground_truth(sample, image.shape).get("bars", {})
                if not isinstance(gt, dict):
                    continue
                for bar_name in ("player_hp", "player_mp", "target_hp"):
                    if bar_name not in gt:
                        continue
                    pred = self._predict_bar(image, bar_name)
                    if pred is None:
                        continue
                    errors.append(abs(pred - float(gt[bar_name])))
        finally:
            for key in ("player_hp", "player_mp", "target_hp", "player_job_gauge"):
                if originals[key] is None:
                    self.bar_reader.color_profiles.setdefault(key, {}).pop("column_threshold", None)
                else:
                    self.bar_reader.color_profiles.setdefault(key, {})["column_threshold"] = originals[key]
        if not errors:
            return None
        return float(np.mean(errors))

    def _score_icon_ready_accuracy(self) -> float:
        if self.icon_detector is None or self.roi_manager is None:
            return 0.0
        correct = 0
        total = 0
        for sample in self.samples[:200]:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            gt_hotbar = self._extract_ground_truth(sample, image.shape).get("hotbar", {})
            if not isinstance(gt_hotbar, dict) or not gt_hotbar:
                continue
            pred_slots = self._predict_hotbar_slots(image)
            for slot, truth in gt_hotbar.items():
                if slot < 1 or slot > len(pred_slots):
                    continue
                total += 1
                pred_ready = bool(pred_slots[slot - 1].get("ready", False))
                correct += int(pred_ready == bool(truth.get("ready", False)))
        return _safe_div(correct, total)

    def _score_ocr_mode(self, mode: str) -> tuple[list[float], list[float]]:
        if self.ocr_reader is None or self.roi_manager is None:
            return [], []
        char_scores: list[float] = []
        latencies: list[float] = []
        for sample in self.samples[:150]:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            gt = self._extract_ground_truth(sample, image.shape)
            cast_text = str(gt.get("cast_text", "")).strip()
            if not cast_text:
                continue
            cast_roi = self._safe_get_roi(image, "target_cast_bar")
            if cast_roi is None or cast_roi.size == 0:
                continue
            start = time.perf_counter()
            pred = self.ocr_reader.read_text(cast_roi, preprocess=mode)
            latencies.append((time.perf_counter() - start) * 1000.0)
            char_scores.append(
                difflib.SequenceMatcher(None, _normalize_text(cast_text), _normalize_text(pred)).ratio()
            )
        return char_scores, latencies

    def _score_aoe_settings(self) -> tuple[float, float, float]:
        if self.aoe_detector is None:
            return 0.0, 0.0, 0.0
        tp = 0
        fp = 0
        fn = 0
        latencies: list[float] = []
        for sample in self.samples[:200]:
            image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            gt_boxes = self._extract_ground_truth(sample, image.shape).get("aoe_boxes", [])
            if not gt_boxes:
                continue
            start = time.perf_counter()
            _ = self.aoe_detector.detect(image)
            latencies.append((time.perf_counter() - start) * 1000.0)
            pred_boxes = self._extract_predicted_aoe_boxes()
            ptp, pfp, pfn = self._match_boxes(pred_boxes, gt_boxes, iou_threshold=0.5)
            tp += ptp
            fp += pfp
            fn += pfn
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        latency = float(np.mean(latencies)) if latencies else 0.0
        return precision, recall, latency

    def _render_markdown_payload(self, payload: Any, depth: int = 0) -> list[str]:
        lines: list[str] = []
        indent = "  " * depth
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, (dict, list)):
                    lines.append(f"{indent}- **{key}**:")
                    lines.extend(self._render_markdown_payload(value, depth + 1))
                else:
                    lines.append(f"{indent}- **{key}**: {value}")
            return lines
        if isinstance(payload, list):
            for item in payload:
                if isinstance(item, (dict, list)):
                    lines.append(f"{indent}-")
                    lines.extend(self._render_markdown_payload(item, depth + 1))
                else:
                    lines.append(f"{indent}- {item}")
            return lines
        lines.append(f"{indent}- {payload}")
        return lines


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark and tune FF14 perception pipeline")
    parser.add_argument("--dataset-path", default="training/dataset", help="Dataset root containing collected frames")
    parser.add_argument("--accuracy", action="store_true", help="Run full accuracy benchmark")
    parser.add_argument("--latency", action="store_true", help="Run latency profiling")
    parser.add_argument("--tune", action="store_true", help="Auto-tune parameters")
    parser.add_argument("--all", action="store_true", help="Run accuracy + latency + tuning")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="Compare two YAML configs",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    benchmark = PipelineBenchmark(dataset_path=args.dataset_path)
    sections: dict[str, Any] = {}

    if args.compare:
        diff = PipelineBenchmark.compare_configs(args.compare[0], args.compare[1])
        report = benchmark.generate_report({"Config Compare": diff}, prefix="benchmark_compare")
        print(f"Config diff report written: {report}")
        return

    run_accuracy = args.accuracy or args.all
    run_latency = args.latency or args.all
    run_tune = args.tune or args.all

    if run_accuracy:
        sections["Accuracy"] = benchmark.benchmark_accuracy()
    if run_latency:
        sections["Latency"] = benchmark.benchmark_latency()
    if run_tune:
        sections["Auto Tune"] = benchmark.auto_tune()

    if not sections:
        parser.print_help()
        return

    report = benchmark.generate_report(sections, prefix="benchmark")
    print(f"Benchmark report written: {report}")


if __name__ == "__main__":
    main()
