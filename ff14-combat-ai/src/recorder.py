"""Recording, replay, and training-mode utilities for FF14 Combat AI."""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.models.action import Action, ActionType
from src.models.game_state import GameState


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


class FightAnalysis(BaseModel):
    """Structured replay analysis output for coaching and regression checks."""

    model_config = ConfigDict(extra="forbid")

    duration_sec: float = Field(default=0.0, ge=0.0)
    gcd_gap_count: int = Field(default=0, ge=0)
    gcd_gap_events: list[dict[str, float]] = Field(default_factory=list)
    avoidable_damage_count: int = Field(default=0, ge=0)
    avoidable_damage_events: list[dict[str, float]] = Field(default_factory=list)
    suboptimal_actions: list[str] = Field(default_factory=list)
    rotation_match: dict[str, int] = Field(default_factory=dict)
    score_grade: str = Field(default="D", min_length=1)
    improvements: list[str] = Field(default_factory=list)
    dps_timeline: list[dict[str, float]] = Field(default_factory=list)
    dps_timeline_graph_path: str | None = None


@dataclass(frozen=True)
class ReplayRecord:
    """One replay frame/state/action tuple aligned by frame index."""

    frame_index: int
    frame_path: Path | None
    state_path: Path | None
    frame: np.ndarray | None
    state: GameState | None
    action_event: dict[str, Any] | None
    llm_event: dict[str, Any] | None
    metric_event: dict[str, Any] | None


class CombatRecorder:
    """Persist frame/state/action/LLM telemetry as one cohesive recording."""

    def __init__(self, output_dir: str):
        """Prepare recorder output roots and runtime state."""
        self.output_root = Path(output_dir)
        self.session_dir: Path | None = None
        self.frames_dir: Path | None = None
        self.states_dir: Path | None = None
        self.metadata_path: Path | None = None
        self.llm_log_path: Path | None = None
        self.actions_log_path: Path | None = None
        self.metrics_log_path: Path | None = None
        self.rules_log_path: Path | None = None
        self.audio_log_path: Path | None = None

        self._frame_index = 0
        self._started_at = 0.0
        self._is_recording = False
        self._metadata: dict[str, Any] = {}

    @property
    def is_recording(self) -> bool:
        """Whether a recording session is currently active."""
        return self._is_recording

    def start_recording(self, metadata: dict[str, Any] | None = None):
        """Begin recording all telemetry under a timestamped session folder."""
        if self._is_recording:
            return

        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.output_root / ts
        self.frames_dir = self.session_dir / "frames"
        self.states_dir = self.session_dir / "states"
        self.metadata_path = self.session_dir / "metadata.json"
        self.llm_log_path = self.session_dir / "llm_log.jsonl"
        self.actions_log_path = self.session_dir / "actions.jsonl"
        self.metrics_log_path = self.session_dir / "metrics.jsonl"
        self.rules_log_path = self.session_dir / "rules.jsonl"
        self.audio_log_path = self.session_dir / "audio_events.jsonl"

        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.states_dir.mkdir(parents=True, exist_ok=True)

        self._started_at = time.time()
        self._frame_index = 0
        self._is_recording = True
        self._metadata = {
            "started_at_utc": datetime.now(UTC).isoformat(),
            "job": None,
            "fight": None,
            "duration_sec": 0.0,
            "frame_count": 0,
            "config_snapshot": {},
        }
        if metadata:
            self._metadata.update(_to_jsonable(metadata))
        self._write_metadata()

    def record_frame_state(
        self,
        frame: np.ndarray,
        state: GameState | dict[str, Any],
        *,
        timestamp: float | None = None,
        jpeg_quality: int = 70,
    ) -> int:
        """Persist one frame JPEG and one JSON state with matching index."""
        self._ensure_started()
        if self.frames_dir is None or self.states_dir is None:
            raise RuntimeError("Recording directories were not initialized")

        self._frame_index += 1
        index = self._frame_index
        frame_name = f"{index:06d}"
        frame_path = self.frames_dir / f"{frame_name}.jpg"
        state_path = self.states_dir / f"{frame_name}.json"

        image = np.asarray(frame)
        if image.ndim != 3:
            raise ValueError("frame must be HxWxC image data")
        cv2.imwrite(
            str(frame_path),
            image,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(max(1, min(jpeg_quality, 100)))],
        )

        if isinstance(state, GameState):
            payload = state.model_dump(mode="json")
        elif isinstance(state, dict):
            payload = dict(state)
        else:
            payload = _to_jsonable(state)

        state_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
        return index

    def log_llm_event(
        self,
        *,
        time_sec: float,
        prompt: str,
        response: str,
        latency_ms: float,
        action: Action | dict[str, Any] | None,
        frame_index: int | None = None,
    ) -> None:
        """Append one LLM prompt/response/latency/action record."""
        self._write_jsonl(
            self.llm_log_path,
            {
                "time": float(time_sec),
                "frame_index": frame_index,
                "prompt": prompt,
                "response": response,
                "latency_ms": float(latency_ms),
                "action": _to_jsonable(action),
            },
        )

    def log_action_event(
        self,
        *,
        time_sec: float,
        action: Action | dict[str, Any],
        source: str,
        executed: bool,
        frame_index: int | None = None,
        executed_keybind: dict[str, Any] | None = None,
    ) -> None:
        """Append one action decision/execution record."""
        self._write_jsonl(
            self.actions_log_path,
            {
                "time": float(time_sec),
                "frame_index": frame_index,
                "action": _to_jsonable(action),
                "source": source,
                "executed": bool(executed),
                "executed_keybind": _to_jsonable(executed_keybind) if executed_keybind else None,
            },
        )

    def log_rule_evaluation(
        self,
        *,
        time_sec: float,
        state_summary: str,
        rule_action: Action | dict[str, Any] | None,
        frame_index: int | None = None,
    ) -> None:
        """Append one rule-engine evaluation record."""
        self._write_jsonl(
            self.rules_log_path,
            {
                "time": float(time_sec),
                "frame_index": frame_index,
                "state_summary": state_summary,
                "rule_action": _to_jsonable(rule_action),
            },
        )

    def log_metrics(
        self,
        *,
        time_sec: float,
        fps: float,
        latency_breakdown: dict[str, Any],
        frame_index: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Append one per-frame metrics record."""
        payload = {
            "time": float(time_sec),
            "frame_index": frame_index,
            "fps": float(fps),
            "latency_breakdown": _to_jsonable(latency_breakdown),
        }
        if extra:
            payload["extra"] = _to_jsonable(extra)
        self._write_jsonl(self.metrics_log_path, payload)

    def log_audio_event(self, *, time_sec: float, event: str, payload: dict[str, Any] | None = None) -> None:
        """Append one audio cue event record."""
        self._write_jsonl(
            self.audio_log_path,
            {
                "time": float(time_sec),
                "event": str(event),
                "payload": _to_jsonable(payload or {}),
            },
        )

    def stop_recording(self) -> str:
        """Finalize metadata and stop recording; return session directory path."""
        if not self._is_recording:
            return str(self.session_dir) if self.session_dir else ""
        self._is_recording = False

        elapsed = max(0.0, time.time() - self._started_at)
        self._metadata["duration_sec"] = elapsed
        self._metadata["frame_count"] = int(self._frame_index)
        self._metadata["stopped_at_utc"] = datetime.now(UTC).isoformat()
        self._write_metadata()
        return str(self.session_dir) if self.session_dir else ""

    def _write_jsonl(self, path: Path | None, payload: dict[str, Any]) -> None:
        self._ensure_started()
        if path is None:
            raise RuntimeError("JSONL output path is not initialized")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_to_jsonable(payload), ensure_ascii=True) + "\n")

    def _write_metadata(self) -> None:
        if self.metadata_path is None:
            raise RuntimeError("Metadata path is not initialized")
        self.metadata_path.write_text(
            json.dumps(_to_jsonable(self._metadata), ensure_ascii=True, indent=2),
            encoding="utf-8",
        )

    def _ensure_started(self) -> None:
        if not self._is_recording:
            raise RuntimeError("Recorder is not active; call start_recording() first")


class CombatReplayer:
    """Load and replay/inspect a `CombatRecorder` session."""

    def __init__(self, recording_path: str):
        """Load recording metadata and index all persisted artifacts."""
        self.recording_path = Path(recording_path)
        self.frames_dir = self.recording_path / "frames"
        self.states_dir = self.recording_path / "states"
        self.metadata = _load_json(self.recording_path / "metadata.json")
        self.actions_log = _load_jsonl(self.recording_path / "actions.jsonl")
        self.llm_log = _load_jsonl(self.recording_path / "llm_log.jsonl")
        self.metrics_log = _load_jsonl(self.recording_path / "metrics.jsonl")

        self._frame_paths = self._index_files(self.frames_dir, ".jpg")
        self._state_paths = self._index_files(self.states_dir, ".json")
        self._actions_by_frame = self._index_rows_by_frame(self.actions_log)
        self._llm_by_frame = self._index_rows_by_frame(self.llm_log)
        self._metrics_by_frame = self._index_rows_by_frame(self.metrics_log)

    def iter_records(self) -> list[ReplayRecord]:
        """Return all replay records in frame-index order."""
        indexes = sorted(set(self._frame_paths) | set(self._state_paths))
        records: list[ReplayRecord] = []
        for index in indexes:
            frame_path = self._frame_paths.get(index)
            state_path = self._state_paths.get(index)
            frame = cv2.imread(str(frame_path)) if frame_path and frame_path.exists() else None
            state = self._load_state(state_path) if state_path else None
            records.append(
                ReplayRecord(
                    frame_index=index,
                    frame_path=frame_path,
                    state_path=state_path,
                    frame=frame,
                    state=state,
                    action_event=self._actions_by_frame.get(index),
                    llm_event=self._llm_by_frame.get(index),
                    metric_event=self._metrics_by_frame.get(index),
                )
            )
        return records

    def replay(self, speed: float = 1.0):
        """Play recording in an OpenCV viewer with pause/step controls."""
        records = self.iter_records()
        if not records:
            return

        headless = os.environ.get("FF14_REPLAY_HEADLESS", "").lower() in {"1", "true", "yes"}
        if headless:
            for _record in records:
                continue
            return

        window = "FF14 Combat Replay"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        idx = 0
        paused = False
        speed = max(float(speed), 0.05)
        click_state: dict[str, int] = {"index": 0}

        def _on_mouse(event: int, _x: int, _y: int, _flags: int, _param: Any) -> None:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            current = records[click_state["index"]]
            if current.state is not None:
                print(
                    json.dumps(
                        current.state.model_dump(mode="json"),
                        ensure_ascii=True,
                        indent=2,
                    )
                )

        cv2.setMouseCallback(window, _on_mouse)

        try:
            while 0 <= idx < len(records):
                click_state["index"] = idx
                record = records[idx]
                view = self._render_replay_frame(record, speed=speed, paused=paused)
                cv2.imshow(window, view)

                wait_ms = int(max(1.0, 66.0 / speed))
                key = cv2.waitKey(0 if paused else wait_ms) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                    continue
                if key == ord("n"):
                    idx = min(len(records) - 1, idx + 1)
                    continue
                if key == ord("b"):
                    idx = max(0, idx - 1)
                    continue
                if key in (ord("+"), ord("=")):
                    speed = min(8.0, speed * 1.25)
                    continue
                if key in (ord("-"), ord("_")):
                    speed = max(0.1, speed / 1.25)
                    continue

                idx += 1
        finally:
            cv2.destroyWindow(window)

    def analyze(self) -> FightAnalysis:
        """Compute post-fight quality metrics and a grade."""
        records = [record for record in self.iter_records() if record.state is not None]
        if not records:
            return FightAnalysis(duration_sec=0.0, score_grade="D")

        states = [record.state for record in records if record.state is not None]
        first_ts = float(states[0].timestamp)
        last_ts = float(states[-1].timestamp)
        duration = max(0.0, last_ts - first_ts)

        gcd_times = self._ability_times()
        gap_events: list[dict[str, float]] = []
        for prev, curr in zip(gcd_times, gcd_times[1:], strict=False):
            delta = curr - prev
            if delta > 2.8:
                gap_events.append({"start": prev, "end": curr, "gap_sec": delta})

        avoidable_events: list[dict[str, float]] = []
        for prev, curr in zip(states, states[1:], strict=False):
            threat = any(aoe.threatens_player for aoe in prev.ground_aoes)
            hp_drop = max(0.0, prev.player.hp_pct - curr.player.hp_pct)
            if threat and hp_drop >= 0.05:
                avoidable_events.append({"time": float(curr.timestamp), "hp_drop": hp_drop})

        suboptimal = self._find_suboptimal_actions(records)
        rotation = self._rotation_alignment()
        dps_timeline = self._build_dps_timeline(gcd_times)
        graph_path = self._write_dps_timeline_graph(dps_timeline)
        score = self._score_fight(
            gcd_gap_count=len(gap_events),
            avoidable_count=len(avoidable_events),
            suboptimal_count=len(suboptimal),
        )
        improvements = self._build_improvements(gap_events, avoidable_events, suboptimal, rotation)

        return FightAnalysis(
            duration_sec=duration,
            gcd_gap_count=len(gap_events),
            gcd_gap_events=gap_events,
            avoidable_damage_count=len(avoidable_events),
            avoidable_damage_events=avoidable_events,
            suboptimal_actions=suboptimal,
            rotation_match=rotation,
            score_grade=score,
            improvements=improvements,
            dps_timeline=dps_timeline,
            dps_timeline_graph_path=str(graph_path) if graph_path else None,
        )

    def export_training_data(self):
        """Export replay artifacts as YOLO/LLM/benchmark-friendly data."""
        export_root = self.recording_path / "exports"
        yolo_images = export_root / "yolo" / "images"
        yolo_suggestions = export_root / "yolo" / "label_suggestions"
        llm_dir = export_root / "llm"
        benchmark_frames = export_root / "benchmark" / "frames"
        benchmark_states = export_root / "benchmark" / "states"

        for path in (yolo_images, yolo_suggestions, llm_dir, benchmark_frames, benchmark_states):
            path.mkdir(parents=True, exist_ok=True)

        llm_pairs_path = llm_dir / "state_action_pairs.jsonl"
        llm_pairs_path.write_text("", encoding="utf-8")

        records = self.iter_records()
        for record in records:
            if record.frame_path and record.frame_path.exists():
                shutil.copy2(record.frame_path, benchmark_frames / record.frame_path.name)
            if record.state_path and record.state_path.exists():
                shutil.copy2(record.state_path, benchmark_states / record.state_path.name)

            if record.state and record.state.ground_aoes and record.frame_path and record.frame_path.exists():
                shutil.copy2(record.frame_path, yolo_images / record.frame_path.name)
                suggestion = {
                    "frame_index": record.frame_index,
                    "frame_file": record.frame_path.name,
                    "aoes": [aoe.model_dump(mode="json") for aoe in record.state.ground_aoes],
                }
                suggestion_path = yolo_suggestions / f"{record.frame_index:06d}.json"
                suggestion_path.write_text(json.dumps(suggestion, ensure_ascii=True), encoding="utf-8")

            if record.state and record.action_event and isinstance(record.action_event.get("action"), dict):
                with llm_pairs_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "frame_index": record.frame_index,
                                "state": record.state.to_compact_json(),
                                "action": record.action_event["action"],
                            },
                            ensure_ascii=True,
                        )
                        + "\n"
                    )

    @staticmethod
    def _index_files(directory: Path, suffix: str) -> dict[int, Path]:
        if not directory.exists():
            return {}
        indexed: dict[int, Path] = {}
        for path in sorted(directory.glob(f"*{suffix}")):
            try:
                indexed[int(path.stem)] = path
            except ValueError:
                continue
        return indexed

    @staticmethod
    def _index_rows_by_frame(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        indexed: dict[int, dict[str, Any]] = {}
        for row in rows:
            frame_index = row.get("frame_index")
            if not isinstance(frame_index, int):
                continue
            indexed[frame_index] = row
        return indexed

    @staticmethod
    def _load_state(path: Path | None) -> GameState | None:
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return GameState.model_validate(payload)
        except Exception:
            return None

    def _ability_times(self) -> list[float]:
        times: list[float] = []
        for row in self.actions_log:
            if not row.get("executed", False):
                continue
            action = row.get("action")
            if not isinstance(action, dict):
                continue
            if action.get("type") != ActionType.ABILITY.value:
                continue
            raw = row.get("time")
            try:
                times.append(float(raw))
            except (TypeError, ValueError):
                continue
        return sorted(times)

    def _find_suboptimal_actions(self, records: list[ReplayRecord]) -> list[str]:
        notes: list[str] = []
        for record in records:
            state = record.state
            action_row = record.action_event
            if state is None or not action_row:
                continue
            action_payload = action_row.get("action")
            if not isinstance(action_payload, dict):
                continue
            action_type = str(action_payload.get("type", "wait"))
            if action_type == ActionType.WAIT.value and state.player.gcd_ready:
                if any(ability.ready for ability in state.player.abilities):
                    notes.append(f"t={state.timestamp:.1f}s waited while abilities were ready")
            if action_type == ActionType.ABILITY.value:
                chosen = str(action_payload.get("ability_name", "")).strip().lower()
                if not chosen:
                    continue
                matched = next((a for a in state.player.abilities if a.name.lower() == chosen), None)
                if matched is not None and not matched.ready:
                    notes.append(f"t={state.timestamp:.1f}s used {chosen} while on cooldown")
        return notes

    def _rotation_alignment(self) -> dict[str, int]:
        opener = []
        if isinstance(self.metadata.get("opener"), list):
            opener = [str(item).strip().lower() for item in self.metadata.get("opener", [])]

        used: list[str] = []
        for row in self.actions_log:
            if not row.get("executed"):
                continue
            action = row.get("action")
            if not isinstance(action, dict):
                continue
            if action.get("type") != ActionType.ABILITY.value:
                continue
            ability = action.get("ability_name")
            if isinstance(ability, str) and ability.strip():
                used.append(ability.strip().lower())

        compared = min(len(opener), len(used))
        matched = 0
        for idx in range(compared):
            if opener[idx] == used[idx]:
                matched += 1
        return {"matched_steps": matched, "compared_steps": compared}

    @staticmethod
    def _build_dps_timeline(ability_times: list[float], bucket_sec: float = 5.0) -> list[dict[str, float]]:
        if not ability_times:
            return []
        start = ability_times[0]
        buckets: dict[int, int] = {}
        for ts in ability_times:
            bucket_index = int((ts - start) // bucket_sec)
            buckets[bucket_index] = buckets.get(bucket_index, 0) + 1

        timeline: list[dict[str, float]] = []
        for bucket_index in sorted(buckets):
            count = buckets[bucket_index]
            timeline.append(
                {
                    "time_sec": round(start + bucket_index * bucket_sec, 2),
                    "estimated_dps": round((count * 100.0) / bucket_sec, 2),
                }
            )
        return timeline

    def _write_dps_timeline_graph(self, timeline: list[dict[str, float]]) -> Path | None:
        if not timeline:
            return None
        analysis_dir = self.recording_path / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        svg_path = analysis_dir / "dps_timeline.svg"

        times = [item["time_sec"] for item in timeline]
        dps_values = [item["estimated_dps"] for item in timeline]
        t_min = min(times)
        t_max = max(times) if max(times) > t_min else t_min + 1.0
        d_min = 0.0
        d_max = max(dps_values) if max(dps_values) > 0.0 else 1.0

        width, height, pad = 800, 260, 30
        points: list[str] = []
        for t, dps in zip(times, dps_values, strict=False):
            x = pad + ((t - t_min) / (t_max - t_min)) * (width - 2 * pad)
            y = height - pad - ((dps - d_min) / (d_max - d_min)) * (height - 2 * pad)
            points.append(f"{x:.1f},{y:.1f}")

        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#101418"/>'
            f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#7c8a96" stroke-width="1"/>'
            f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#7c8a96" stroke-width="1"/>'
            f'<polyline fill="none" stroke="#4cc38a" stroke-width="2" points="{" ".join(points)}"/>'
            f'<text x="{pad}" y="18" fill="#d8dee4" font-size="12">Estimated DPS Timeline</text>'
            "</svg>"
        )
        svg_path.write_text(svg, encoding="utf-8")
        return svg_path

    @staticmethod
    def _score_fight(*, gcd_gap_count: int, avoidable_count: int, suboptimal_count: int) -> str:
        score = 100
        score -= min(40, gcd_gap_count * 5)
        score -= min(30, avoidable_count * 8)
        score -= min(20, suboptimal_count * 3)
        if score >= 90:
            return "S"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        return "D"

    @staticmethod
    def _build_improvements(
        gap_events: list[dict[str, float]],
        avoidable_events: list[dict[str, float]],
        suboptimal: list[str],
        rotation: dict[str, int],
    ) -> list[str]:
        suggestions: list[str] = []
        if gap_events:
            worst = max(gap_events, key=lambda item: item["gap_sec"])
            suggestions.append(f"Reduce GCD gaps; worst gap was {worst['gap_sec']:.2f}s.")
        if avoidable_events:
            suggestions.append("You took avoidable AoE damage; prioritize earlier movement.")
        if suboptimal:
            suggestions.append("Avoid wait/cooldown misuse moments detected in replay.")
        compared = rotation.get("compared_steps", 0)
        matched = rotation.get("matched_steps", 0)
        if compared > 0 and matched < compared:
            suggestions.append(f"Opener drift detected ({matched}/{compared} matched).")
        if not suggestions:
            suggestions.append("No major issues detected; focus on optimization windows.")
        return suggestions

    @staticmethod
    def _render_replay_frame(record: ReplayRecord, *, speed: float, paused: bool) -> np.ndarray:
        frame = (
            record.frame.copy()
            if record.frame is not None
            else np.zeros((720, 1280, 3), dtype=np.uint8)
        )
        lines = [
            f"Frame: {record.frame_index:06d}",
            f"Speed: {speed:.2f}x  {'PAUSED' if paused else 'PLAY'}",
        ]
        if record.state:
            lines.append(f"State: {record.state.summary()}")
        if record.action_event and isinstance(record.action_event.get("action"), dict):
            action_payload = record.action_event["action"]
            lines.append(
                "Action: "
                f"{action_payload.get('type')} "
                f"{action_payload.get('ability_name') or action_payload.get('direction') or ''} "
                f"({action_payload.get('reason', '')})"
            )

            if (
                action_payload.get("type") == ActionType.WAIT.value
                and record.state is not None
                and record.state.player.gcd_ready
                and any(ability.ready for ability in record.state.player.abilities)
            ):
                cv2.rectangle(frame, (2, 2), (frame.shape[1] - 3, frame.shape[0] - 3), (0, 0, 255), 3)
        if record.llm_event:
            latency = record.llm_event.get("latency_ms")
            lines.append(f"LLM latency_ms={latency}")
            response = str(record.llm_event.get("response", "")).strip().replace("\n", " ")
            if response:
                lines.append(f"LLM: {response[:120]}")

        y = 28
        for line in lines:
            cv2.putText(
                frame,
                line,
                (12, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (225, 245, 225),
                1,
                cv2.LINE_AA,
            )
            y += 24
        return frame


class TrainingMode:
    """Run AI decisioning without execution and compare against human inputs."""

    def __init__(self, config: dict[str, Any]):
        """Configure data sources, keybind maps, and output reporting for training mode."""
        self.config = dict(config)
        self.capture = self.config.get("capture_instance")
        self.state_builder = self.config.get("state_builder")
        self.state_provider: Callable[[float], GameState] | None = self.config.get("state_provider")
        self.ai_action_provider: Callable[[GameState], Action] | None = self.config.get("ai_action_provider")
        self.human_input_provider: Callable[[], str | None] | None = self.config.get("human_input_provider")
        self.time_provider: Callable[[], float] = self.config.get("time_provider", time.time)
        self.poll_interval_sec = max(0.0, float(self.config.get("poll_interval_sec", 1.0 / 15.0)))
        self.compare_window_sec = max(0.05, float(self.config.get("compare_window_sec", 0.75)))
        self.max_iterations = self.config.get("max_iterations")
        self.max_duration_sec = self.config.get("max_duration_sec")
        self.output_dir = Path(self.config.get("output_dir", "reports/training_mode"))
        self.enable_keyboard_monitor = bool(self.config.get("enable_keyboard_monitor", True))
        self.recorder: CombatRecorder | None = self.config.get("recorder")

        self.keybind_map = dict(self.config.get("keybind_map", {}))
        self._inverse_keybind = self._build_inverse_keybind(self.keybind_map)

        self._human_events: deque[tuple[float, str]] = deque(maxlen=4096)
        self._keyboard_handle: Any = None
        self._keyboard_backend: str | None = None

        self.records: list[dict[str, Any]] = []

    def inject_human_keypress(self, key: str, timestamp: float | None = None) -> None:
        """Inject one human keypress event (useful for tests and synthetic training)."""
        ts = float(timestamp if timestamp is not None else self.time_provider())
        self._human_events.append((ts, str(key).strip().lower()))

    def run(self):
        """Run training mode loop and return agreement/disagreement summary."""
        self._start_human_monitor()
        started = float(self.time_provider())
        iteration = 0
        compared = 0
        agreed_count = 0
        ai_better: list[str] = []
        human_better: list[str] = []

        if self.capture is not None and hasattr(self.capture, "start"):
            self.capture.start()

        try:
            while True:
                now = float(self.time_provider())
                if self.max_duration_sec is not None and (now - started) >= float(self.max_duration_sec):
                    break
                if self.max_iterations is not None and iteration >= int(self.max_iterations):
                    break

                state = self._next_state(now)
                if state is None:
                    if self.poll_interval_sec > 0:
                        time.sleep(self.poll_interval_sec)
                    continue

                ai_action = (
                    self.ai_action_provider(state)
                    if self.ai_action_provider is not None
                    else Action.wait("no_ai_action_provider")
                )
                frame_index: int | None = None
                if self.recorder is not None and self.recorder.is_recording:
                    frame_for_record = self._frame_for_recording()
                    frame_index = self.recorder.record_frame_state(
                        frame_for_record,
                        state,
                        timestamp=state.timestamp,
                    )

                human_key = self._next_human_input(now)
                ai_label = self._action_to_label(ai_action)
                human_label = self._human_key_to_label(human_key) if human_key else None

                agreement: bool | None = None
                if human_label is not None:
                    compared += 1
                    agreement = ai_label == human_label
                    if agreement:
                        agreed_count += 1
                    else:
                        if ai_label == "wait":
                            human_better.append(
                                f"t={state.timestamp:.1f}s human used {human_label} while AI waited"
                            )
                        elif human_label == "wait":
                            ai_better.append(
                                f"t={state.timestamp:.1f}s AI suggested {ai_label} while human hesitated"
                            )
                        else:
                            human_better.append(
                                f"t={state.timestamp:.1f}s mismatch: AI={ai_label}, human={human_label}"
                            )

                self.records.append(
                    {
                        "time": float(state.timestamp),
                        "frame_index": frame_index,
                        "ai_action": ai_action.model_dump(mode="json"),
                        "human_key": human_key,
                        "ai_label": ai_label,
                        "human_label": human_label,
                        "agreed": agreement,
                    }
                )
                if self.recorder is not None and self.recorder.is_recording:
                    self.recorder.log_action_event(
                        time_sec=float(state.timestamp),
                        action=ai_action,
                        source="training_ai",
                        executed=False,
                        frame_index=frame_index,
                    )
                    self.recorder.log_metrics(
                        time_sec=float(state.timestamp),
                        fps=0.0,
                        latency_breakdown={},
                        frame_index=frame_index,
                        extra={"human_label": human_label, "agreed": agreement},
                    )

                iteration += 1
                if self.poll_interval_sec > 0:
                    time.sleep(self.poll_interval_sec)
        finally:
            if self.capture is not None and hasattr(self.capture, "stop"):
                self.capture.stop()
            self._stop_human_monitor()

        report = {
            "frames_evaluated": iteration,
            "compared": compared,
            "agreements": agreed_count,
            "agreement_rate": (agreed_count / compared) if compared else 0.0,
            "ai_better": ai_better[:20],
            "human_better": human_better[:20],
            "suggestions": self._build_suggestions(ai_better, human_better),
        }
        self._write_report(report)
        return report

    def _next_state(self, now: float) -> GameState | None:
        if self.state_provider is not None:
            try:
                return self.state_provider(now)
            except Exception:
                return None

        if self.capture is None or self.state_builder is None:
            return None
        if not hasattr(self.capture, "get_frame"):
            return None

        frame, timestamp = self.capture.get_frame()
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        if self.state_builder is None:
            return None
        try:
            return self.state_builder.build_state_parallel(frame, float(timestamp))
        except Exception:
            return None

    def _frame_for_recording(self) -> np.ndarray:
        if self.capture is not None and hasattr(self.capture, "get_frame"):
            frame, _timestamp = self.capture.get_frame()
            if isinstance(frame, np.ndarray) and frame.size > 0:
                return frame
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def _next_human_input(self, now: float) -> str | None:
        external = self.human_input_provider() if self.human_input_provider else None
        if external:
            return str(external).strip().lower()

        while self._human_events and (now - self._human_events[0][0]) > self.compare_window_sec:
            self._human_events.popleft()
        if not self._human_events:
            return None

        ts, key = self._human_events[-1]
        if now - ts <= self.compare_window_sec:
            self._human_events.clear()
            return key
        return None

    @staticmethod
    def _action_to_label(action: Action) -> str:
        if action.type == ActionType.ABILITY and action.ability_name:
            return action.ability_name.strip().lower()
        if action.type in {ActionType.DODGE, ActionType.MOVE} and action.direction:
            return f"{action.type.value}:{action.direction}"
        if action.type == ActionType.TARGET_SWITCH:
            return "target_switch"
        return "wait"

    def _human_key_to_label(self, key: str | None) -> str | None:
        if key is None:
            return None
        return self._inverse_keybind.get(key.strip().lower(), key.strip().lower())

    @staticmethod
    def _build_inverse_keybind(keybind_map: dict[str, Any]) -> dict[str, str]:
        inverse: dict[str, str] = {}
        for ability, binding in keybind_map.items():
            ability_name = str(ability).strip().lower()
            if isinstance(binding, str):
                inverse[str(binding).strip().lower()] = ability_name
                continue
            if isinstance(binding, dict):
                key = str(binding.get("key", "")).strip().lower()
                modifier_raw = binding.get("modifier")
                modifier = str(modifier_raw).strip().lower() if modifier_raw else ""
                if not key:
                    continue
                if modifier:
                    inverse[f"{modifier}+{key}"] = ability_name
                inverse[key] = ability_name
        return inverse

    def _start_human_monitor(self) -> None:
        if not self.enable_keyboard_monitor:
            return
        if self.human_input_provider is not None:
            return
        try:
            import keyboard  # type: ignore

            self._keyboard_backend = "keyboard"
            self._keyboard_handle = keyboard.on_press(
                lambda event: self.inject_human_keypress(event.name)
            )
        except Exception:
            self._keyboard_backend = None
            self._keyboard_handle = None

    def _stop_human_monitor(self) -> None:
        if self._keyboard_backend == "keyboard":
            try:
                import keyboard  # type: ignore

                if self._keyboard_handle is not None:
                    keyboard.unhook(self._keyboard_handle)
            except Exception:
                pass
        self._keyboard_backend = None
        self._keyboard_handle = None

    def _write_report(self, report: dict[str, Any]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"training_mode_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
        payload = {"report": report, "records": self.records}
        path.write_text(json.dumps(_to_jsonable(payload), ensure_ascii=True, indent=2), encoding="utf-8")

    @staticmethod
    def _build_suggestions(ai_better: list[str], human_better: list[str]) -> list[str]:
        suggestions: list[str] = []
        if human_better:
            suggestions.append(
                "AI missed human-preferred decisions; add these moments to timeline/scenario training."
            )
        if ai_better:
            suggestions.append(
                "Human hesitated where AI had clear actions; consider confidence cues during mechanics."
            )
        if not suggestions:
            suggestions.append("High agreement session; use this recording as high-quality reference data.")
        return suggestions
