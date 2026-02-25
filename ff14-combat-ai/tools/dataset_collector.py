"""Dataset collection tool for FF14 gameplay frames and auto-label metadata."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import yaml

from src.capture.screen import ScreenCapture
from src.models.game_state import GameState
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader, load_color_profiles
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.roi_manager import ROIManager
from src.perception.state_builder import StateBuilder


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return dict(data) if isinstance(data, dict) else {}


@dataclass
class SavedRecord:
    """Saved sample metadata for in-process summaries/tests."""

    image_path: Path
    json_path: Path
    mode: str
    timestamp: float


class DatasetCollector:
    """Collect image/state pairs from live gameplay with multiple capture modes."""

    def __init__(self, config: dict):
        """Config: save_dir, capture_interval, auto_label settings."""
        self.project_root = Path(config.get("project_root", Path(__file__).resolve().parents[1]))
        self.config = dict(config)

        save_dir = self.config.get("save_dir", self.project_root / "training" / "dataset")
        self.save_dir = Path(save_dir)
        self.raw_dir = self.save_dir / "raw"
        self.encounters_dir = self.save_dir / "encounters"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.encounters_dir.mkdir(parents=True, exist_ok=True)

        self.capture_interval = float(self.config.get("capture_interval", 2.0))
        self.burst_interval = float(self.config.get("burst_interval", 0.5))
        self.combat_interval = float(self.config.get("combat_interval", 0.5))
        self.mode_timed = bool(self.config.get("mode_timed", True))
        self.mode_hotkey = bool(self.config.get("mode_hotkey", True))
        self.mode_combat = bool(self.config.get("mode_combat", True))
        self.auto_label_enabled = bool(self.config.get("auto_label", True))
        self.combat_end_grace_sec = float(self.config.get("combat_end_grace_sec", 4.0))
        self.beep_on_capture = bool(self.config.get("beep_on_capture", True))

        self.time_provider: Callable[[], float] = self.config.get("time_provider", time.time)
        self.sleep_fn: Callable[[float], None] = self.config.get("sleep_fn", time.sleep)
        self.state_provider: Callable[[Any, float], GameState | None] | None = self.config.get("state_provider")

        self.capture: Any = self.config.get("capture_instance")
        if self.capture is None:
            capture_cfg = dict(self._load_default_config().get("capture", {}))
            capture_cfg.setdefault("target_fps", 15)
            self.capture = ScreenCapture(capture_cfg)

        self.running = False
        self.burst_active = False
        self._single_capture_requests = 0
        self._hotkey_backend: str | None = None
        self._hotkey_handles: list[Any] = []
        self._hotkey_listener: Any = None

        self._next_timed_capture = 0.0
        self._next_burst_capture = 0.0
        self._next_combat_capture = 0.0

        self._prev_state: GameState | None = None
        self._in_combat = False
        self._current_encounter_dir: Path | None = None
        self._last_combat_signal = 0.0
        self._encounter_index = 0

        self.saved_records: list[SavedRecord] = []

    def run(self, duration_sec: float | None = None, max_frames: int | None = None):
        """Background collection during gameplay."""
        self.running = True
        start = self.time_provider()
        self._next_timed_capture = start
        self._next_burst_capture = start
        self._next_combat_capture = start

        self.capture.start()
        self._start_hotkeys()

        try:
            while self.running:
                now = self.time_provider()
                if duration_sec is not None and (now - start) >= duration_sec:
                    break
                if max_frames is not None and len(self.saved_records) >= max_frames:
                    break

                self.run_step(now=now)
                self.sleep_fn(0.01)
        finally:
            self.capture.stop()
            self._stop_hotkeys()
            self.running = False
        return list(self.saved_records)

    def stop(self) -> None:
        """Request graceful shutdown."""
        self.running = False

    def run_step(self, now: float | None = None) -> SavedRecord | None:
        """One non-blocking collector tick (useful for tests)."""
        now_ts = self.time_provider() if now is None else float(now)
        frame, frame_ts = self.capture.get_frame()
        if frame is None or getattr(frame, "size", 0) == 0 or frame_ts == 0.0:
            return None

        state = self._build_state(frame, frame_ts)
        if self.mode_combat:
            self._update_combat_state(state, now_ts)

        capture_mode: str | None = None
        if self._single_capture_requests > 0:
            self._single_capture_requests -= 1
            capture_mode = "hotkey"
        elif self.mode_hotkey and self.burst_active and now_ts >= self._next_burst_capture:
            capture_mode = "burst"
            self._next_burst_capture = now_ts + self.burst_interval
        elif self.mode_combat and self._in_combat and now_ts >= self._next_combat_capture:
            capture_mode = "combat"
            self._next_combat_capture = now_ts + self.combat_interval
        elif self.mode_timed and now_ts >= self._next_timed_capture:
            capture_mode = "timed"
            self._next_timed_capture = now_ts + self.capture_interval

        self._prev_state = state
        if capture_mode is None:
            return None
        return self._save_sample(frame, frame_ts, capture_mode, state)

    def handle_hotkey(self, key_name: str) -> None:
        """Handle synthetic/real hotkey events for capture control."""
        key = key_name.strip().lower()
        if key == "f8":
            self._single_capture_requests += 1
        elif key == "f7":
            self.burst_active = not self.burst_active

    def generate_auto_labels(self, state: GameState | None) -> dict[str, Any]:
        """Generate partial labels from current perception state."""
        if state is None:
            return {
                "bar_percentages": {},
                "hotbar_states": [],
                "target_cast_text": "",
            }

        bars = {
            "player_hp": float(state.player.hp_pct),
            "player_mp": float(state.player.mp_pct),
        }
        if state.target is not None:
            bars["target_hp"] = float(state.target.hp_pct)

        hotbar_states: list[dict[str, Any]] = []
        for ability in state.player.abilities:
            hotbar_states.append(
                {
                    "slot": int(ability.hotbar_slot),
                    "ability": str(ability.name),
                    "ready": bool(ability.ready),
                    "cooldown_remaining": float(ability.cooldown_remaining),
                    "is_proc": bool(ability.is_proc),
                }
            )
        hotbar_states.sort(key=lambda item: item["slot"])

        return {
            "bar_percentages": bars,
            "hotbar_states": hotbar_states,
            "target_cast_text": str(state.target.casting) if state.target and state.target.casting else "",
        }

    def _build_state(self, frame: Any, timestamp: float) -> GameState | None:
        if self.state_provider is not None:
            return self.state_provider(frame, timestamp)
        return None

    def _save_sample(
        self,
        frame: Any,
        timestamp: float,
        mode: str,
        state: GameState | None,
    ) -> SavedRecord:
        stamp = datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S_%f")
        output_dir = self._resolve_output_dir(mode)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_path = output_dir / f"{stamp}.png"
        json_path = output_dir / f"{stamp}.json"
        cv2.imwrite(str(image_path), frame)

        payload = {
            "timestamp": float(timestamp),
            "mode": mode,
            "encounter": self._current_encounter_dir.name if self._current_encounter_dir else None,
            "state": state.model_dump(mode="python") if state is not None else None,
            "auto_labels": self.generate_auto_labels(state) if self.auto_label_enabled else {},
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)

        if self.beep_on_capture:
            self._beep()

        record = SavedRecord(image_path=image_path, json_path=json_path, mode=mode, timestamp=float(timestamp))
        self.saved_records.append(record)
        return record

    def _resolve_output_dir(self, mode: str) -> Path:
        if mode == "combat" and self._current_encounter_dir is not None:
            return self._current_encounter_dir
        return self.raw_dir

    def _update_combat_state(self, state: GameState | None, now_ts: float) -> None:
        engaged = self._is_combat_signal(state, self._prev_state)
        if engaged:
            self._last_combat_signal = now_ts
            if not self._in_combat:
                self._start_encounter(now_ts)
            return

        if self._in_combat and (now_ts - self._last_combat_signal) >= self.combat_end_grace_sec:
            self._end_encounter()

    def _is_combat_signal(self, current: GameState | None, previous: GameState | None) -> bool:
        if current is None:
            return False
        if current.target is not None:
            return True
        if previous is None:
            return False
        hp_delta = abs(current.player.hp_pct - previous.player.hp_pct)
        if hp_delta > 0.01:
            return True
        prev_target_hp = previous.target.hp_pct if previous.target is not None else None
        curr_target_hp = current.target.hp_pct if current.target is not None else None
        if prev_target_hp is not None and curr_target_hp is not None:
            return abs(curr_target_hp - prev_target_hp) > 0.01
        return False

    def _start_encounter(self, now_ts: float) -> None:
        self._in_combat = True
        self._encounter_index += 1
        stamp = datetime.fromtimestamp(now_ts).strftime("%Y%m%d_%H%M%S")
        self._current_encounter_dir = self.encounters_dir / f"encounter_{self._encounter_index:03d}_{stamp}"
        self._current_encounter_dir.mkdir(parents=True, exist_ok=True)
        self._next_combat_capture = now_ts

    def _end_encounter(self) -> None:
        self._in_combat = False
        self._current_encounter_dir = None

    @staticmethod
    def _beep() -> None:
        try:
            import winsound  # type: ignore

            winsound.MessageBeep()
            return
        except Exception:
            pass
        print("\a", end="", flush=True)

    def _start_hotkeys(self) -> None:
        if not self.mode_hotkey:
            return
        try:
            import keyboard  # type: ignore

            self._hotkey_backend = "keyboard"
            self._hotkey_handles = [
                keyboard.add_hotkey("f8", lambda: self.handle_hotkey("f8")),
                keyboard.add_hotkey("f7", lambda: self.handle_hotkey("f7")),
            ]
            return
        except Exception:
            pass

        try:
            from pynput import keyboard as pynput_keyboard  # type: ignore

            key_map = {pynput_keyboard.Key.f8: "f8", pynput_keyboard.Key.f7: "f7"}

            def on_press(key: Any) -> None:
                mapped = key_map.get(key)
                if mapped:
                    self.handle_hotkey(mapped)

            listener = pynput_keyboard.Listener(on_press=on_press)
            listener.daemon = True
            listener.start()
            self._hotkey_listener = listener
            self._hotkey_backend = "pynput"
        except Exception:
            self._hotkey_backend = None

    def _stop_hotkeys(self) -> None:
        if self._hotkey_backend == "keyboard":
            try:
                import keyboard  # type: ignore

                for handle in self._hotkey_handles:
                    keyboard.remove_hotkey(handle)
            except Exception:
                pass
            self._hotkey_handles = []
        elif self._hotkey_backend == "pynput":
            try:
                if self._hotkey_listener is not None:
                    self._hotkey_listener.stop()
            except Exception:
                pass
            self._hotkey_listener = None
        self._hotkey_backend = None

    def _load_default_config(self) -> dict[str, Any]:
        return _load_yaml(self.project_root / "config" / "default.yaml")

    def build_default_state_provider(self) -> Callable[[Any, float], GameState | None]:
        """Build a perception-backed state provider from project defaults."""
        cfg = self._load_default_config()
        rois_path = self.project_root / "config" / "rois.yaml"
        roi_source: Any = rois_path if rois_path.exists() else cfg.get("roi", {})
        roi_manager = ROIManager(roi_source)

        color_profiles = load_color_profiles(self.project_root / "config" / "color_profiles.yaml")
        bar_reader = BarReader(color_profiles)
        icon_detector = IconDetector(self.project_root / "training" / "templates", {})
        ocr_reader = OCRReader({"engine": "easyocr", "lang": "en", "gpu": False})
        aoe_detector = AOEDetector(self.project_root / "training" / "yolo" / "best.pt", {})
        builder = StateBuilder(
            config={"job": "unknown", "icon_hotbars": [1]},
            roi_manager=roi_manager,
            bar_reader=bar_reader,
            icon_detector=icon_detector,
            ocr_reader=ocr_reader,
            aoe_detector=aoe_detector,
        )

        def provider(frame: Any, timestamp: float) -> GameState | None:
            try:
                return builder.build_state_parallel(frame, timestamp)
            except Exception:
                return None

        return provider


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect FF14 dataset samples during gameplay")
    parser.add_argument("--save-dir", default=None, help="Dataset output root (default training/dataset)")
    parser.add_argument("--capture-interval", type=float, default=2.0, help="Timed capture interval seconds")
    parser.add_argument("--burst-interval", type=float, default=0.5, help="Burst capture interval seconds")
    parser.add_argument("--combat-interval", type=float, default=0.5, help="Combat capture interval seconds")
    parser.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frame count before stopping")
    parser.add_argument("--no-auto-label", action="store_true", help="Disable auto-label JSON generation")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    cfg: dict[str, Any] = {
        "capture_interval": args.capture_interval,
        "burst_interval": args.burst_interval,
        "combat_interval": args.combat_interval,
        "auto_label": not args.no_auto_label,
    }
    if args.save_dir:
        cfg["save_dir"] = Path(args.save_dir)

    collector = DatasetCollector(cfg)
    collector.state_provider = collector.build_default_state_provider()
    collector.run(duration_sec=args.duration, max_frames=args.max_frames)
    print(f"Saved {len(collector.saved_records)} samples into {collector.save_dir}")


if __name__ == "__main__":
    main()
