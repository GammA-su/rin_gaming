"""First-boot calibration wizard for FF14 Combat AI."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np
import yaml

from src.brain.llm_client import LLMClient
from src.capture.screen import ScreenCapture
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.roi_manager import REQUIRED_ROI_NAMES, ROIManager
from src.perception.state_builder import StateBuilder

Rect = tuple[int, int, int, int]


@dataclass
class CalibrationState:
    """State object for wizard progress and persisted metadata."""

    resolution: tuple[int, int] | None = None
    resolution_label: str = "unknown"
    hud_preset: str = "unknown"
    job_name: str = "unknown"


class CalibrationWizard:
    """Guided calibration wizard for FF14 CV + input setup."""

    WINDOW_NAME = "FF14 Calibration Wizard"

    def __init__(self):
        """Prepare OpenCV windows and calibration state."""
        self.project_root = Path(__file__).resolve().parents[1]
        self.default_config_path = self.project_root / "config" / "default.yaml"
        self.default_config = self._load_yaml(self.default_config_path)
        self.calibrated_dir = self.project_root / "config" / "calibrated"
        self.calibrated_dir.mkdir(parents=True, exist_ok=True)

        capture_cfg = dict(self.default_config.get("capture", {}))
        capture_cfg.setdefault("target_fps", 15)
        self.capture = ScreenCapture(capture_cfg)
        self.capture_started = False

        self.state = CalibrationState()
        self.latest_frame: np.ndarray | None = None
        self.manual_roi_provider: Any = None
        self.keybind_input_provider: Any = None

    def run(self):
        """Full guided calibration flow."""
        try:
            frame = self._capture_reference_frame()
            self._step_resolution_and_hud(frame)
            rois = self._step_roi_auto_detection(frame)
            color_profiles = self._step_color_profiles(rois)
            hotbar_map = self._step_hotbar_templates(rois)
            keybinds = self._step_keybinds(hotbar_map)
            self._step_validation(rois, color_profiles)
            self._step_llm_connection_test()

            print("\nCalibration complete.")
            print(f"Saved files under: {self.calibrated_dir}")
            print(f"ROIs: {self.calibrated_dir / 'rois.yaml'}")
            print(f"Colors: {self.calibrated_dir / 'color_profiles.yaml'}")
            print(f"Hotbar map: {self.calibrated_dir / 'hotbar_map.yaml'}")
            print(f"Keybinds: {self.calibrated_dir / 'keybinds.yaml'}")
        finally:
            self._shutdown_capture()
            cv2.destroyAllWindows()

    def run_partial(self, component: str) -> None:
        """Run a specific calibration sub-flow."""
        component_name = component.strip().lower()
        frame = self._capture_reference_frame()
        try:
            if component_name == "roi":
                self._step_roi_auto_detection(frame)
                return
            if component_name == "colors":
                rois = self._load_yaml(self.calibrated_dir / "rois.yaml")
                if not rois:
                    rois = self._step_roi_auto_detection(frame)
                self._step_color_profiles(rois)
                return
            if component_name == "hotbar":
                rois = self._load_yaml(self.calibrated_dir / "rois.yaml")
                if not rois:
                    rois = self._step_roi_auto_detection(frame)
                self._step_hotbar_templates(rois)
                return
            if component_name == "keybinds":
                hotbar_map = self._load_yaml(self.calibrated_dir / "hotbar_map.yaml")
                if not hotbar_map:
                    rois = self._load_yaml(self.calibrated_dir / "rois.yaml")
                    if not rois:
                        rois = self._step_roi_auto_detection(frame)
                    hotbar_map = self._step_hotbar_templates(rois)
                self._step_keybinds(hotbar_map)
                return
            raise ValueError(f"Unknown recalibration component: {component_name}")
        finally:
            self._shutdown_capture()
            cv2.destroyAllWindows()

    def auto_detect_rois(self, frame: np.ndarray) -> dict[str, Rect]:
        """Auto-detect anchor ROIs and derive remaining required regions."""
        h, w = frame.shape[:2]
        player_hp = self._detect_player_hp_bar(frame)
        target_info = self._detect_target_info(frame)
        hotbar = self._detect_hotbar(frame)
        party_list = self._detect_party_list(frame)

        rois: dict[str, Rect] = {}
        if player_hp is not None:
            rois["player_hp_bar"] = player_hp
            px, py, pw, ph = player_hp
            rois["player_mp_bar"] = (px, min(h - 1, py + ph + 4), pw, ph)
            rois["player_job_gauge"] = (min(w - 1, px + pw + 130), py + 8, 220, max(16, ph + 6))

        if target_info is not None:
            rois["target_info"] = target_info
            tx, ty, tw, _ = target_info
            rois["target_hp_bar"] = (tx, ty + 22, tw, 20)
            rois["target_cast_bar"] = (max(0, tx - 24), ty + 48, tw + 48, 22)
            rois["focus_target_hp_bar"] = (min(w - 1, tx + tw + 44), ty + 22, max(180, int(tw * 0.75)), 18)
            rois["focus_target_cast_bar"] = (min(w - 1, tx + tw + 44), ty + 44, max(220, int(tw * 0.80)), 20)
            rois["buff_bar"] = (tx, ty + 84, max(300, tw + 180), 48)
            rois["debuff_bar"] = (tx, ty + 136, max(300, tw + 180), 48)

        if hotbar is not None:
            hx, hy, hw, hh = hotbar
            rois["hotbar_1"] = hotbar
            rois["hotbar_2"] = (hx, min(h - 1, hy + hh + 4), hw, hh)
            rois["hotbar_3"] = (hx, min(h - 1, hy + (2 * (hh + 4))), hw, hh)

        if party_list is not None:
            rois["party_list"] = party_list

        rois["game_world"] = (0, 0, w, h)
        return self._clamp_rois(rois, frame.shape)

    def sample_hsv_range(
        self,
        roi_image: np.ndarray,
        saturation_min: int = 40,
        value_min: int = 40,
        low_quantile: float = 0.08,
        high_quantile: float = 0.92,
    ) -> dict[str, list[int]]:
        """Sample HSV distribution from an ROI and produce bounded range."""
        if roi_image.size == 0:
            return {"filled_hsv_low": [0, 0, 0], "filled_hsv_high": [179, 255, 255]}

        hsv = cv2.cvtColor(roi_image, cv2.COLOR_BGR2HSV)
        sat_mask = hsv[:, :, 1] >= saturation_min
        val_mask = hsv[:, :, 2] >= value_min
        mask = sat_mask & val_mask
        pixels = hsv[mask]
        if pixels.size == 0:
            pixels = hsv.reshape(-1, 3)

        lows = np.quantile(pixels, low_quantile, axis=0)
        highs = np.quantile(pixels, high_quantile, axis=0)
        low = [int(np.clip(v, 0, limit)) for v, limit in zip(lows, [179, 255, 255])]
        high = [int(np.clip(v, 0, limit)) for v, limit in zip(highs, [179, 255, 255])]
        for idx in range(3):
            if low[idx] > high[idx]:
                low[idx], high[idx] = high[idx], low[idx]
        return {"filled_hsv_low": low, "filled_hsv_high": high}

    def parse_keybind_input(self, text: str) -> dict[str, Any]:
        """Parse keybind text such as `ctrl+shift+5` into structured mapping."""
        normalized = text.strip().lower().replace(" ", "")
        if not normalized:
            raise ValueError("Empty keybind")

        parts = [token for token in normalized.split("+") if token]
        modifiers = [token for token in parts[:-1] if token in {"ctrl", "shift", "alt"}]
        key = parts[-1]
        if not key:
            raise ValueError("Missing key")

        payload: dict[str, Any] = {"key": key, "modifier": modifiers[0] if modifiers else None}
        if len(modifiers) > 1:
            payload["modifiers"] = modifiers
        return payload

    def _step_resolution_and_hud(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        label = self._resolution_label(w, h)
        self.state.resolution = (w, h)
        self.state.resolution_label = label
        print("\nStep 1 - Resolution & HUD Detection")
        print(f"Detected frame size: {w}x{h} ({label})")
        monitor_index = int(self.default_config.get("capture", {}).get("monitor_index", 1))
        print(f"Capture monitor index: {monitor_index}")

        confirmed = self._ask_yes_no(f"Is FF14 running at {w}x{h}?", default=True)
        if not confirmed:
            print("Proceeding with detected values anyway.")
        if not self._ask_yes_no("Does this look like the correct monitor/game window capture?", default=True):
            print(
                "Warning: capture monitor may be incorrect. Update `capture.monitor_index` in config and rerun."
            )

        hud_preset = self._guess_hud_preset(frame)
        self.state.hud_preset = hud_preset
        print(f"HUD preset guess: {hud_preset}")
        if label == "ultrawide":
            print("Notice: Ultrawide detected. Auto ROI placement may need manual corrections.")
        if abs((w / max(1, h)) - (16 / 9)) > 0.08:
            print("Notice: Non-16:9 aspect ratio detected; check all derived ROIs carefully.")
        self._save_yaml(
            self.calibrated_dir / "base.yaml",
            {
                "resolution": {"width": w, "height": h, "label": label},
                "hud_preset_guess": hud_preset,
                "aspect_ratio": round(w / max(1, h), 3),
                "monitor_index": int(self.default_config.get("capture", {}).get("monitor_index", 1)),
            },
        )

    def _step_roi_auto_detection(self, frame: np.ndarray) -> dict[str, Rect]:
        print("\nStep 2 - ROI Auto-Detection")
        auto = self.auto_detect_rois(frame)

        anchors = {
            "player_hp_bar": auto.get("player_hp_bar"),
            "target_info": auto.get("target_info"),
            "hotbar_1": auto.get("hotbar_1"),
            "party_list": auto.get("party_list"),
        }

        finalized: dict[str, Rect] = dict(auto)
        for name, candidate in anchors.items():
            chosen = self._confirm_or_manual(name, candidate, frame)
            if chosen is None:
                print(f"Skipping {name}; using default heuristic if available")
                continue
            finalized[name] = chosen

        hotbar_1 = finalized.get("hotbar_1") or auto.get("hotbar_1")
        if hotbar_1 is not None:
            _, _, hw, hh = hotbar_1
            approx_slot = max(1, min(hh, int((hw - 22) / 12)))
            if approx_slot < 20:
                print(
                    "Warning: hotbar slot size looks unusual. Controller/cross-hotbar layout may be active."
                )
                print("Keyboard mode is recommended for this project.")

        # Re-derive dependent ROIs from confirmed anchors.
        merged = dict(auto)
        merged.update(finalized)
        merged = self.auto_detect_rois_from_anchors(frame, merged)

        for required in REQUIRED_ROI_NAMES:
            if required in merged:
                continue
            manual = self._manual_select_roi(required, frame)
            if manual is not None:
                merged[required] = manual

        merged = self._clamp_rois(merged, frame.shape)
        self._save_yaml(self.calibrated_dir / "rois.yaml", self._rects_to_yaml_dict(merged))
        print(f"Saved {len(merged)} ROIs to {self.calibrated_dir / 'rois.yaml'}")
        if any(name not in auto for name in ("player_hp_bar", "target_info", "hotbar_1", "party_list")):
            print("Notice: one or more anchors required manual fallback; custom HUD/UI scale likely.")
        return merged

    def auto_detect_rois_from_anchors(self, frame: np.ndarray, anchors: dict[str, Rect]) -> dict[str, Rect]:
        """Recompute dependent ROIs from anchor rectangles."""
        h, w = frame.shape[:2]
        rois = dict(anchors)

        if "player_hp_bar" in rois:
            px, py, pw, ph = rois["player_hp_bar"]
            rois.setdefault("player_mp_bar", (px, min(h - 1, py + ph + 4), pw, ph))
            rois.setdefault("player_job_gauge", (min(w - 1, px + pw + 130), py + 8, 220, max(16, ph + 6)))

        if "target_info" in rois:
            tx, ty, tw, _ = rois["target_info"]
            rois.setdefault("target_hp_bar", (tx, ty + 22, tw, 20))
            rois.setdefault("target_cast_bar", (max(0, tx - 24), ty + 48, tw + 48, 22))
            rois.setdefault("focus_target_hp_bar", (min(w - 1, tx + tw + 44), ty + 22, max(180, int(tw * 0.75)), 18))
            rois.setdefault("focus_target_cast_bar", (min(w - 1, tx + tw + 44), ty + 44, max(220, int(tw * 0.80)), 20))
            rois.setdefault("buff_bar", (tx, ty + 84, max(300, tw + 180), 48))
            rois.setdefault("debuff_bar", (tx, ty + 136, max(300, tw + 180), 48))

        if "hotbar_1" in rois:
            hx, hy, hw, hh = rois["hotbar_1"]
            rois.setdefault("hotbar_2", (hx, min(h - 1, hy + hh + 4), hw, hh))
            rois.setdefault("hotbar_3", (hx, min(h - 1, hy + (2 * (hh + 4))), hw, hh))

        rois.setdefault("party_list", (int(w * 0.02), int(h * 0.22), int(w * 0.17), int(h * 0.52)))
        rois.setdefault("game_world", (0, 0, w, h))
        return self._clamp_rois(rois, frame.shape)

    def _step_color_profiles(self, rois: dict[str, Rect]) -> dict[str, Any]:
        print("\nStep 3 - Color Profile Calibration")
        profiles: dict[str, Any] = {}
        frame = self._capture_reference_frame()

        targets = [
            ("player_hp", "player_hp_bar"),
            ("player_mp", "player_mp_bar"),
            ("target_hp", "target_hp_bar"),
        ]

        for bar_name, roi_name in targets:
            rect = rois.get(roi_name)
            if rect is None:
                print(f"{roi_name} missing; using default profile for {bar_name}")
                profiles[bar_name] = self._default_profile(bar_name)
                continue

            print(f"\nCalibrating {bar_name} from {roi_name}")
            now_roi = self._crop(frame, rect)
            sample_now = self.sample_hsv_range(now_roi)
            samples = [sample_now]

            if self._ask_yes_no(f"Capture another sample for {bar_name} at different fill level?", default=False):
                frame_mid = self._capture_reference_frame()
                samples.append(self.sample_hsv_range(self._crop(frame_mid, rect)))
            if self._ask_yes_no(f"Capture low-level sample for {bar_name}?", default=False):
                frame_low = self._capture_reference_frame()
                samples.append(self.sample_hsv_range(self._crop(frame_low, rect)))

            profiles[bar_name] = self._merge_hsv_samples(samples)
            print(f"{bar_name}: {profiles[bar_name]}")

        self._save_yaml(self.calibrated_dir / "color_profiles.yaml", profiles)

        # Quick validation readout.
        reader = BarReader(profiles)
        for bar_name, roi_name in targets:
            rect = rois.get(roi_name)
            if rect is None:
                continue
            value = reader.read_bar(self._crop(frame, rect), bar_name)
            print(f"Validation {bar_name}: {value * 100:.1f}%")

        return profiles

    def _step_hotbar_templates(self, rois: dict[str, Rect]) -> dict[str, Any]:
        print("\nStep 4 - Hotbar Template Capture")
        job = self._ask_text("Which job are you calibrating?", default=self.state.job_name or "unknown")
        job = self._sanitize_name(job)
        self.state.job_name = job

        frame = self._capture_reference_frame()
        templates_root = self.project_root / "training" / "templates" / job
        templates_root.mkdir(parents=True, exist_ok=True)

        map_payload: dict[str, Any] = {job: {}}
        for hotbar_name in ("hotbar_1", "hotbar_2", "hotbar_3"):
            rect = rois.get(hotbar_name)
            if rect is None:
                continue
            slots = self._split_hotbar_slots(frame, rect, slots=12)
            hotbar_map: dict[int, str] = {}
            print(f"\nCapturing {hotbar_name}:")
            for index, slot in enumerate(slots, start=1):
                ability = self._ask_ability_for_slot(slot, hotbar_name, index)
                if ability in ("", "skip"):
                    continue
                safe_ability = self._sanitize_name(ability)
                hotbar_map[index] = safe_ability
                output = templates_root / f"{safe_ability}.png"
                cv2.imwrite(str(output), slot)
            map_payload[job][hotbar_name] = hotbar_map

        self._save_yaml(self.calibrated_dir / "hotbar_map.yaml", map_payload)
        return map_payload

    def _step_keybinds(self, hotbar_map: dict[str, Any]) -> dict[str, Any]:
        print("\nStep 5 - Keybind Mapping")
        job_names = [key for key in hotbar_map.keys() if isinstance(hotbar_map.get(key), dict)]
        if not job_names:
            print("No hotbar map found; skipping keybind calibration.")
            return {}

        job = job_names[0]
        mapped = hotbar_map[job]
        ability_names: list[str] = []
        for hotbar in mapped.values():
            if not isinstance(hotbar, dict):
                continue
            for _, ability in hotbar.items():
                ability_names.append(str(ability))

        unique = sorted(set(ability_names))
        keybinds: dict[str, Any] = {job: {}}
        conflicts: dict[str, list[str]] = defaultdict(list)
        reverse_map: dict[str, str] = {}

        for ability in unique:
            raw = self._capture_keybind_input(ability)
            binding = self.parse_keybind_input(raw)
            keybinds[job][ability] = binding
            signature = f"{binding.get('modifier')}+{binding.get('key')}"
            if signature in reverse_map:
                conflicts[signature].append(ability)
                conflicts[signature].append(reverse_map[signature])
            else:
                reverse_map[signature] = ability

        keybind_payload = {"keybinds": keybinds, "conflicts": {k: sorted(set(v)) for k, v in conflicts.items()}}
        self._save_yaml(self.calibrated_dir / "keybinds.yaml", keybind_payload)

        if conflicts:
            print("Warning: keybind conflicts detected")
            for key, abilities in keybind_payload["conflicts"].items():
                print(f"  {key} -> {abilities}")
        else:
            print("No keybind conflicts detected.")
        return keybind_payload

    def _step_validation(self, rois: dict[str, Rect], color_profiles: dict[str, Any]) -> None:
        print("\nStep 6 - Validation Run")
        print("Running perception pipeline for ~10 seconds...")

        roi_manager = ROIManager(rois)
        bar_reader = BarReader(color_profiles)
        icon_detector = IconDetector(self.project_root / "training" / "templates", {"match_threshold": 0.70})
        ocr_reader = OCRReader({"engine": "easyocr", "lang": "en", "gpu": False})
        aoe_detector = AOEDetector(
            self.project_root / "training" / "yolo" / "best.pt",
            {"world_roi": rois.get("game_world")},
        )
        builder = StateBuilder(
            config={"job": self.state.job_name or "unknown", "icon_hotbars": [1]},
            roi_manager=roi_manager,
            bar_reader=bar_reader,
            icon_detector=icon_detector,
            ocr_reader=ocr_reader,
            aoe_detector=aoe_detector,
        )

        issues: Counter[str] = Counter()
        samples = 0
        start = time.time()
        while time.time() - start < 10.0:
            frame, ts = self.capture.get_frame()
            if frame.size == 0 or ts == 0.0:
                time.sleep(0.03)
                continue
            state = builder.build_state_parallel(frame, ts)
            samples += 1
            if state.player.hp_pct <= 0.01:
                issues["player_hp_reads_zero"] += 1
            if state.player.mp_pct <= 0.01:
                issues["player_mp_reads_zero"] += 1
            if not state.player.abilities:
                issues["no_hotbar_abilities_detected"] += 1
            if state.target is None:
                issues["target_not_detected"] += 1
            time.sleep(0.03)

        print(f"Validation samples: {samples}")
        if issues:
            print("Potential issues:")
            for name, count in issues.items():
                ratio = count / max(1, samples)
                if ratio >= 0.30:
                    print(f"  - {name} ({ratio * 100:.1f}% of frames)")
        else:
            print("No obvious issues detected.")

        looks_ok = self._ask_yes_no("Does everything look correct?", default=True)
        if not looks_ok:
            component = self._ask_text(
                "Re-calibrate component (roi/colors/hotbar/keybinds or empty to skip)",
                default="",
            ).strip().lower()
            if component in {"roi", "colors", "hotbar", "keybinds"}:
                self.run_partial(component)

    def _step_llm_connection_test(self) -> None:
        print("\nStep 7 - LLM Connection Test")
        llm_cfg = dict(self.default_config.get("llm", {}))
        if not llm_cfg:
            print("No llm config found; skipping test.")
            return

        client = LLMClient(llm_cfg)
        healthy = client.health_check()
        print(f"Health check: {'OK' if healthy else 'FAILED'}")
        if not healthy:
            return

        prompt = (
            '{"timestamp":0,"player":{"hp":0.82,"mp":0.61},"target":{"casting":"raidwide"}} '
            "Respond with JSON action."
        )
        system = "You are an FF14 combat advisor. Respond with JSON action only."
        start = time.perf_counter()
        try:
            import asyncio

            response = asyncio.run(client.query(prompt=prompt, system_prompt=system, priority="normal"))
            latency_ms = (time.perf_counter() - start) * 1000.0
            parsed_ok = isinstance(response, dict) and "type" in response
            print(f"LLM latency: {latency_ms:.1f}ms")
            print(f"LLM parse status: {'OK' if parsed_ok else 'ERROR'}")
            print(f"Sample response: {_truncate_json(response, 220)}")
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            print(f"LLM query failed after {latency_ms:.1f}ms: {exc}")

    def _capture_reference_frame(self) -> np.ndarray:
        if not self.capture_started:
            self.capture.start()
            self.capture_started = True

        deadline = time.time() + 4.0
        while time.time() < deadline:
            frame, ts = self.capture.get_frame()
            if frame.size > 0 and ts > 0.0:
                self.latest_frame = frame.copy()
                return frame.copy()
            time.sleep(0.03)
        raise RuntimeError("Could not capture a frame from screen. Is FF14 running?")

    def _shutdown_capture(self) -> None:
        if self.capture_started:
            self.capture.stop()
            self.capture_started = False

    def _confirm_or_manual(self, name: str, candidate: Rect | None, frame: np.ndarray) -> Rect | None:
        if candidate is None:
            print(f"Auto-detection failed for {name}; switching to manual mode.")
            return self._manual_select_roi(name, frame)

        print(f"Candidate for {name}: {candidate}")
        if self._ask_yes_no(f"Is this your {name} ROI?", default=True):
            return candidate
        return self._manual_select_roi(name, frame)

    def _manual_select_roi(self, name: str, frame: np.ndarray) -> Rect | None:
        if callable(self.manual_roi_provider):
            result = self.manual_roi_provider(name, frame)
            return tuple(int(v) for v in result) if result is not None else None

        print(f"Manual ROI selection for {name}: drag and press ENTER; cancel with c")
        rect = cv2.selectROI(self.WINDOW_NAME, frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(self.WINDOW_NAME)
        x, y, w, h = [int(v) for v in rect]
        if w <= 1 or h <= 1:
            return None
        return (x, y, w, h)

    def _capture_keybind_input(self, ability_name: str) -> str:
        if callable(self.keybind_input_provider):
            return str(self.keybind_input_provider(ability_name))

        try:
            import keyboard  # type: ignore

            print(f"Press keybind for {ability_name} (Ctrl/Shift/Alt supported).")
            hotkey = keyboard.read_hotkey(suppress=False)
            if hotkey:
                print(f"Captured: {hotkey}")
                return str(hotkey)
        except Exception:
            pass

        return self._ask_text(f"What key is {ability_name} bound to?", default="")

    def _detect_player_hp_bar(self, frame: np.ndarray) -> Rect | None:
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.55), int(h * 0.98)
        x1, x2 = int(w * 0.15), int(w * 0.85)
        search = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 80, 60], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Rect | None = None
        best_score = -1.0
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect = cw / max(1.0, ch)
            if cw < 120 or ch < 6 or ch > 60 or aspect < 4.0:
                continue
            area = float(cv2.contourArea(contour))
            density = area / max(1.0, cw * ch)
            center_bias = 1.0 - abs((x + cw / 2.0) - ((x2 - x1) / 2.0)) / max(1.0, (x2 - x1) / 2.0)
            score = (density * 0.7) + (center_bias * 0.3)
            if score > best_score:
                best_score = score
                best = (x + x1, y + y1, cw, ch)
        return best

    def _detect_target_info(self, frame: np.ndarray) -> Rect | None:
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.01), int(h * 0.35)
        x1, x2 = int(w * 0.25), int(w * 0.80)
        search = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 140)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Rect | None = None
        best_score = -1.0
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            aspect = cw / max(1.0, ch)
            if cw < 140 or ch < 14 or ch > 100 or aspect < 2.0 or aspect > 14.0:
                continue
            center_dist = abs((x + cw / 2.0) - ((x2 - x1) / 2.0))
            center_bias = 1.0 - center_dist / max(1.0, (x2 - x1) / 2.0)
            score = (cw * ch) / 1000.0 + center_bias
            if score > best_score:
                best_score = score
                best = (x + x1, y + y1, cw, ch)
        return best

    def _detect_hotbar(self, frame: np.ndarray) -> Rect | None:
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.68), h
        search = frame[y1:y2, :]
        gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        squares: list[Rect] = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if cw < 20 or ch < 20 or cw > 90 or ch > 90:
                continue
            ratio = cw / max(1.0, ch)
            if 0.75 <= ratio <= 1.25:
                squares.append((x, y, cw, ch))

        if len(squares) < 6:
            return None

        by_row: dict[int, list[Rect]] = defaultdict(list)
        for rect in squares:
            by_row[int(round(rect[1] / 8.0) * 8)].append(rect)
        row = max(by_row.values(), key=len)
        if len(row) < 6:
            return None

        row_sorted = sorted(row, key=lambda r: r[0])[:12]
        xs = [rect[0] for rect in row_sorted]
        ys = [rect[1] for rect in row_sorted]
        x2s = [rect[0] + rect[2] for rect in row_sorted]
        y2s = [rect[1] + rect[3] for rect in row_sorted]
        return (min(xs), y1 + min(ys), max(x2s) - min(xs), max(y2s) - min(ys))

    def _detect_party_list(self, frame: np.ndarray) -> Rect | None:
        h, w = frame.shape[:2]
        y1, y2 = int(h * 0.15), int(h * 0.90)
        x1, x2 = 0, int(w * 0.45)
        search = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([35, 70, 60], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        bars: list[Rect] = []
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if cw >= 80 and 6 <= ch <= 26 and cw / max(1.0, ch) >= 4.0:
                bars.append((x, y, cw, ch))
        if len(bars) < 3:
            return None

        bars = sorted(bars, key=lambda b: b[1])
        xs = [b[0] for b in bars]
        ys = [b[1] for b in bars]
        x2s = [b[0] + b[2] for b in bars]
        y2s = [b[1] + b[3] for b in bars]
        return (x1 + min(xs), y1 + min(ys), max(x2s) - min(xs), max(y2s) - min(ys))

    @staticmethod
    def _split_hotbar_slots(frame: np.ndarray, hotbar_rect: Rect, slots: int = 12) -> list[np.ndarray]:
        x, y, w, h = hotbar_rect
        slot_size = max(1, min(h, int((w - ((slots - 1) * 2)) / max(1, slots))))
        spacing = 2
        output: list[np.ndarray] = []
        for idx in range(slots):
            sx = x + idx * (slot_size + spacing)
            roi = frame[y : y + slot_size, sx : sx + slot_size]
            if roi.size == 0:
                roi = np.zeros((slot_size, slot_size, 3), dtype=np.uint8)
            output.append(roi.copy())
        return output

    def _ask_ability_for_slot(self, slot: np.ndarray, hotbar_name: str, index: int) -> str:
        preview = cv2.resize(slot, (120, 120), interpolation=cv2.INTER_NEAREST)
        cv2.imshow(self.WINDOW_NAME, preview)
        cv2.waitKey(1)
        answer = self._ask_text(
            f"{hotbar_name} slot {index} ability name (or 'skip')",
            default="skip",
        )
        cv2.destroyWindow(self.WINDOW_NAME)
        return answer.strip().lower()

    def _ask_yes_no(self, question: str, default: bool = True) -> bool:
        default_token = "Y/n" if default else "y/N"
        raw = input(f"{question} [{default_token}]: ").strip().lower()
        if not raw:
            return default
        return raw.startswith("y")

    def _ask_text(self, question: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        raw = input(f"{question}{suffix}: ").strip()
        if not raw:
            return default
        return raw

    @staticmethod
    def _resolution_label(width: int, height: int) -> str:
        ratio = width / max(1, height)
        if abs(ratio - (16 / 9)) > 0.12:
            if ratio > 2.1:
                return "ultrawide"
        if width >= 3800 and height >= 2100:
            return "4K"
        if width >= 2500 and height >= 1400:
            return "1440p"
        if width >= 1800 and height >= 1000:
            return "1080p"
        return "custom"

    def _guess_hud_preset(self, frame: np.ndarray) -> str:
        detected = self.auto_detect_rois(frame)
        hotbar = detected.get("hotbar_1")
        if hotbar is None:
            return "unknown"
        _, y, _, _ = hotbar
        h = frame.shape[0]
        if y > h * 0.88:
            return "preset_1"
        if y > h * 0.78:
            return "preset_2"
        if y > h * 0.68:
            return "preset_3"
        return "preset_4"

    @staticmethod
    def _merge_hsv_samples(samples: list[dict[str, list[int]]]) -> dict[str, list[int]]:
        lows = np.array([sample["filled_hsv_low"] for sample in samples], dtype=np.int32)
        highs = np.array([sample["filled_hsv_high"] for sample in samples], dtype=np.int32)
        low = np.min(lows, axis=0).tolist()
        high = np.max(highs, axis=0).tolist()
        return {"filled_hsv_low": [int(v) for v in low], "filled_hsv_high": [int(v) for v in high]}

    @staticmethod
    def _default_profile(name: str) -> dict[str, list[int]]:
        defaults = {
            "player_hp": {"filled_hsv_low": [35, 100, 100], "filled_hsv_high": [85, 255, 255]},
            "player_mp": {"filled_hsv_low": [140, 80, 100], "filled_hsv_high": [170, 255, 255]},
            "target_hp": {"filled_hsv_low": [20, 80, 80], "filled_hsv_high": [90, 255, 255]},
        }
        return defaults.get(name, {"filled_hsv_low": [0, 60, 80], "filled_hsv_high": [179, 255, 255]})

    @staticmethod
    def _clamp_rois(rois: dict[str, Rect], frame_shape: tuple[int, ...]) -> dict[str, Rect]:
        h, w = frame_shape[:2]
        output: dict[str, Rect] = {}
        for name, rect in rois.items():
            x, y, rw, rh = [int(v) for v in rect]
            x = max(0, min(x, w - 1))
            y = max(0, min(y, h - 1))
            rw = max(1, min(rw, w - x))
            rh = max(1, min(rh, h - y))
            output[name] = (x, y, rw, rh)
        return output

    @staticmethod
    def _crop(frame: np.ndarray, rect: Rect) -> np.ndarray:
        x, y, w, h = rect
        return frame[y : y + h, x : x + w].copy()

    @staticmethod
    def _sanitize_name(name: str) -> str:
        safe = re.sub(r"[^a-zA-Z0-9_\\-]+", "_", name.strip().lower()).strip("_")
        return safe or "unknown"

    @staticmethod
    def _rects_to_yaml_dict(rois: dict[str, Rect]) -> dict[str, Any]:
        return {name: {"x": x, "y": y, "w": w, "h": h} for name, (x, y, w, h) in rois.items()}

    @staticmethod
    def _save_yaml(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return dict(data) if isinstance(data, dict) else {}


def _truncate_json(payload: Any, limit: int) -> str:
    text = json.dumps(payload, ensure_ascii=True)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FF14 first-boot calibration wizard")
    parser.add_argument(
        "--recalibrate",
        choices=["roi", "colors", "hotbar", "keybinds"],
        default=None,
        help="Re-run a specific calibration component",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    wizard = CalibrationWizard()
    if args.recalibrate:
        wizard.run_partial(args.recalibrate)
    else:
        wizard.run()


if __name__ == "__main__":
    main()
