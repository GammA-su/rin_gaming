"""Real-time debug overlay/dashboard for FF14 Combat AI perception and decisions."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import yaml

from src.models.action import Action
from src.models.game_state import GameState
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader, load_color_profiles
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.roi_manager import ROIManager
from src.perception.state_builder import StateBuilder
from src.capture.screen import ScreenCapture
from src.strategy.rules import RuleEngine


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return dict(data) if isinstance(data, dict) else {}


def _truncate(value: str, limit: int) -> str:
    text = value.strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


class WebDashboard:
    """Optional Flask+SocketIO dashboard for dual-monitor debugging."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555) -> None:
        self.host = host
        self.port = int(port)
        self._control_handler: Callable[[dict[str, Any]], None] | None = None
        self._thread: threading.Thread | None = None

        try:
            from flask import Flask, render_template_string  # type: ignore
            from flask_socketio import SocketIO  # type: ignore
        except Exception as exc:  # pragma: no cover - dependency-driven
            raise RuntimeError(
                "Web dashboard requires Flask and Flask-SocketIO"
            ) from exc

        self._Flask = Flask
        self._render_template_string = render_template_string
        self._SocketIO = SocketIO
        self._app = self._Flask(__name__)
        self._socketio = self._SocketIO(self._app, cors_allowed_origins="*", async_mode="threading")
        self._register_routes()
        self._register_events()

    def set_control_handler(self, handler: Callable[[dict[str, Any]], None]) -> None:
        """Set callback for inbound dashboard controls."""
        self._control_handler = handler

    def start_background(self) -> None:
        """Start dashboard server in a daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        def _run() -> None:
            self._socketio.run(
                self._app,
                host=self.host,
                port=self.port,
                debug=False,
                use_reloader=False,
                allow_unsafe_werkzeug=True,
            )

        self._thread = threading.Thread(target=_run, name="state-viewer-web", daemon=True)
        self._thread.start()

    def emit_update(self, payload: dict[str, Any]) -> None:
        """Broadcast latest viewer payload to all clients."""
        self._socketio.emit("state_update", payload)

    def create_test_client(self) -> Any:
        """Create a SocketIO test client for unit tests."""
        return self._socketio.test_client(self._app)

    def _register_routes(self) -> None:
        html = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>FF14 State Viewer</title>
  <script src="https://cdn.socket.io/4.7.5/socket.io.min.js"></script>
  <style>
    body { font-family: monospace; margin: 0; background: #101418; color: #f0f4f8; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; padding: 8px; }
    .panel { border: 1px solid #364152; border-radius: 8px; padding: 8px; background: #151b23; }
    button { margin: 2px; padding: 4px 8px; background: #233041; color: #f0f4f8; border: 1px solid #445266; }
    pre { white-space: pre-wrap; word-break: break-word; max-height: 320px; overflow: auto; }
  </style>
</head>
<body>
  <div class="grid">
    <div class="panel">
      <h3>State</h3>
      <pre id="state"></pre>
    </div>
    <div class="panel">
      <h3>Action/LLM</h3>
      <pre id="action"></pre>
      <pre id="llm"></pre>
      <div>
        <button onclick="sendControl('pause')">Pause</button>
        <button onclick="sendControl('resume')">Resume</button>
        <button onclick="sendControl('step')">Step</button>
        <button onclick="sendControl('snapshot')">Snapshot</button>
        <button onclick="sendControl('threshold_down')">Threshold-</button>
        <button onclick="sendControl('threshold_up')">Threshold+</button>
      </div>
    </div>
  </div>
  <script>
    const socket = io();
    socket.on('state_update', (payload) => {
      document.getElementById('state').textContent = JSON.stringify(payload.state_panel, null, 2);
      document.getElementById('action').textContent = JSON.stringify(payload.action_panel, null, 2);
      document.getElementById('llm').textContent = JSON.stringify(payload.llm_panel, null, 2);
    });
    function sendControl(action) { socket.emit('control', {action}); }
  </script>
</body>
</html>
        """.strip()

        @self._app.get("/")
        def index() -> Any:
            return self._render_template_string(html)

    def _register_events(self) -> None:
        @self._socketio.on("control")
        def on_control(payload: Any) -> None:
            if self._control_handler and isinstance(payload, dict):
                self._control_handler(dict(payload))


class StateViewer:
    """Interactive state/perception viewer with OpenCV and Web dashboard modes."""

    WINDOW_NAME = "FF14 State Viewer"
    BAR_ROI_MAP = {
        "player_hp_bar": "player_hp",
        "player_mp_bar": "player_mp",
        "target_hp_bar": "target_hp",
        "focus_target_hp_bar": "focus_target_hp",
        "player_job_gauge": "player_job_gauge",
    }

    def __init__(self, project_root: Path, config_path: str = "config/default.yaml") -> None:
        self.project_root = project_root
        self.config = _load_yaml(self._resolve_path(config_path))
        self.viewer_cfg = dict(self.config.get("state_viewer", self.config.get("viewer", {})))

        self.mode = str(self.viewer_cfg.get("mode", "opencv")).lower()
        self.host = str(self.viewer_cfg.get("host", "127.0.0.1"))
        self.port = int(self.viewer_cfg.get("port", 5555))
        self.confidence_threshold = float(self.viewer_cfg.get("confidence_threshold", 0.35))
        self.roi_visible = True
        self.paused = False
        self.step_once = False

        self.default_cfg = self.config
        self.roi_cfg_path = self.project_root / "config" / "rois.yaml"
        roi_source: Any = self.roi_cfg_path if self.roi_cfg_path.exists() else self.default_cfg.get("roi", {})

        capture_cfg = dict(self.default_cfg.get("capture", {}))
        capture_cfg["rois"] = _load_yaml(self.roi_cfg_path) if self.roi_cfg_path.exists() else self.default_cfg.get("roi", {})
        self.capture = ScreenCapture(capture_cfg)
        self.roi_manager = ROIManager(roi_source)

        color_profiles = load_color_profiles(self.project_root / "config" / "color_profiles.yaml")
        self.bar_reader = BarReader(color_profiles)
        self.icon_detector = IconDetector(self.project_root / "training" / "templates", {"match_threshold": 0.70})
        self.ocr_reader = OCRReader({"engine": "easyocr", "lang": "en", "gpu": False})
        self.aoe_detector = AOEDetector(
            self.project_root / "training" / "yolo" / "best.pt",
            {
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "input_size": 640,
                "device": "cpu",
                "world_roi": self.roi_manager.get_region("game_world"),
            },
        )
        self.state_builder = StateBuilder(
            config={"job": str(self.viewer_cfg.get("job", "unknown")), "icon_hotbars": [1]},
            roi_manager=self.roi_manager,
            bar_reader=self.bar_reader,
            icon_detector=self.icon_detector,
            ocr_reader=self.ocr_reader,
            aoe_detector=self.aoe_detector,
        )
        self.rule_engine = RuleEngine(dict(self.default_cfg.get("strategy", {})))

        self.latest_state: GameState | None = None
        self.latest_frame: np.ndarray | None = None
        self.last_build_ms = 0.0
        self.current_action: Action = Action.wait("viewer_idle")
        self.action_history: deque[str] = deque(maxlen=5)

        self.llm_call_count = 0
        self.llm_total_latency_ms = 0.0
        self.last_prompt = ""
        self.last_response = ""
        self.last_parse_status = "N/A"

        self._control_queue: deque[dict[str, Any]] = deque(maxlen=64)
        self._roi_names = list(self.roi_manager.region_names)
        self._roi_toggle = {name: True for name in self._roi_names}
        self._selected_roi_idx = 0

        self.snapshot_dir = self.project_root / "debug" / "state_snapshots"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self.dashboard: WebDashboard | None = None
        if self.mode == "web":
            self.dashboard = WebDashboard(self.host, self.port)
            self.dashboard.set_control_handler(self._enqueue_control)

    def update_action(self, action: Action) -> None:
        """Update current action and local action history panel."""
        self.current_action = action
        text = f"{action.type.value} ability={action.ability_name} dir={action.direction} reason={action.reason}"
        self.action_history.appendleft(text)

    def update_llm_panel(
        self,
        *,
        prompt: str,
        response: str,
        latency_ms: float,
        parse_status: str,
    ) -> None:
        """Update LLM panel fields for debug visualization."""
        self.llm_call_count += 1
        self.llm_total_latency_ms += max(0.0, float(latency_ms))
        self.last_prompt = prompt
        self.last_response = response
        self.last_parse_status = parse_status

    def run(self) -> None:
        """Run the viewer in selected mode."""
        if self.mode == "web":
            self._run_web()
            return
        self._run_opencv()

    def _run_opencv(self) -> None:
        print("State Viewer (OpenCV) Controls:")
        print("  q=quit")
        print("  space=pause/resume")
        print("  n=step one frame")
        print("  r=toggle all ROI boxes")
        print("  [ / ]=select ROI, v=toggle selected ROI")
        print("  -=lower confidence threshold, +=raise threshold")
        print("  k=save snapshot")

        self.capture.start()
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)

        try:
            while True:
                self._apply_pending_controls()
                self._process_frame_once()

                if self.latest_frame is None:
                    cv2.waitKey(10)
                    continue

                view = self._render_dashboard_view(self.latest_frame, self.latest_state)
                cv2.imshow(self.WINDOW_NAME, view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    self.paused = not self.paused
                elif key == ord("n"):
                    self.step_once = True
                elif key == ord("r"):
                    self.roi_visible = not self.roi_visible
                elif key == ord("v"):
                    self._toggle_selected_roi()
                elif key == ord("["):
                    self._selected_roi_idx = max(0, self._selected_roi_idx - 1)
                elif key == ord("]"):
                    if self._roi_names:
                        self._selected_roi_idx = min(len(self._roi_names) - 1, self._selected_roi_idx + 1)
                elif key in (ord("-"), ord("_")):
                    self.confidence_threshold = max(0.05, self.confidence_threshold - 0.05)
                elif key in (ord("="), ord("+")):
                    self.confidence_threshold = min(0.95, self.confidence_threshold + 0.05)
                elif key == ord("k") and self.latest_state is not None:
                    self._save_snapshot(self.latest_frame, self.latest_state)
        finally:
            self.capture.stop()
            cv2.destroyAllWindows()

    def _run_web(self) -> None:
        if self.dashboard is None:
            raise RuntimeError("Web dashboard not initialized")
        self.dashboard.start_background()
        self.capture.start()
        print(f"State viewer web dashboard at http://{self.host}:{self.port}")

        try:
            while True:
                self._apply_pending_controls()
                self._process_frame_once()
                if self.latest_state is None or self.latest_frame is None:
                    time.sleep(0.02)
                    continue
                payload = self._build_web_payload(self.latest_state)
                self.dashboard.emit_update(payload)
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        finally:
            self.capture.stop()

    def _enqueue_control(self, payload: dict[str, Any]) -> None:
        self._control_queue.append(dict(payload))

    def _apply_pending_controls(self) -> None:
        while self._control_queue:
            control = self._control_queue.popleft()
            action = str(control.get("action", "")).lower()
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
            elif action == "step":
                self.step_once = True
            elif action == "snapshot" and self.latest_frame is not None and self.latest_state is not None:
                self._save_snapshot(self.latest_frame, self.latest_state)
            elif action == "threshold_up":
                self.confidence_threshold = min(0.95, self.confidence_threshold + 0.05)
            elif action == "threshold_down":
                self.confidence_threshold = max(0.05, self.confidence_threshold - 0.05)
            elif action == "toggle_roi":
                name = str(control.get("name", "")).strip()
                if name in self._roi_toggle:
                    self._roi_toggle[name] = not self._roi_toggle[name]

    def _process_frame_once(self) -> None:
        if self.paused and not self.step_once:
            return
        self.step_once = False

        frame, ts = self.capture.get_frame()
        if frame.size == 0 or ts == 0.0:
            return

        start = time.perf_counter()
        state = self.state_builder.build_state_parallel(frame, timestamp=ts)
        self.last_build_ms = (time.perf_counter() - start) * 1000.0
        self.latest_frame = frame.copy()
        self.latest_state = state

        inferred_action = self.rule_engine.evaluate(state) or Action.wait("viewer_waiting")
        self.update_action(inferred_action)

    def _render_dashboard_view(self, frame: np.ndarray, state: GameState | None) -> np.ndarray:
        canvas = frame.copy()
        if state is not None:
            self._draw_rois(canvas, state)
            self._draw_perception_readouts(canvas, state)
            self._draw_aoe_boxes(canvas)
            self._draw_header(canvas, state)

        state_panel = self._build_state_panel(state)
        llm_panel = self._build_llm_panel()
        return self._stack_panels(canvas, state_panel, llm_panel)

    def _draw_header(self, frame: np.ndarray, state: GameState) -> None:
        timings = self.state_builder.get_timing_stats()
        avg_llm_latency = (
            self.llm_total_latency_ms / max(1, self.llm_call_count)
            if self.llm_call_count > 0
            else 0.0
        )
        selected = self._roi_names[self._selected_roi_idx] if self._roi_names else "none"
        text = (
            f"fps={self.capture.fps:.1f} build={self.last_build_ms:.1f}ms "
            f"llm_calls={self.llm_call_count} llm_avg={avg_llm_latency:.1f}ms "
            f"thr={self.confidence_threshold:.2f} roi={selected}"
        )
        cv2.putText(frame, text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (255, 230, 80), 2, cv2.LINE_AA)
        module_text = " ".join(f"{name}:{value:.1f}ms" for name, value in sorted(timings.items()))
        cv2.putText(frame, module_text[:220], (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 80), 1, cv2.LINE_AA)
        cv2.putText(frame, f"state: {state.summary()[:120]}", (12, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 240, 200), 1, cv2.LINE_AA)

    def _draw_rois(self, frame: np.ndarray, state: GameState) -> None:
        if not self.roi_visible:
            return
        for name, rect in self.roi_manager.regions.items():
            if not self._roi_toggle.get(name, True):
                continue
            x, y, w, h = rect
            confidence = self._roi_confidence(name, frame, state)
            ok = confidence is None or confidence >= self.confidence_threshold
            color = (40, 210, 40) if ok else (20, 20, 220)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)
            label = f"{name}"
            if confidence is not None:
                label += f" c={confidence:.2f}"
            cv2.putText(
                frame,
                label[:48],
                (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_perception_readouts(self, frame: np.ndarray, state: GameState) -> None:
        bar_text = [
            ("player_hp_bar", state.player.hp_pct),
            ("player_mp_bar", state.player.mp_pct),
            ("target_hp_bar", state.target.hp_pct if state.target else None),
            ("focus_target_hp_bar", state.focus_target.hp_pct if state.focus_target else None),
        ]
        for name, value in bar_text:
            rect = self.roi_manager.get_region(name)
            if rect is None or value is None:
                continue
            x, y, _, _ = rect
            cv2.putText(frame, f"{value * 100:.1f}%", (x + 4, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 240, 0), 1, cv2.LINE_AA)

        cast_rect = self.roi_manager.get_region("target_cast_bar")
        if cast_rect is not None and state.target and state.target.casting:
            x, y, _, _ = cast_rect
            cast_text = f"{state.target.casting} {state.target.cast_progress * 100:.0f}%"
            cv2.putText(frame, cast_text[:72], (x + 4, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 70), 1, cv2.LINE_AA)

        slot_regions = self.roi_manager.get_hotbar_slot_regions(hotbar=1)
        abilities = sorted(state.player.abilities, key=lambda a: a.hotbar_slot)
        for idx, rect in enumerate(slot_regions[: len(abilities)]):
            ability = abilities[idx]
            x, y, _, _ = rect
            if ability.is_proc:
                text = "P!"
                color = (0, 240, 255)
            elif ability.ready:
                text = "R"
                color = (0, 255, 0)
            else:
                text = f"CD {ability.cooldown_remaining:.1f}s"
                color = (30, 100, 255)
            cv2.putText(frame, text[:12], (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

    def _draw_aoe_boxes(self, frame: np.ndarray) -> None:
        detections = getattr(self.aoe_detector, "last_raw_detections", [])
        for item in detections:
            bbox = item.get("bbox_global") or item.get("bbox")
            if not bbox:
                continue
            x1, y1, x2, y2 = [int(v) for v in bbox]
            threat = bool(item.get("threatens_player"))
            color = (0, 80, 255) if threat else (0, 200, 255)
            label = f"{item.get('shape', 'aoe')} {float(item.get('confidence', 0.0)):.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label[:40], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _roi_confidence(self, name: str, frame: np.ndarray, state: GameState) -> float | None:
        rect = self.roi_manager.get_region(name)
        if rect is None:
            return 0.0
        roi = self.roi_manager.get_roi(frame, name)
        if roi.size == 0:
            return 0.0

        bar_key = self.BAR_ROI_MAP.get(name)
        if bar_key:
            value = self.bar_reader.last_confidence_by_bar.get(bar_key)
            if value is None:
                return 1.0
            return float(value)

        if name == "target_cast_bar" and state.target and state.target.casting:
            return 1.0
        return None

    def _build_state_panel(self, state: GameState | None) -> np.ndarray:
        panel = np.zeros((760, 520, 3), dtype=np.uint8)
        panel[:] = (20, 20, 20)
        lines: list[str] = ["State Panel"]
        if state is None:
            lines.append("No state yet")
        else:
            lines.extend(
                [
                    state.summary(),
                    f"Current action: {self.current_action.type.value} reason={self.current_action.reason}",
                    "History:",
                ]
            )
            lines.extend(f"- {entry}" for entry in self.action_history)
            lines.extend(
                [
                    "",
                    f"LLM calls: {self.llm_call_count}",
                    f"Avg LLM latency: {self._avg_llm_latency_ms():.1f}ms",
                    f"Perception FPS: {self.capture.fps:.1f}",
                    f"Build timing: {self.last_build_ms:.1f}ms",
                    "GameState JSON:",
                    json.dumps(state.model_dump(mode="python"), ensure_ascii=True, indent=2),
                ]
            )

        y = 22
        for line in "\n".join(lines).splitlines()[:50]:
            cv2.putText(panel, line[:72], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 220, 220), 1, cv2.LINE_AA)
            y += 15
        return panel

    def _build_llm_panel(self) -> np.ndarray:
        panel = np.zeros((300, 520, 3), dtype=np.uint8)
        panel[:] = (18, 24, 30)
        lines = [
            "LLM Panel",
            f"Parse status: {self.last_parse_status}",
            "",
            "Last prompt:",
            _truncate(self.last_prompt, 560),
            "",
            "Last response:",
            _truncate(self.last_response, 560),
        ]
        y = 22
        for line in "\n".join(lines).splitlines()[:24]:
            cv2.putText(panel, line[:72], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 220, 235), 1, cv2.LINE_AA)
            y += 15
        return panel

    @staticmethod
    def _stack_panels(frame: np.ndarray, state_panel: np.ndarray, llm_panel: np.ndarray) -> np.ndarray:
        left_h = frame.shape[0]
        right = np.vstack([state_panel, llm_panel])
        if right.shape[0] < left_h:
            pad = np.zeros((left_h - right.shape[0], right.shape[1], 3), dtype=right.dtype)
            right = np.vstack([right, pad])
        elif right.shape[0] > left_h:
            right = right[:left_h, :, :]
        return np.hstack([frame, right])

    def _save_snapshot(self, frame: np.ndarray, state: GameState) -> tuple[Path, Path]:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        image_path = self.snapshot_dir / f"state_{stamp}.png"
        json_path = self.snapshot_dir / f"state_{stamp}.json"

        cv2.imwrite(str(image_path), frame)
        payload = {
            "state": state.model_dump(mode="python"),
            "action": self.current_action.model_dump(mode="python"),
            "action_history": list(self.action_history),
            "llm": {
                "count": self.llm_call_count,
                "avg_latency_ms": self._avg_llm_latency_ms(),
                "last_prompt": self.last_prompt,
                "last_response": self.last_response,
                "parse_status": self.last_parse_status,
            },
            "timing": {
                "capture_fps": self.capture.fps,
                "build_ms": self.last_build_ms,
                "module_timing_ms": self.state_builder.get_timing_stats(),
            },
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2)
        print(f"Saved snapshot: {image_path.name}, {json_path.name}")
        return image_path, json_path

    def _build_web_payload(self, state: GameState) -> dict[str, Any]:
        return {
            "state_panel": {
                "summary": state.summary(),
                "game_state": state.model_dump(mode="python"),
                "timings_ms": self.state_builder.get_timing_stats(),
                "fps": self.capture.fps,
            },
            "action_panel": {
                "current_action": self.current_action.model_dump(mode="python"),
                "history": list(self.action_history),
            },
            "llm_panel": {
                "count": self.llm_call_count,
                "avg_latency_ms": self._avg_llm_latency_ms(),
                "last_prompt": _truncate(self.last_prompt, 800),
                "last_response": _truncate(self.last_response, 800),
                "parse_status": self.last_parse_status,
            },
        }

    def _toggle_selected_roi(self) -> None:
        if not self._roi_names:
            return
        name = self._roi_names[self._selected_roi_idx]
        self._roi_toggle[name] = not self._roi_toggle.get(name, True)

    def _avg_llm_latency_ms(self) -> float:
        if self.llm_call_count <= 0:
            return 0.0
        return self.llm_total_latency_ms / float(self.llm_call_count)

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        candidate = self.project_root / path
        if candidate.exists():
            return candidate
        return path.resolve()


def main() -> None:
    """Launch viewer using config mode selection."""
    root = Path(__file__).resolve().parents[1]
    viewer = StateViewer(project_root=root)
    viewer.run()


if __name__ == "__main__":
    main()
