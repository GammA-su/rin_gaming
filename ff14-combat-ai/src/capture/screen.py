"""Screen capture module with threaded mss/dxcam backends."""

from __future__ import annotations

import platform
import threading
import time
from collections import deque
from typing import Any

import numpy as np

try:
    import mss
except Exception:  # pragma: no cover - optional dependency
    mss = None  # type: ignore[assignment]

try:
    import dxcam
except Exception:  # pragma: no cover - optional dependency
    dxcam = None  # type: ignore[assignment]


Rect = tuple[int, int, int, int]


class ScreenCapture:
    """Background screen capture service for FF14 CV pipelines."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize capture from `config/default.yaml` capture settings."""
        self._config = dict(config)
        self.target_fps = max(int(self._config.get("target_fps", 15)), 1)
        self.monitor_index = int(self._config.get("monitor_index", 1))

        backend_value = str(
            self._config.get("backend", self._config.get("capture_method", "auto"))
        ).lower()
        self.backend = self._resolve_backend(backend_value)

        self.capture_crop = self._parse_rect(
            self._config.get("crop", self._config.get("crop_region"))
        )
        roi_source = self._config.get("rois", self._config.get("roi", {}))
        self.rois = self._parse_named_rois(roi_source)

        self._lock = threading.Lock()
        self._frames: deque[tuple[np.ndarray, float]] = deque(maxlen=5)
        self._capture_times: deque[float] = deque(maxlen=120)
        self._fps = 0.0
        self._timing_stats: dict[str, float] = {
            "capture_fps": 0.0,
            "last_frame_interval_ms": 0.0,
            "last_capture_duration_ms": 0.0,
        }

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._dxcam_camera: Any = None
        self._dxcam_outputs_bgr = True

    def start(self) -> None:
        """Start continuous frame capture in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="screen-capture", daemon=True)
        self._thread.start()

    def get_frame(self) -> tuple[np.ndarray, float]:
        """Return the latest frame and timestamp without blocking."""
        with self._lock:
            if not self._frames:
                return np.empty((0, 0, 3), dtype=np.uint8), 0.0
            frame, timestamp = self._frames[-1]
            return frame.copy(), timestamp

    def get_roi(self, frame: np.ndarray, roi_name: str) -> np.ndarray:
        """Crop and return a named ROI from the provided frame."""
        if roi_name not in self.rois:
            raise KeyError(f"Unknown ROI: {roi_name}")

        x, y, w, h = self.rois[roi_name]
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + max(0, w))
        y2 = min(frame_h, y + max(0, h))

        if x1 >= x2 or y1 >= y2:
            return np.empty((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype)

        return frame[y1:y2, x1:x2].copy()

    def stop(self) -> None:
        """Stop background capture and release backend resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._teardown_backend()

    @property
    def fps(self) -> float:
        """Current measured capture FPS."""
        with self._lock:
            return self._fps

    @property
    def timing_stats(self) -> dict[str, float]:
        """Timing statistics including frame interval and capture duration."""
        with self._lock:
            return dict(self._timing_stats)

    def _capture_loop(self) -> None:
        if self.backend == "dxcam":
            self._capture_loop_dxcam()
            return
        self._capture_loop_mss()

    def _capture_loop_mss(self) -> None:
        if mss is None:
            return

        frame_period = 1.0 / float(self.target_fps)
        with mss.mss() as sct:
            monitor = self._select_mss_monitor(sct.monitors)
            next_deadline = time.perf_counter()

            while not self._stop_event.is_set():
                capture_start = time.perf_counter()
                raw = sct.grab(monitor)
                frame = np.asarray(raw, dtype=np.uint8)[:, :, :3]
                frame = self._apply_capture_crop(frame)

                timestamp = time.time()
                capture_end = time.perf_counter()
                self._push_frame(frame, timestamp, capture_end - capture_start)

                next_deadline += frame_period
                sleep_for = next_deadline - time.perf_counter()
                if sleep_for > 0:
                    time.sleep(sleep_for)
                else:
                    next_deadline = time.perf_counter()

    def _capture_loop_dxcam(self) -> None:
        if dxcam is None:
            self._capture_loop_mss()
            return

        output_idx = max(self.monitor_index - 1, 0)
        try:
            self._dxcam_camera = dxcam.create(output_idx=output_idx, output_color="BGR")
            self._dxcam_outputs_bgr = True
        except TypeError:
            self._dxcam_camera = dxcam.create(output_idx=output_idx)
            self._dxcam_outputs_bgr = False

        if self._dxcam_camera is None:
            self._capture_loop_mss()
            return

        self._dxcam_camera.start(target_fps=self.target_fps, video_mode=True)

        try:
            while not self._stop_event.is_set():
                capture_start = time.perf_counter()
                frame = self._dxcam_camera.get_latest_frame()
                if frame is None:
                    time.sleep(0.001)
                    continue

                frame = np.asarray(frame)
                if frame.ndim == 3 and frame.shape[2] == 4:
                    frame = frame[:, :, :3]
                if not self._dxcam_outputs_bgr:
                    frame = frame[:, :, ::-1]

                frame = self._apply_capture_crop(frame)

                timestamp = time.time()
                capture_end = time.perf_counter()
                self._push_frame(frame, timestamp, capture_end - capture_start)

                time.sleep(0.001)
        finally:
            self._teardown_backend()

    def _teardown_backend(self) -> None:
        if self._dxcam_camera is None:
            return
        try:
            self._dxcam_camera.stop()
        except Exception:
            pass
        self._dxcam_camera = None

    def _push_frame(self, frame: np.ndarray, timestamp: float, capture_duration_sec: float = 0.0) -> None:
        """Store a frame in the ring buffer and update timing statistics."""
        now = time.perf_counter()
        with self._lock:
            self._frames.append((frame.copy(), timestamp))
            self._capture_times.append(now)

            if len(self._capture_times) >= 2:
                elapsed = self._capture_times[-1] - self._capture_times[0]
                if elapsed > 0:
                    self._fps = (len(self._capture_times) - 1) / elapsed
            self._timing_stats["capture_fps"] = self._fps
            self._timing_stats["last_capture_duration_ms"] = capture_duration_sec * 1000.0

            if len(self._capture_times) >= 2:
                interval = self._capture_times[-1] - self._capture_times[-2]
                self._timing_stats["last_frame_interval_ms"] = interval * 1000.0

    def _apply_capture_crop(self, frame: np.ndarray) -> np.ndarray:
        if self.capture_crop is None:
            return frame

        x, y, w, h = self.capture_crop
        frame_h, frame_w = frame.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(frame_w, x + max(0, w))
        y2 = min(frame_h, y + max(0, h))

        if x1 >= x2 or y1 >= y2:
            return np.empty((0, 0, frame.shape[2] if frame.ndim == 3 else 1), dtype=frame.dtype)
        return frame[y1:y2, x1:x2]

    def _resolve_backend(self, backend_value: str) -> str:
        windows = platform.system().lower() == "windows"
        if backend_value == "auto":
            if windows and dxcam is not None:
                return "dxcam"
            return "mss"
        if backend_value == "dxcam":
            if windows and dxcam is not None:
                return "dxcam"
            return "mss"
        return "mss"

    def _select_mss_monitor(self, monitors: Any) -> dict[str, int]:
        if not monitors:
            return {"left": 0, "top": 0, "width": 1920, "height": 1080}

        if 0 <= self.monitor_index < len(monitors):
            return monitors[self.monitor_index]

        if 1 < len(monitors):
            return monitors[1]
        return monitors[0]

    @staticmethod
    def _parse_rect(value: Any) -> Rect | None:
        if value is None:
            return None
        if isinstance(value, dict):
            keys = ("x", "y", "w", "h")
            if all(key in value for key in keys):
                return (
                    int(value["x"]),
                    int(value["y"]),
                    int(value["w"]),
                    int(value["h"]),
                )
        if isinstance(value, (list, tuple)) and len(value) == 4:
            x, y, w, h = value
            return int(x), int(y), int(w), int(h)
        raise ValueError(f"Invalid rectangle config: {value!r}")

    def _parse_named_rois(self, value: Any) -> dict[str, Rect]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("ROIs must be a dict of name -> rect")

        parsed: dict[str, Rect] = {}
        for name, rect_data in value.items():
            try:
                rect = self._parse_rect(rect_data)
            except ValueError:
                continue
            if rect is not None:
                parsed[str(name)] = rect
        return parsed


class ScreenCapturer:
    """Compatibility shim for legacy callsites expecting `capture_frame()`."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._capture = ScreenCapture(config)
        self._capture.start()

    def capture_frame(self) -> np.ndarray | None:
        """Return latest frame or None if no frame is available yet."""
        frame, _ = self._capture.get_frame()
        if frame.size == 0:
            return None
        return frame

    def stop(self) -> None:
        """Stop the underlying capture service."""
        self._capture.stop()
