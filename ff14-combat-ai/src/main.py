"""Main async orchestrator for FF14 combat automation."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import signal
import time
from typing import Any

import yaml

from src.brain.decision import ActionHistory, DecisionParser
from src.brain.llm_client import LLMClient
from src.brain.prompt_builder import PromptBuilder
from src.capture.screen import ScreenCapture
from src.executor.input_sim import InputExecutor
from src.models.action import Action, ActionType
from src.models.game_state import GameState
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader, load_color_profiles
from src.perception.enemy_list_reader import EnemyListReader
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.party_reader import PartyReader
from src.perception.roi_manager import ROIManager
from src.perception.state_builder import StateBuilder
from src.recorder import CombatRecorder, TrainingMode
from src.strategy.rules import RuleEngine
from src.strategy.state_change import StateChangeDetector

_RESET = "\033[0m"
_COLORS = {
    "critical": "\033[91m",
    "high": "\033[93m",
    "normal": "\033[96m",
}


class CombatAI:
    """Main loop controller tying capture, perception, strategy, LLM, and execution."""

    def __init__(self, config_path: str = "config/default.yaml"):
        self.project_root = Path(__file__).resolve().parents[1]
        self.config_path = self._resolve_path(config_path)
        self.config = self._load_yaml(self.config_path)

        self.capture_cfg = dict(self.config.get("capture", {}))
        self.strategy_cfg = dict(self.config.get("strategy", {}))
        self.llm_cfg = dict(self.config.get("llm", {}))
        self.executor_cfg = dict(self.config.get("executor", {}))
        self.perception_cfg = dict(self.config.get("perception", {}))
        self.roi_cfg = dict(self.config.get("roi", {}))
        self.recording_cfg = dict(self.config.get("recording", {}))

        self.job_name = str(self.config.get("job", "black_mage"))
        self.fight_name = self.config.get("fight")
        self.job_config_path = self._resolve_job_config(self.job_name)
        self.fight_config_path = self._resolve_fight_config(self.fight_name)
        self.job_config = self._load_yaml(self.job_config_path) if self.job_config_path else {}

        self.logger = self._setup_logging()
        self.running = False
        self.debug_overlay = False
        self.force_llm = False
        self._last_state: GameState | None = None
        self._last_stats_log = 0.0
        self._llm_call_times: deque[float] = deque(maxlen=2048)
        self._llm_timeout_sec = float(self.llm_cfg.get("timeout_ms", 2000)) / 1000.0
        self._loop_target_interval = 1.0 / max(int(self.capture_cfg.get("target_fps", 15)), 1)

        self._hotkey_backend: str | None = None
        self._hotkey_listener: Any = None
        self._hotkey_handles: list[Any] = []
        self._max_iterations: int | None = None  # test hook
        self.record_enabled = bool(self.recording_cfg.get("enabled", False))
        self.training_mode_enabled = False
        self.recorder: CombatRecorder | None = None

        self.capture = self._build_capture()
        self.roi_manager = self._build_roi_manager()
        self.bar_reader = self._build_bar_reader()
        self.icon_detector = self._build_icon_detector()
        self.ocr_reader = self._build_ocr_reader()
        self.aoe_detector = self._build_aoe_detector()
        self.party_reader = self._build_party_reader()
        self.enemy_list_reader = self._build_enemy_list_reader()
        self.state_builder = self._build_state_builder()
        self.llm = LLMClient(self.llm_cfg)
        self.prompt_builder = PromptBuilder(
            self.job_config_path if self.job_config_path else self.job_config,
            self.fight_config_path,
        )
        self.decision = DecisionParser(self.executor_cfg.get("keybind_map", {}))
        executor_cfg = dict(self.executor_cfg)
        executor_cfg.setdefault("enabled", False)
        self.executor = InputExecutor(executor_cfg)
        self.rule_engine = RuleEngine(self._build_rule_engine_config())
        self.state_change = StateChangeDetector(self.strategy_cfg)
        self.history = ActionHistory()

    async def run(self):
        """Run the async combat loop until stopped."""
        self.running = True
        self._print_startup_banner()

        llm_ok = await asyncio.to_thread(self.llm.health_check)
        if llm_ok:
            self.logger.info("LLM health check OK")
        else:
            self.logger.warning("LLM health check failed; using rules/fallbacks until available")

        self._maybe_start_recording()
        self.capture.start()
        iteration = 0

        try:
            while self.running:
                loop_start = time.perf_counter()
                frame, timestamp = self.capture.get_frame()
                if frame.size == 0 or timestamp == 0.0:
                    await asyncio.sleep(min(0.05, self._loop_target_interval))
                    continue

                state = self.state_builder.build_state_parallel(frame, timestamp)
                rule_action = self.rule_engine.evaluate(state)
                frame_index = self._record_frame_state(frame, state, timestamp)
                self._record_rule_eval(rule_action, state, timestamp, frame_index)

                if rule_action is not None and self._is_critical_rule_action(rule_action):
                    self._execute_and_record(
                        rule_action,
                        timestamp,
                        state,
                        source="rule:critical",
                        frame_index=frame_index,
                    )
                    self._last_state = state
                    self._record_loop_metrics(
                        timestamp=timestamp,
                        frame_index=frame_index,
                        loop_start=loop_start,
                    )
                    await self._sleep_for_rate(loop_start)
                    iteration += 1
                    if self._max_iterations is not None and iteration >= self._max_iterations:
                        self.stop()
                    continue

                should_call_llm, reasons = self._should_consult_llm(state)
                if should_call_llm:
                    priority = self.state_change.get_priority(reasons)
                    action = await self._query_and_parse_action(
                        state,
                        reasons,
                        priority,
                        rule_action,
                        frame_index=frame_index,
                    )
                    self.state_change.mark_llm_call(timestamp=state.timestamp)
                    self._llm_call_times.append(float(timestamp))
                    self._execute_and_record(
                        action,
                        timestamp,
                        state,
                        source=f"llm:{priority}",
                        frame_index=frame_index,
                    )
                elif rule_action is not None:
                    self._execute_and_record(
                        rule_action,
                        timestamp,
                        state,
                        source="rule",
                        frame_index=frame_index,
                    )

                self._last_state = state
                self._maybe_log_perception_stats(now=time.time())
                self._record_loop_metrics(
                    timestamp=timestamp,
                    frame_index=frame_index,
                    loop_start=loop_start,
                )
                await self._sleep_for_rate(loop_start)

                iteration += 1
                if self._max_iterations is not None and iteration >= self._max_iterations:
                    self.stop()
        finally:
            self.capture.stop()
            self.executor.emergency_stop()
            self._stop_recording_if_needed()
            self._stop_hotkey_listener()
            self.running = False

    def start(self):
        """Start the AI loop with signal handlers and keyboard hotkeys."""
        if self.training_mode_enabled:
            self._run_training_mode()
            return
        self._register_signal_handlers()
        self._start_hotkey_listener()
        asyncio.run(self.run())

    def stop(self):
        """Request graceful shutdown on the next loop iteration."""
        self.running = False

    def apply_runtime_overrides(
        self,
        *,
        job: str | None = None,
        fight: str | None = None,
        dry_run: bool | None = None,
        debug: bool | None = None,
        record: bool | None = None,
        training_mode: bool | None = None,
    ) -> None:
        """Apply CLI overrides after initialization."""
        changed_prompt = False

        if job:
            self.job_name = job
            self.job_config_path = self._resolve_job_config(job)
            self.job_config = self._load_yaml(self.job_config_path) if self.job_config_path else {}
            self.rule_engine = RuleEngine(self._build_rule_engine_config())
            self.state_builder.job_name = job
            changed_prompt = True

        if fight is not None:
            self.fight_name = fight
            self.fight_config_path = self._resolve_fight_config(fight)
            changed_prompt = True

        if changed_prompt:
            self.prompt_builder = PromptBuilder(
                self.job_config_path if self.job_config_path else self.job_config,
                self.fight_config_path,
            )

        if dry_run is not None:
            self.executor.enabled = not bool(dry_run)

        if debug is not None:
            self.debug_overlay = bool(debug)

        if record is not None:
            self.record_enabled = bool(record)

        if training_mode is not None:
            self.training_mode_enabled = bool(training_mode)
            if self.training_mode_enabled:
                self.executor.enabled = False

    def _query_system_prompt(self, priority: str, state: GameState, reasons: list[str]) -> tuple[str, str]:
        system = self.prompt_builder.build_system_prompt()
        if priority == "critical":
            prompt = self.prompt_builder.build_prompt_minimal(state, reasons)
        else:
            prompt = self.prompt_builder.build_user_prompt(
                state=state,
                trigger_reasons=reasons,
                priority=priority,
                recent_actions=self.history.recent(3),
            )
        return system, prompt

    async def _query_and_parse_action(
        self,
        state: GameState,
        reasons: list[str],
        priority: str,
        fallback_rule_action: Action | None,
        frame_index: int | None = None,
    ) -> Action:
        system, prompt = self._query_system_prompt(priority, state, reasons)
        start = time.perf_counter()
        raw_response: str = ""
        action_for_log: Action = Action.wait("llm_no_action")
        try:
            response = await asyncio.wait_for(
                self.llm.query(prompt=prompt, system_prompt=system, priority=priority),
                timeout=max(0.1, self._llm_timeout_sec),
            )
            raw_response = response if isinstance(response, str) else json.dumps(response, ensure_ascii=True)
            action = self.decision.parse_llm_response(raw_response)
            action = self.decision.resolve_keybind(action)
            action = self.decision.validate_action(action, state)
            action_for_log = action
            return action
        except (asyncio.TimeoutError, TimeoutError):
            action_for_log = fallback_rule_action or Action.wait("llm_timeout")
            return action_for_log
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            self.logger.exception("LLM query failed: %s", exc)
            action_for_log = fallback_rule_action or Action.wait("llm_error")
            return action_for_log
        finally:
            latency_ms = (time.perf_counter() - start) * 1000.0
            self.logger.info(
                "llm_call priority=%s reasons=%s latency_ms=%.2f prompt=%s response=%s action=%s",
                priority,
                reasons,
                latency_ms,
                prompt,
                raw_response,
                json.dumps(action_for_log.model_dump(mode="python"), ensure_ascii=True),
            )
            if self.recorder is not None and self.recorder.is_recording:
                self.recorder.log_llm_event(
                    time_sec=float(state.timestamp),
                    prompt=prompt,
                    response=raw_response,
                    latency_ms=latency_ms,
                    action=action_for_log,
                    frame_index=frame_index,
                )

    def _execute_and_record(
        self,
        action: Action,
        timestamp: float,
        state: GameState,
        source: str,
        frame_index: int | None = None,
    ) -> None:
        executed = self.executor.execute(action)
        if executed:
            self.history.add(action, timestamp)

        priority = "critical" if self._is_critical_rule_action(action) else "normal"
        color = _COLORS.get(priority, _COLORS["normal"])
        console = (
            f"{color}[{source}] action={action.type.value} ability={action.ability_name} "
            f"direction={action.direction} reason={action.reason} state={state.summary()}{_RESET}"
        )
        print(console)

        if self.executor.input_log:
            last_input = self.executor.input_log[-1]
            if "event" not in last_input:
                self.logger.info("input_event %s", json.dumps(last_input, ensure_ascii=True))
        else:
            last_input = None

        if self.recorder is not None and self.recorder.is_recording:
            self.recorder.log_action_event(
                time_sec=float(timestamp),
                action=action,
                source=source,
                executed=executed,
                frame_index=frame_index,
                executed_keybind=last_input if isinstance(last_input, dict) else None,
            )

        if self.debug_overlay:
            timings = self.state_builder.get_timing_stats()
            print(f"DEBUG timings={timings} capture_fps={self.capture.fps:.2f}")

    def _record_frame_state(self, frame: Any, state: GameState, timestamp: float) -> int | None:
        if self.recorder is None or not self.recorder.is_recording:
            return None
        return self.recorder.record_frame_state(
            frame=frame,
            state=state,
            timestamp=float(timestamp),
            jpeg_quality=int(self.recording_cfg.get("jpeg_quality", 70)),
        )

    def _record_rule_eval(
        self,
        rule_action: Action | None,
        state: GameState,
        timestamp: float,
        frame_index: int | None,
    ) -> None:
        if self.recorder is None or not self.recorder.is_recording:
            return
        self.recorder.log_rule_evaluation(
            time_sec=float(timestamp),
            state_summary=state.summary(),
            rule_action=rule_action,
            frame_index=frame_index,
        )

    def _record_loop_metrics(self, *, timestamp: float, frame_index: int | None, loop_start: float) -> None:
        if self.recorder is None or not self.recorder.is_recording:
            return
        loop_ms = (time.perf_counter() - loop_start) * 1000.0
        self.recorder.log_metrics(
            time_sec=float(timestamp),
            frame_index=frame_index,
            fps=float(self.capture.fps),
            latency_breakdown=self.state_builder.get_timing_stats(),
            extra={"loop_latency_ms": loop_ms},
        )

    def _maybe_start_recording(self) -> None:
        if not self.record_enabled:
            return
        if self.recorder is not None and self.recorder.is_recording:
            return
        raw_output = Path(str(self.recording_cfg.get("output_dir", "recordings")))
        output_path = raw_output if raw_output.is_absolute() else (self.project_root / raw_output)
        self.recorder = CombatRecorder(str(output_path))
        self.recorder.start_recording(
            {
                "job": self.job_name,
                "fight": self.fight_name,
                "config_snapshot": self.config,
            }
        )
        self.logger.info("Recording enabled: %s", self.recorder.session_dir)

    def _stop_recording_if_needed(self) -> None:
        if self.recorder is None:
            return
        if not self.recorder.is_recording:
            return
        session_path = self.recorder.stop_recording()
        self.logger.info("Recording saved: %s", session_path)

    def _run_training_mode(self) -> None:
        self._register_signal_handlers()
        self._maybe_start_recording()

        last_state: GameState | None = None

        def _recommend_action(state: GameState) -> Action:
            nonlocal last_state
            rule_action = self.rule_engine.evaluate(state)
            if last_state is None:
                should_call, reasons = True, ["initial_state"]
            else:
                should_call, reasons = self.state_change.should_call_llm(last_state, state)
            if should_call:
                priority = self.state_change.get_priority(reasons)
                try:
                    action = asyncio.run(
                        self._query_and_parse_action(
                            state=state,
                            reasons=reasons,
                            priority=priority,
                            fallback_rule_action=rule_action,
                            frame_index=None,
                        )
                    )
                except Exception:
                    action = rule_action or Action.wait("training_llm_error")
            else:
                action = rule_action or Action.wait("training_no_change")
            last_state = state
            return action

        training_mode = TrainingMode(
            {
                "capture_instance": self.capture,
                "state_builder": self.state_builder,
                "ai_action_provider": _recommend_action,
                "keybind_map": self.executor.keybind_map,
                "recorder": self.recorder,
                "output_dir": self.project_root / "reports" / "training_mode",
                "poll_interval_sec": self._loop_target_interval,
                "max_iterations": self._max_iterations,
            }
        )

        mode = "TRAINING (recording)" if self.record_enabled else "TRAINING"
        print(f"FF14 Combat AI | mode={mode}")
        report = training_mode.run()
        self._stop_recording_if_needed()
        print(
            "TrainingMode summary: "
            f"agreement={report['agreement_rate'] * 100:.1f}% "
            f"compared={report['compared']}"
        )

    def _should_consult_llm(self, state: GameState) -> tuple[bool, list[str]]:
        if self.force_llm:
            self.force_llm = False
            return True, ["forced_llm_call"]
        if self._last_state is None:
            return True, ["initial_state"]
        return self.state_change.should_call_llm(self._last_state, state)

    async def _sleep_for_rate(self, loop_start: float) -> None:
        elapsed = time.perf_counter() - loop_start
        delay = max(0.0, self._loop_target_interval - elapsed)
        await asyncio.sleep(delay)

    def _maybe_log_perception_stats(self, now: float) -> None:
        if now - self._last_stats_log < 10.0:
            return
        self._last_stats_log = now
        timings = self.state_builder.get_timing_stats()
        llm_rate = self._llm_calls_per_minute(now)
        self.logger.info(
            "perception_stats capture_fps=%.2f llm_calls_per_min=%.2f timing_ms=%s",
            self.capture.fps,
            llm_rate,
            json.dumps(timings, ensure_ascii=True, sort_keys=True),
        )

    def _llm_calls_per_minute(self, now: float) -> float:
        cutoff = now - 60.0
        while self._llm_call_times and self._llm_call_times[0] < cutoff:
            self._llm_call_times.popleft()
        return float(len(self._llm_call_times))

    @staticmethod
    def _is_critical_rule_action(action: Action) -> bool:
        if action.type == ActionType.DODGE:
            return True
        reason = action.reason.lower()
        return (
            "survival" in reason
            or "critical" in reason
            or "interrupt" in reason
            or "aoe" in reason
        )

    def _register_signal_handlers(self) -> None:
        def _on_signal(_signum: int, _frame: Any) -> None:
            self.logger.info("Signal received; stopping CombatAI")
            self.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _on_signal)
            except Exception:
                continue

    def _start_hotkey_listener(self) -> None:
        if self._hotkey_backend is not None:
            return
        try:
            import keyboard  # type: ignore

            self._hotkey_backend = "keyboard"
            self._hotkey_handles = [
                keyboard.add_hotkey("f10", lambda: self._handle_hotkey("f10")),
                keyboard.add_hotkey("f11", lambda: self._handle_hotkey("f11")),
                keyboard.add_hotkey("f12", lambda: self._handle_hotkey("f12")),
                keyboard.add_hotkey("f9", lambda: self._handle_hotkey("f9")),
            ]
            self.logger.info("Hotkey backend active: keyboard")
            return
        except Exception:
            pass

        try:
            from pynput import keyboard as pynput_keyboard  # type: ignore

            key_map = {
                pynput_keyboard.Key.f10: "f10",
                pynput_keyboard.Key.f11: "f11",
                pynput_keyboard.Key.f12: "f12",
                pynput_keyboard.Key.f9: "f9",
            }

            def on_press(key: Any) -> None:
                mapped = key_map.get(key)
                if mapped:
                    self._handle_hotkey(mapped)

            listener = pynput_keyboard.Listener(on_press=on_press)
            listener.daemon = True
            listener.start()
            self._hotkey_listener = listener
            self._hotkey_backend = "pynput"
            self.logger.info("Hotkey backend active: pynput")
            return
        except Exception:
            self.logger.warning("No hotkey backend available (keyboard/pynput missing)")

    def _stop_hotkey_listener(self) -> None:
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

    def _handle_hotkey(self, key_name: str) -> None:
        if key_name == "f10":
            self.executor.enabled = not self.executor.enabled
            self.logger.info("F10: execution enabled=%s", self.executor.enabled)
        elif key_name == "f11":
            self.debug_overlay = not self.debug_overlay
            self.logger.info("F11: debug overlay=%s", self.debug_overlay)
        elif key_name == "f12":
            self.executor.emergency_stop()
            self.executor.enabled = False
            self.logger.warning("F12: emergency stop executed, execution disabled")
        elif key_name == "f9":
            self.force_llm = True
            self.logger.info("F9: force LLM call on next loop")

    def _print_startup_banner(self) -> None:
        mode = "LIVE" if self.executor.enabled else "DRY-RUN"
        record = "on" if self.record_enabled else "off"
        banner = [
            "=" * 70,
            f"FF14 Combat AI | mode={mode}",
            f"config={self.config_path}",
            f"job={self.job_name} fight={self.fight_name or 'none'}",
            f"recording={record}",
            f"capture_backend={self.capture.backend} target_fps={self.capture.target_fps}",
            f"llm_endpoint={self.llm.endpoint} model={self.llm.model}",
            "=" * 70,
        ]
        print("\n".join(banner))

    def _build_capture(self) -> ScreenCapture:
        return ScreenCapture(self.capture_cfg)

    def _build_roi_manager(self) -> ROIManager:
        roi_path = self.project_root / "config" / "rois.yaml"
        if roi_path.exists():
            return ROIManager(roi_path)
        return ROIManager(self.roi_cfg)

    def _build_bar_reader(self) -> BarReader:
        color_profiles = load_color_profiles(self.project_root / "config" / "color_profiles.yaml")
        return BarReader(color_profiles)

    def _build_icon_detector(self) -> IconDetector:
        template_dir = self.project_root / "training" / "templates"
        cfg = dict(self.perception_cfg.get("icon_detector", {}))
        cfg.setdefault("job", self.job_name)
        return IconDetector(template_dir, cfg)

    def _build_ocr_reader(self) -> OCRReader:
        cfg = dict(self.perception_cfg.get("ocr_reader", {}))
        if not cfg:
            cfg = {"engine": "easyocr", "lang": "en", "gpu": False}
        return OCRReader(cfg)

    def _build_aoe_detector(self) -> AOEDetector:
        cfg = dict(self.perception_cfg.get("aoe_detector", {}))
        game_world = self.roi_manager.get_region("game_world")
        if game_world and "world_roi" not in cfg:
            cfg["world_roi"] = {"x": game_world[0], "y": game_world[1], "w": game_world[2], "h": game_world[3]}
        configured_model_path = cfg.pop("model_path", None)
        if configured_model_path:
            path = Path(str(configured_model_path))
            model_path = path if path.is_absolute() else (self.project_root / path)
        else:
            model_path = self.project_root / "training" / "yolo" / "best.pt"
        return AOEDetector(model_path, cfg)

    def _build_state_builder(self) -> StateBuilder:
        cfg = dict(self.perception_cfg.get("state_builder", {}))
        cfg.setdefault("job", self.job_name)
        cfg.setdefault("role", self.job_config.get("role", self.strategy_cfg.get("role", "dps")))
        return StateBuilder(
            config=cfg,
            roi_manager=self.roi_manager,
            bar_reader=self.bar_reader,
            icon_detector=self.icon_detector,
            ocr_reader=self.ocr_reader,
            aoe_detector=self.aoe_detector,
            party_reader=self.party_reader,
            enemy_list_reader=self.enemy_list_reader,
        )

    def _build_party_reader(self) -> PartyReader | None:
        cfg = dict(self.perception_cfg.get("party_reader", {}))
        if not cfg:
            return None
        party_region = self.roi_manager.get_region("party_list")
        if party_region is not None and "party_list_roi" not in cfg:
            cfg["party_list_roi"] = {
                "x": party_region[0],
                "y": party_region[1],
                "w": party_region[2],
                "h": party_region[3],
            }
        cfg.setdefault("ocr_reader", self.ocr_reader)
        return PartyReader(cfg)

    def _build_enemy_list_reader(self) -> EnemyListReader | None:
        cfg = dict(self.perception_cfg.get("enemy_list_reader", {}))
        if not cfg:
            return None
        enemy_region = self.roi_manager.get_region("enemy_list")
        if enemy_region is not None and "enemy_list_roi" not in cfg:
            cfg["enemy_list_roi"] = {
                "x": enemy_region[0],
                "y": enemy_region[1],
                "w": enemy_region[2],
                "h": enemy_region[3],
            }
        cfg.setdefault("name_reader", None)
        return EnemyListReader(cfg)

    def _build_rule_engine_config(self) -> dict[str, Any]:
        merged = dict(self.strategy_cfg)
        for key in (
            "role",
            "rules",
            "priority_rules",
            "gcd_abilities",
            "ogcd_abilities",
            "defensive_abilities",
            "interrupt_abilities",
            "sprint_ability",
            "interruptible_casts",
            "dot_ability",
            "dot_refresh_sec",
            "healer_filler",
            "melee_combo",
            "party_heal_abilities",
            "provoke_ability",
            "add_target_policy",
        ):
            if key in self.job_config:
                merged[key] = self.job_config[key]
        return merged

    def _setup_logging(self) -> logging.Logger:
        logger = logging.getLogger("combat_ai")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if logger.handlers:
            return logger

        logs_dir = self.project_root / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / "combat_ai.log",
            maxBytes=5_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )

        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s"))

        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        return logger

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        candidate = self.project_root / path
        if candidate.exists():
            return candidate
        return path.resolve()

    def _resolve_job_config(self, job_name: str | None) -> Path | None:
        if not job_name:
            return None
        jobs_dir = self.project_root / "config" / "jobs"
        direct = jobs_dir / f"{job_name}.yaml"
        if direct.exists():
            return direct
        return None

    def _resolve_fight_config(self, fight_name: str | None) -> Path | None:
        if not fight_name:
            return None
        fights_dir = self.project_root / "config" / "fights"
        direct = fights_dir / f"{fight_name}.yaml"
        if direct.exists():
            return direct

        prefixed = sorted(fights_dir.glob(f"{fight_name}*.yaml"))
        if prefixed:
            return prefixed[0]
        return None

    @staticmethod
    def _load_yaml(path: Path | None) -> dict[str, Any]:
        if path is None or not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return dict(data) if isinstance(data, dict) else {}


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FF14 Combat AI")
    parser.add_argument("--config", default="config/default.yaml", help="Path to config YAML")
    parser.add_argument("--job", default=None, help="Job config name (e.g. black_mage)")
    parser.add_argument("--fight", default=None, help="Fight config name (e.g. p12s)")
    parser.add_argument("--dry-run", action="store_true", help="Disable real input execution")
    parser.add_argument("--record", action="store_true", help="Enable combat session recording")
    parser.add_argument("--training-mode", action="store_true", help="Run AI-vs-human comparison mode")
    parser.add_argument("--calibrate", action="store_true", help="Run ROI calibration tool")
    parser.add_argument("--debug", action="store_true", help="Enable debug overlay prints")
    return parser


def run() -> None:
    """Legacy convenience entrypoint."""
    CombatAI().start()


def main() -> None:
    """CLI entrypoint."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.calibrate:
        from tools.roi_calibrator import main as run_calibrator

        run_calibrator()
        return

    ai = CombatAI(config_path=args.config)
    ai.apply_runtime_overrides(
        job=args.job,
        fight=args.fight,
        dry_run=args.dry_run,
        debug=args.debug,
        record=args.record,
        training_mode=args.training_mode,
    )
    ai.start()


if __name__ == "__main__":
    main()
