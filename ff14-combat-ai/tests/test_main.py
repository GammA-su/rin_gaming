"""Integration-style tests for CombatAI main loop orchestration."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import src.main as main_module
from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, EntityState, GameState, JobGauge, PlayerState


def _build_state(timestamp: float) -> GameState:
    return GameState(
        timestamp=timestamp,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.9,
            mp_pct=0.7,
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
            hp_pct=0.95,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=[],
        ground_aoes=[],
        fight_time_sec=10.0,
        phase=1,
    )


def _write_config(path: Path, enabled: bool = False) -> None:
    payload = {
        "capture": {"target_fps": 15, "monitor_index": 1, "capture_method": "mss"},
        "llm": {"endpoint_url": "http://localhost:8080/v1/chat/completions", "model_name": "mock"},
        "executor": {"enabled": enabled, "keybind_map": {"fire_iv": "1"}},
        "strategy": {"llm_call_interval_ms": 100},
        "perception": {},
        "roi": {},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _patch_logger(monkeypatch) -> None:
    def fake_setup_logging(self: Any) -> logging.Logger:
        logger = logging.getLogger(f"combat_ai_test_{id(self)}")
        logger.handlers = []
        logger.addHandler(logging.NullHandler())
        logger.propagate = False
        logger.setLevel(logging.INFO)
        return logger

    monkeypatch.setattr(main_module.CombatAI, "_setup_logging", fake_setup_logging)


def _patch_common(monkeypatch, *, llm_timeout: bool = False, real_executor: bool = False) -> None:
    class FakeCapture:
        def __init__(self, _cfg: dict[str, Any]) -> None:
            self.started = False
            self.stopped = False
            self.backend = "mss"
            self.target_fps = 15

        def start(self) -> None:
            self.started = True

        def get_frame(self) -> tuple[np.ndarray, float]:
            return np.zeros((64, 64, 3), dtype=np.uint8), 100.0

        def stop(self) -> None:
            self.stopped = True

        @property
        def fps(self) -> float:
            return 15.0

    class FakeROIManager:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def get_region(self, _name: str) -> tuple[int, int, int, int] | None:
            return None

    class FakeBarReader:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class FakeIconDetector:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class FakeOCRReader:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class FakeAOEDetector:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class FakeStateBuilder:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.job_name = "black_mage"

        def build_state_parallel(self, _frame: np.ndarray, timestamp: float) -> GameState:
            return _build_state(timestamp)

        def get_timing_stats(self) -> dict[str, float]:
            return {"bars": 1.0, "ocr": 1.0}

    class FakeLLMClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.endpoint = "http://localhost:8080/v1/chat/completions"
            self.model = "mock-model"

        def health_check(self) -> bool:
            return True

        async def query(self, **_kwargs: Any) -> dict[str, Any]:
            if llm_timeout:
                raise asyncio.TimeoutError()
            return {"type": "ability", "ability_name": "fire_iv", "reason": "mock"}

    class FakePromptBuilder:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def build_system_prompt(self) -> str:
            return "system"

        def build_prompt_minimal(self, *_args: Any, **_kwargs: Any) -> str:
            return "minimal"

        def build_user_prompt(self, *_args: Any, **_kwargs: Any) -> str:
            return "user"

    class FakeDecisionParser:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def parse_llm_response(self, _raw: str) -> Action:
            return Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="parsed")

        def resolve_keybind(self, action: Action) -> Action:
            return action

        def validate_action(self, action: Action, _state: GameState) -> Action:
            return action

    class FakeExecutor:
        def __init__(self, cfg: dict[str, Any]) -> None:
            self.enabled = bool(cfg.get("enabled", False))
            self.actions: list[Action] = []
            self.stop_called = False
            self.input_log: list[dict[str, Any]] = []

        def execute(self, action: Action) -> bool:
            self.actions.append(action)
            self.input_log.append({"detail": "fake_execute", "allowed": True})
            return True

        def emergency_stop(self) -> None:
            self.stop_called = True

    class FakeRuleEngine:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def evaluate(self, _state: GameState) -> Action | None:
            return None

    class FakeStateChange:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def should_call_llm(self, _prev: GameState, _curr: GameState) -> tuple[bool, list[str]]:
            return True, ["change"]

        def get_priority(self, _reasons: list[str]) -> str:
            return "high"

        def mark_llm_call(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    class FakeHistory:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.records: list[Action] = []

        def add(self, action: Action, _timestamp: float) -> None:
            self.records.append(action)

        def recent(self, n: int = 3) -> list[Action]:
            return self.records[-n:]

    monkeypatch.setattr(main_module, "ScreenCapture", FakeCapture)
    monkeypatch.setattr(main_module, "ROIManager", FakeROIManager)
    monkeypatch.setattr(main_module, "BarReader", FakeBarReader)
    monkeypatch.setattr(main_module, "IconDetector", FakeIconDetector)
    monkeypatch.setattr(main_module, "OCRReader", FakeOCRReader)
    monkeypatch.setattr(main_module, "AOEDetector", FakeAOEDetector)
    monkeypatch.setattr(main_module, "StateBuilder", FakeStateBuilder)
    monkeypatch.setattr(main_module, "LLMClient", FakeLLMClient)
    monkeypatch.setattr(main_module, "PromptBuilder", FakePromptBuilder)
    monkeypatch.setattr(main_module, "DecisionParser", FakeDecisionParser)
    if not real_executor:
        monkeypatch.setattr(main_module, "InputExecutor", FakeExecutor)
    monkeypatch.setattr(main_module, "RuleEngine", FakeRuleEngine)
    monkeypatch.setattr(main_module, "StateChangeDetector", FakeStateChange)
    monkeypatch.setattr(main_module, "ActionHistory", FakeHistory)
    monkeypatch.setattr(main_module, "load_color_profiles", lambda _path: {})


def test_combat_ai_integration_with_all_modules_mocked(tmp_path, monkeypatch) -> None:
    _patch_logger(monkeypatch)
    _patch_common(monkeypatch)
    cfg = tmp_path / "default.yaml"
    _write_config(cfg)

    ai = main_module.CombatAI(config_path=str(cfg))
    ai._max_iterations = 1  # noqa: SLF001 - intentional test hook
    asyncio.run(ai.run())

    assert len(ai.executor.actions) == 1
    assert ai.capture.started is True
    assert ai.capture.stopped is True
    assert ai.executor.stop_called is True
    assert len(ai.history.records) == 1


def test_emergency_stop_flow_disables_execution(tmp_path, monkeypatch) -> None:
    _patch_logger(monkeypatch)
    _patch_common(monkeypatch)
    cfg = tmp_path / "default.yaml"
    _write_config(cfg, enabled=True)

    ai = main_module.CombatAI(config_path=str(cfg))
    ai.executor.enabled = True
    ai._handle_hotkey("f12")  # noqa: SLF001 - hotkey behavior test

    assert ai.executor.stop_called is True
    assert ai.executor.enabled is False


def test_llm_timeout_fallback_uses_wait_action(tmp_path, monkeypatch) -> None:
    _patch_logger(monkeypatch)
    _patch_common(monkeypatch, llm_timeout=True)
    cfg = tmp_path / "default.yaml"
    _write_config(cfg)

    ai = main_module.CombatAI(config_path=str(cfg))
    ai._max_iterations = 1  # noqa: SLF001 - intentional test hook
    asyncio.run(ai.run())

    assert ai.executor.actions
    assert ai.executor.actions[-1].type == ActionType.WAIT
    assert "llm_timeout" in ai.executor.actions[-1].reason


def test_dry_run_mode_produces_expected_output(tmp_path, monkeypatch, capsys) -> None:
    _patch_logger(monkeypatch)
    _patch_common(monkeypatch, real_executor=True)
    cfg = tmp_path / "default.yaml"
    _write_config(cfg, enabled=False)

    ai = main_module.CombatAI(config_path=str(cfg))
    ai._max_iterations = 1  # noqa: SLF001 - intentional test hook
    asyncio.run(ai.run())

    out = capsys.readouterr().out
    assert "mode=DRY-RUN" in out
    assert "[DRY RUN] Would press: 1 (fire_iv)" in out
