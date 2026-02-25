"""Tests for input execution safety and action mapping."""

from __future__ import annotations

import time

from src.executor.input_sim import InputExecutor
from src.models.action import Action, ActionType


def _base_config(enabled: bool = False) -> dict:
    return {
        "enabled": enabled,
        "key_press_duration": 0.01,
        "gcd_lock_ms": 700,
        "ogcd_delay_ms": 50,
        "movement_duration_ms": 300,
        "input_method": "directinput",
        "keybind_map": {
            "fire_iv": {"key": "1"},
            "ley_lines": {"key": "5", "modifier": "ctrl", "kind": "ogcd"},
        },
        "gcd_abilities": ["fire_iv"],
        "ogcd_abilities": ["ley_lines"],
        "max_inputs_per_second": 10,
    }


def test_dry_run_mode_logs_correct_keys(capsys) -> None:
    executor = InputExecutor(_base_config(enabled=False))
    action = Action(type=ActionType.ABILITY, ability_name="ley_lines", reason="oGCD available")

    assert executor.execute(action) is True

    out = capsys.readouterr().out
    assert "[DRY RUN] Would press: Ctrl+5 (ley_lines) - reason: oGCD available" in out


def test_gcd_lock_prevents_double_press() -> None:
    executor = InputExecutor(_base_config(enabled=False))
    action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="gcd action")

    assert executor.execute(action) is True
    assert executor.execute(action) is False
    assert executor.input_log[-1]["detail"] == "blocked:gcd_locked"


def test_dodge_maps_to_correct_movement_keys() -> None:
    executor = InputExecutor(_base_config(enabled=False))
    action = Action(type=ActionType.DODGE, direction="left", reason="aoe under player")

    assert executor.execute(action) is True
    assert "A+SHIFT" in executor.input_log[-1]["detail"]


def test_emergency_stop_releases_all_keys(monkeypatch) -> None:
    executor = InputExecutor(_base_config(enabled=True))
    down_calls: list[str] = []
    up_calls: list[str] = []

    monkeypatch.setattr(executor, "_key_down", lambda key: down_calls.append(key))
    monkeypatch.setattr(executor, "_key_up", lambda key: up_calls.append(key))

    executor._pressed_keys.update({"a", "shift"})  # noqa: SLF001 - intentional white-box test
    executor.emergency_stop()

    assert set(up_calls) == {"a", "shift"}
    assert executor._pressed_keys == set()  # noqa: SLF001 - intentional white-box test


def test_rate_limiting_blocks_excessive_inputs() -> None:
    cfg = _base_config(enabled=False)
    cfg["max_inputs_per_second"] = 1
    executor = InputExecutor(cfg)
    target_action = Action(type=ActionType.TARGET_SWITCH, target_index=0, reason="test rate")

    assert executor.execute(target_action) is True
    assert executor.execute(target_action) is False
    assert executor.input_log[-1]["detail"] == "blocked:rate_limited"


def test_ogcd_weave_window_blocked_too_early() -> None:
    executor = InputExecutor(_base_config(enabled=False))
    gcd = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="gcd")
    ogcd = Action(type=ActionType.ABILITY, ability_name="ley_lines", reason="ogcd weave")

    assert executor.execute(gcd) is True
    assert executor.execute(ogcd) is False
    assert executor.input_log[-1]["detail"] == "blocked:ogcd_window"

    time.sleep(0.75)
    assert executor.execute(ogcd) is True
