"""Tests for decision parsing, validation, and action-history detection."""

from __future__ import annotations

from src.brain.decision import ActionHistory, DecisionParser
from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, EntityState, GameState, PlayerState


def _state_with_ability(ready: bool) -> GameState:
    ability = AbilityState(
        name="fire_iv",
        hotbar_slot=1,
        ready=ready,
        cooldown_remaining=0.0 if ready else 8.0,
        is_proc=False,
    )
    player = PlayerState(
        job="black_mage",
        hp_pct=0.8,
        mp_pct=0.6,
        buffs=[],
        debuffs=[],
        abilities=[ability],
        gcd_ready=ready,
        position_hint="center",
    )
    target = EntityState(
        name="target",
        hp_pct=0.9,
        casting=None,
        cast_progress=0.0,
        cast_remaining=0.0,
        distance="ranged",
        debuffs=[],
    )
    return GameState(
        timestamp=100.0,
        player=player,
        job_gauge=None,
        target=target,
        focus_target=None,
        party=[],
        ground_aoes=[],
        fight_time_sec=30.0,
        phase=1,
    )


def test_parse_valid_json_returns_action() -> None:
    parser = DecisionParser()
    action = parser.parse_llm_response(
        '{"action":"ability","ability_name":"fire_iv","direction":null,"target_index":null,"reason":"use gcd"}'
    )

    assert action.type == ActionType.ABILITY
    assert action.ability_name == "fire_iv"


def test_parse_markdown_fenced_json_still_works() -> None:
    parser = DecisionParser()
    raw = """Before text
```json
{
  action: "dodge",
  direction: "left",
  ability_name: null,
  target_index: null,
  reason: "aoe under player",
}
```
After text"""
    action = parser.parse_llm_response(raw)

    assert action.type == ActionType.DODGE
    assert action.direction == "left"


def test_parse_garbage_returns_wait() -> None:
    parser = DecisionParser()
    action = parser.parse_llm_response("this is not json")
    assert action.type == ActionType.WAIT
    assert action.reason.startswith("parse_error:")


def test_validate_ability_on_cooldown_returns_wait() -> None:
    parser = DecisionParser()
    state = _state_with_ability(ready=False)
    action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="cast fire")

    validated = parser.validate_action(action, state)

    assert validated.type == ActionType.WAIT
    assert "on_cooldown" in validated.reason


def test_detect_stuck_pattern_true_for_identical_waits() -> None:
    history = ActionHistory(max_size=20)
    for i in range(6):
        history.add(Action.wait("idle"), timestamp=float(i))

    assert history.detect_stuck() is True


def test_detect_loop_pattern_true_for_repeating_actions() -> None:
    history = ActionHistory(max_size=20)
    sequence = [
        Action(type=ActionType.ABILITY, ability_name="fire_iv", hotbar_slot=1, reason="loop"),
        Action(type=ActionType.DODGE, direction="left", reason="loop"),
        Action(type=ActionType.ABILITY, ability_name="fire_iv", hotbar_slot=1, reason="loop"),
        Action(type=ActionType.DODGE, direction="left", reason="loop"),
    ]
    for i, action in enumerate(sequence):
        history.add(action, timestamp=float(i))

    assert history.detect_loop() is True
