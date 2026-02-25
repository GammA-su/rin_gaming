"""Tests for state-change gating and LLM trigger reasons."""

from __future__ import annotations

from src.models.game_state import AbilityState, EntityState, GameState, PlayerState
from src.strategy.state_change import StateChangeDetector


def _make_state(
    timestamp: float,
    hp: float = 1.0,
    mp: float = 1.0,
    casting: str | None = None,
    ability_ready: bool = False,
    ability_proc: bool = False,
    phase: int | None = None,
) -> GameState:
    ability = AbilityState(
        name="fire_iv",
        hotbar_slot=1,
        ready=ability_ready,
        cooldown_remaining=0.0 if ability_ready else 8.0,
        is_proc=ability_proc,
    )
    player = PlayerState(
        job="black_mage",
        hp_pct=hp,
        mp_pct=mp,
        buffs=[],
        debuffs=[],
        abilities=[ability],
        gcd_ready=ability_ready,
        position_hint="center",
    )
    target = EntityState(
        name="target",
        hp_pct=0.9,
        casting=casting,
        cast_progress=0.2 if casting else 0.0,
        cast_remaining=2.5 if casting else 0.0,
        distance="ranged",
        debuffs=[],
    )
    return GameState(
        timestamp=timestamp,
        player=player,
        job_gauge=None,
        target=target,
        focus_target=None,
        party=[],
        ground_aoes=[],
        fight_time_sec=timestamp,
        phase=phase,
    )


def test_identical_states_do_not_trigger_llm() -> None:
    detector = StateChangeDetector(config={})
    prev_state = _make_state(timestamp=10.0, hp=0.9, mp=0.7)
    curr_state = _make_state(timestamp=10.1, hp=0.9, mp=0.7)

    should_call, reasons = detector.should_call_llm(prev_state, curr_state)

    assert should_call is False
    assert reasons == []


def test_hp_drop_triggers_llm_with_reason() -> None:
    detector = StateChangeDetector(config={})
    prev_state = _make_state(timestamp=20.0, hp=0.9)
    curr_state = _make_state(timestamp=20.8, hp=0.7)

    should_call, reasons = detector.should_call_llm(prev_state, curr_state)

    assert should_call is True
    assert any("player HP changed" in reason for reason in reasons)


def test_new_cast_triggers_llm() -> None:
    detector = StateChangeDetector(config={})
    prev_state = _make_state(timestamp=30.0, casting=None)
    curr_state = _make_state(timestamp=30.8, casting="Shadow Spread")

    should_call, reasons = detector.should_call_llm(prev_state, curr_state)

    assert should_call is True
    assert any("target started casting Shadow Spread" in reason for reason in reasons)


def test_changes_within_min_interval_are_suppressed() -> None:
    detector = StateChangeDetector(config={"min_interval_ms": 500, "max_interval_ms": 3000})
    detector.mark_llm_call(timestamp=100.0)
    prev_state = _make_state(timestamp=100.1, hp=0.9)
    curr_state = _make_state(timestamp=100.2, hp=0.7)

    should_call, reasons = detector.should_call_llm(prev_state, curr_state)

    assert should_call is False
    assert reasons == []


def test_max_interval_forces_llm_call() -> None:
    detector = StateChangeDetector(config={"min_interval_ms": 500, "max_interval_ms": 3000})
    detector.mark_llm_call(timestamp=100.0)
    prev_state = _make_state(timestamp=103.2, hp=0.9, mp=0.8)
    curr_state = _make_state(timestamp=103.6, hp=0.9, mp=0.8)

    should_call, reasons = detector.should_call_llm(prev_state, curr_state)

    assert should_call is True
    assert any("max interval reached (3.0s)" in reason for reason in reasons)
