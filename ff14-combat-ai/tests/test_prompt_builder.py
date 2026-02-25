"""Tests for prompt assembly from job/fight configs and live state."""

from __future__ import annotations

import json
from pathlib import Path

from src.brain.prompt_builder import PromptBuilder
from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, EntityState, GameState, GroundAoE, JobGauge, PartyMember, PlayerState


def _sample_state() -> GameState:
    return GameState(
        timestamp=42.0,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.82,
            mp_pct=0.61,
            buffs=[],
            debuffs=[],
            abilities=[
                AbilityState(name="fire_iv", hotbar_slot=1, ready=True, cooldown_remaining=0.0, is_proc=False),
                AbilityState(name="xenoglossy", hotbar_slot=2, ready=True, cooldown_remaining=0.0, is_proc=True),
            ],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={"party_emergency": "party_low_hp"}),
        target=EntityState(
            name="Athena",
            hp_pct=0.65,
            casting="Ultima",
            cast_progress=0.40,
            cast_remaining=2.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=[
            PartyMember(role="tank", hp_pct=0.95, has_aggro=True),
            PartyMember(role="healer", hp_pct=0.88, has_aggro=False),
            PartyMember(role="dps", hp_pct=0.75, has_aggro=False),
        ],
        ground_aoes=[GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.2)],
        fight_time_sec=42.0,
        phase=1,
    )


def test_system_prompt_contains_blm_rotation_rules() -> None:
    root = Path(__file__).resolve().parents[1]
    builder = PromptBuilder(
        job_config_path=root / "config" / "jobs" / "black_mage.yaml",
        fight_config_path=root / "config" / "fights" / "p12s_p1.yaml",
    )
    system_prompt = builder.build_system_prompt()

    assert "You are an FF14 combat advisor for Black Mage." in system_prompt
    assert "NEVER drop Enochian" in system_prompt
    assert "Fight timeline:" in system_prompt
    assert "Trinity of Souls" in system_prompt


def test_user_prompt_contains_parseable_state_json() -> None:
    root = Path(__file__).resolve().parents[1]
    builder = PromptBuilder(job_config_path=root / "config" / "jobs" / "black_mage.yaml")
    state = _sample_state()
    recent = [Action(type=ActionType.ABILITY, ability_name="fire_iv", hotbar_slot=1, reason="rotation")]

    prompt = builder.build_user_prompt(
        state=state,
        trigger_reasons=["ground AoE appeared near player"],
        priority="critical",
        recent_actions=recent,
    )

    assert "TRIGGER:" in prompt
    assert "PRIORITY: critical" in prompt
    assert "PARTY:" in prompt
    assert "T1 95%" in prompt
    assert "H1 88%" in prompt
    assert "D1 75%" in prompt
    assert "PARTY_EMERGENCY: party_low_hp" in prompt
    assert "STATE_JSON:" in prompt

    state_json = prompt.split("STATE_JSON:", 1)[1].split("\n", 1)[0].strip()
    parsed = json.loads(state_json)
    assert isinstance(parsed, dict)
    assert "p" in parsed


def test_minimal_prompt_is_under_200_tokens() -> None:
    root = Path(__file__).resolve().parents[1]
    builder = PromptBuilder(job_config_path=root / "config" / "jobs" / "black_mage.yaml")
    state = _sample_state()

    prompt = builder.build_prompt_minimal(
        state=state,
        trigger_reasons=["AoE under you", "target started casting Ultima"],
    )
    token_estimate = len(prompt.split())
    assert token_estimate < 200
