"""Tests for action and game-state model validation and serialization."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.models.action import Action, ActionType
from src.models.game_state import (
    AbilityState,
    Buff,
    EntityState,
    GameState,
    GroundAoE,
    JobGauge,
    PartyMember,
    PlayerState,
)


def build_state() -> GameState:
    """Create a representative valid state for reuse across tests."""
    return GameState(
        timestamp=123.456,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.82,
            mp_pct=0.67,
            buffs=[Buff(name="enochian", remaining=22.0)],
            debuffs=[],
            abilities=[
                AbilityState(
                    name="fire_iv",
                    hotbar_slot=1,
                    ready=True,
                    cooldown_remaining=0.0,
                    is_proc=False,
                ),
                AbilityState(
                    name="xenoglossy",
                    hotbar_slot=2,
                    ready=False,
                    cooldown_remaining=12.5,
                    is_proc=True,
                ),
            ],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={"enochian": True, "polyglot": 0}),
        target=EntityState(
            name="boss",
            hp_pct=0.54,
            casting="raidwide",
            cast_progress=0.40,
            cast_remaining=2.1,
            distance="ranged",
            debuffs=[Buff(name="thunder", remaining=18.4, stacks=1)],
        ),
        focus_target=None,
        party=[PartyMember(role="tank", hp_pct=0.93, has_aggro=True)],
        ground_aoes=[GroundAoE(shape="circle", threatens_player=True, time_to_resolve=None)],
        fight_time_sec=97.0,
        phase=2,
    )


def test_game_state_creation_and_summary() -> None:
    state = build_state()

    text = state.summary()

    assert state.player.job == "black_mage"
    assert state.target is not None
    assert "job=black_mage" in text
    assert "tgt=boss" in text
    assert "aoe=1" in text


def test_compact_json_prunes_none_and_zero_values() -> None:
    state = build_state()

    encoded = state.to_compact_json()
    payload = json.loads(encoded)

    assert "ts" in payload
    assert "p" in payload
    assert "t" in payload
    assert "ftg" not in payload
    assert "ph" in payload
    assert "polyglot" not in encoded


def test_enemy_list_and_extended_party_member_fields_serialize() -> None:
    state = build_state()
    state.party[0].name = "Tank One"
    state.party[0].mp_pct = 0.55
    state.party[0].is_dead = False
    state.party[0].debuffs = [Buff(name="vuln", remaining=10.0, stacks=1)]
    state.enemy_list = [
        EntityState(
            name="Add A",
            hp_pct=0.42,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=False,
            target_marker=1,
            is_add=True,
        )
    ]

    payload = json.loads(state.to_compact_json())

    assert "el" in payload
    assert payload["el"][0]["n"] == "Add A"
    assert payload["pt"][0]["n"] == "Tank One"


def test_validators_reject_out_of_range_values() -> None:
    with pytest.raises(ValidationError):
        PlayerState(
            job="warrior",
            hp_pct=1.2,
            mp_pct=0.2,
            buffs=[],
            debuffs=[],
            abilities=[],
            gcd_ready=True,
            position_hint="north",
        )

    with pytest.raises(ValidationError):
        AbilityState(
            name="fell_cleave",
            hotbar_slot=13,
            ready=True,
            cooldown_remaining=0.0,
            is_proc=False,
        )

    with pytest.raises(ValidationError):
        EntityState(
            name="boss",
            hp_pct=1.0,
            casting=None,
            cast_progress=0.0,
            cast_remaining=1.0,
            distance="melee",
            debuffs=[],
        )


def test_action_validation_and_wait_constructor() -> None:
    action = Action.wait()
    assert action.type == ActionType.WAIT

    with pytest.raises(ValidationError):
        Action(type=ActionType.ABILITY, reason="missing target ability data")

    with pytest.raises(ValidationError):
        Action(type=ActionType.MOVE, reason="must specify direction")

    valid = Action(type=ActionType.DODGE, direction="out", reason="aoe under feet")
    assert valid.direction == "out"
