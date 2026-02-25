"""Tests for rule-based fallback combat decisions."""

from __future__ import annotations

from src.models.action import ActionType
from src.models.game_state import (
    AbilityState,
    EntityState,
    GameState,
    GroundAoE,
    JobGauge,
    PartyMember,
    PlayerState,
)
from src.strategy.rules import RuleEngine


def _make_state(
    *,
    hp: float = 0.8,
    abilities: list[AbilityState] | None = None,
    target_casting: str | None = None,
    ground_aoes: list[GroundAoE] | None = None,
    gauge_values: dict | None = None,
    party: list[PartyMember] | None = None,
    enemy_list: list[EntityState] | None = None,
) -> GameState:
    return GameState(
        timestamp=100.0,
        player=PlayerState(
            job="black_mage",
            hp_pct=hp,
            mp_pct=0.7,
            buffs=[],
            debuffs=[],
            abilities=abilities or [],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values=gauge_values or {}),
        target=EntityState(
            name="boss",
            hp_pct=0.9,
            casting=target_casting,
            cast_progress=0.3 if target_casting else 0.0,
            cast_remaining=2.0 if target_casting else 0.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=party or [],
        enemy_list=enemy_list or [],
        ground_aoes=ground_aoes or [],
        fight_time_sec=40.0,
        phase=1,
    )


def _ability(name: str, ready: bool) -> AbilityState:
    return AbilityState(
        name=name,
        hotbar_slot=1,
        ready=ready,
        cooldown_remaining=0.0 if ready else 20.0,
        is_proc=False,
    )


def test_low_hp_with_ready_defensive_returns_heal_or_shield_action() -> None:
    engine = RuleEngine(job_config={"defensive_abilities": ["manaward"]})
    state = _make_state(hp=0.10, abilities=[_ability("manaward", ready=True)])

    action = engine.evaluate(state)

    assert action is not None
    assert action.type.value == "ability"
    assert action.ability_name == "manaward"


def test_threatening_aoe_returns_dodge() -> None:
    engine = RuleEngine(job_config={})
    state = _make_state(
        abilities=[_ability("sprint", ready=True)],
        ground_aoes=[GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.0)],
    )

    action = engine.evaluate(state)

    assert action is not None
    assert action.type.value == "dodge"


def test_blm_enochian_low_returns_transpose() -> None:
    engine = RuleEngine(
        job_config={
            "rules": [
                {
                    "name": "prevent_enochian_drop",
                    "condition": {
                        "field": "job_gauge.raw_values.enochian_timer",
                        "operator": "<",
                        "value": 3,
                    },
                    "action": {"type": "ability", "ability_name": "transpose"},
                    "priority": 100,
                }
            ]
        }
    )
    state = _make_state(
        abilities=[_ability("transpose", ready=True)],
        gauge_values={"enochian_timer": 2.5},
    )

    action = engine.evaluate(state)

    assert action is not None
    assert action.type.value == "ability"
    assert action.ability_name == "transpose"


def test_no_rules_match_returns_none() -> None:
    engine = RuleEngine(job_config={})
    state = _make_state(abilities=[_ability("fire_iv", ready=False)])

    action = engine.evaluate(state)

    assert action is None


def test_dodge_direction_logic_with_synthetic_positions() -> None:
    engine = RuleEngine(job_config={})
    state = _make_state(
        ground_aoes=[GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.0)],
        gauge_values={"aoe_relative_positions": ["left", "left"]},
    )

    direction = engine.evaluate_dodge_direction(state)

    assert direction == "right"


def test_healer_rule_party_member_low_hp_returns_heal() -> None:
    engine = RuleEngine(
        job_config={
            "role": "healer",
            "party_heal_abilities": ["tetragrammaton"],
        }
    )
    state = _make_state(
        abilities=[_ability("tetragrammaton", ready=True)],
        party=[
            PartyMember(role="tank", hp_pct=0.40, has_aggro=True),
            PartyMember(role="healer", hp_pct=0.92, has_aggro=False),
        ],
    )

    action = engine.evaluate(state)

    assert action is not None
    assert action.type == ActionType.ABILITY
    assert action.ability_name == "tetragrammaton"


def test_tank_rule_co_tank_dead_returns_provoke() -> None:
    engine = RuleEngine(
        job_config={
            "role": "tank",
            "provoke_ability": "provoke",
        }
    )
    state = _make_state(
        abilities=[_ability("provoke", ready=True)],
        party=[
            PartyMember(role="tank", hp_pct=0.0, has_aggro=False, is_dead=True),
            PartyMember(role="tank", hp_pct=0.78, has_aggro=True, is_dead=False),
        ],
    )

    action = engine.evaluate(state)

    assert action is not None
    assert action.type == ActionType.ABILITY
    assert action.ability_name == "provoke"


def test_dps_rule_adds_marked_returns_target_switch() -> None:
    engine = RuleEngine(
        job_config={
            "role": "dps",
            "add_target_policy": "marked_then_lowest",
        }
    )
    state = _make_state(
        abilities=[_ability("fire_iv", ready=True)],
        enemy_list=[
            EntityState(
                name="Add A",
                hp_pct=0.70,
                casting=None,
                cast_progress=0.0,
                cast_remaining=0.0,
                distance="ranged",
                debuffs=[],
                has_aggro=False,
                target_marker=2,
                is_add=True,
            ),
            EntityState(
                name="Add B",
                hp_pct=0.55,
                casting=None,
                cast_progress=0.0,
                cast_remaining=0.0,
                distance="ranged",
                debuffs=[],
                has_aggro=True,
                target_marker=1,
                is_add=True,
            ),
        ],
    )

    action = engine.evaluate(state)

    assert action is not None
    assert action.type == ActionType.TARGET_SWITCH
    assert action.target_index == 1
