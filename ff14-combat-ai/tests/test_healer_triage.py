"""Tests for healer triage decision support."""

from __future__ import annotations

from src.models.game_state import AbilityState, EntityState, GameState, JobGauge, PartyMember, PlayerState
from src.strategy.healer_triage import HealerTriage
from src.strategy.job_loader import JobLoader


def _ability(name: str, ready: bool) -> AbilityState:
    return AbilityState(
        name=name,
        hotbar_slot=1,
        ready=ready,
        cooldown_remaining=0.0 if ready else 30.0,
        is_proc=False,
    )


def _state(
    *,
    party: list[PartyMember],
    abilities: list[AbilityState],
    timeline_upcoming: list[dict] | None = None,
) -> GameState:
    return GameState(
        timestamp=120.0,
        player=PlayerState(
            job="white_mage",
            hp_pct=0.88,
            mp_pct=0.72,
            buffs=[],
            debuffs=[],
            abilities=abilities,
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={"timeline_upcoming": timeline_upcoming or []}),
        target=EntityState(
            name="boss",
            hp_pct=0.8,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=party,
        enemy_list=[],
        ground_aoes=[],
        fight_time_sec=120.0,
        phase=1,
    )


def test_healer_triage_critical_low_hp_selects_heal() -> None:
    job = JobLoader().load("white_mage")
    triage = HealerTriage(job)
    state = _state(
        party=[
            PartyMember(role="tank", hp_pct=0.19, has_aggro=True),
            PartyMember(role="healer", hp_pct=0.90, has_aggro=False),
        ],
        abilities=[_ability("tetragrammaton", True), _ability("glare_iii", True)],
    )

    plan = triage.assess(state)

    assert plan.urgency == "critical"
    assert plan.recommended_ability == "tetragrammaton"
    assert plan.can_dps is False
    assert plan.priority_targets[0] == 0


def test_healer_triage_stable_party_returns_dps() -> None:
    job = JobLoader().load("white_mage")
    triage = HealerTriage(job)
    state = _state(
        party=[
            PartyMember(role="tank", hp_pct=0.92, has_aggro=True),
            PartyMember(role="healer", hp_pct=0.95, has_aggro=False),
            PartyMember(role="dps", hp_pct=0.89, has_aggro=False),
        ],
        abilities=[_ability("glare_iii", True), _ability("tetragrammaton", False)],
    )

    plan = triage.assess(state)

    assert plan.urgency == "normal"
    assert plan.can_dps is True
    assert plan.recommended_ability == "glare_iii"


def test_healer_triage_raidwide_incoming_prefers_pre_shield() -> None:
    job = JobLoader().load("white_mage")
    triage = HealerTriage(job)
    state = _state(
        party=[
            PartyMember(role="tank", hp_pct=0.82, has_aggro=True),
            PartyMember(role="healer", hp_pct=0.85, has_aggro=False),
            PartyMember(role="dps", hp_pct=0.80, has_aggro=False),
        ],
        abilities=[_ability("temperance", True), _ability("glare_iii", True)],
        timeline_upcoming=[{"type": "raidwide", "in_sec": 4.0, "name": "Big Hit"}],
    )

    plan = triage.assess(state)

    assert plan.urgency in {"high", "critical"}
    assert plan.recommended_ability == "temperance"
    assert plan.can_dps is False
