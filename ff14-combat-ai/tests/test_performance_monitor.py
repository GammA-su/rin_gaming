"""Tests for performance monitoring and adaptive tuning."""

from __future__ import annotations

from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, Buff, EntityState, GameState, JobGauge, PlayerState
from src.strategy.job_loader import JobConfig
from src.strategy.performance_monitor import AdaptiveSystem, PerformanceMonitor


def _job_config(role: str = "caster_dps") -> JobConfig:
    return JobConfig.model_validate(
        {
            "job_name": "Black Mage",
            "abbreviation": "BLM",
            "role": role,
            "gcd_base": 2.5,
            "rotation_text": "Use `fire_iv` and maintain `thunder_iii`.",
            "abilities": {
                "fire_iv": {"type": "gcd", "recast": 2.5},
                "thunder_iii": {"type": "gcd", "recast": 2.5},
                "ley_lines": {"type": "ogcd", "recast": 120.0},
            },
            "gcd_abilities": ["fire_iv", "thunder_iii"],
            "ogcd_abilities": ["ley_lines"],
            "opener": ["fire_iv", "fire_iv", "thunder_iii"],
            "important_debuffs": ["thunder_iii_dot"],
            "dot_ability": "thunder_iii",
        }
    )


def _state(
    timestamp: float,
    *,
    hp: float = 0.9,
    mp: float = 0.7,
    dot_active: bool = True,
    aoe_threat: bool = False,
    latency_ms: float | None = 120.0,
) -> GameState:
    debuffs = [Buff(name="thunder_iii_dot", remaining=9.0)] if dot_active else []
    target = EntityState(
        name="boss",
        hp_pct=0.8,
        casting=None,
        cast_progress=0.0,
        cast_remaining=0.0,
        distance="ranged",
        debuffs=debuffs,
    )
    player = PlayerState(
        job="black_mage",
        hp_pct=hp,
        mp_pct=mp,
        buffs=[],
        debuffs=[],
        abilities=[
            AbilityState(name="fire_iv", hotbar_slot=1, ready=True, cooldown_remaining=0.0, is_proc=False),
            AbilityState(name="thunder_iii", hotbar_slot=2, ready=True, cooldown_remaining=0.0, is_proc=False),
            AbilityState(name="ley_lines", hotbar_slot=3, ready=True, cooldown_remaining=0.0, is_proc=False),
        ],
        gcd_ready=True,
        position_hint="center",
    )
    raw_values = {}
    if latency_ms is not None:
        raw_values["decision_latency_ms"] = latency_ms

    return GameState(
        timestamp=timestamp,
        player=player,
        job_gauge=JobGauge(raw_values=raw_values),
        target=target,
        focus_target=None,
        party=[],
        ground_aoes=[
            {
                "shape": "circle",
                "threatens_player": aoe_threat,
                "time_to_resolve": 1.0 if aoe_threat else None,
            }
        ]
        if aoe_threat
        else [],
        fight_time_sec=timestamp,
        phase=1,
    )


def test_track_100_simulated_actions_report_is_accurate() -> None:
    monitor = PerformanceMonitor(_job_config())
    prev = _state(0.0)

    for index in range(1, 101):
        ts = index * 2.5
        curr = _state(ts, dot_active=True)
        action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="llm_decision")
        monitor.update(curr, action, prev)
        prev = curr

    report = monitor.get_report()
    assert report.dps.gcd_uptime >= 0.95
    assert report.dps.dot_uptime >= 0.95
    assert report.survival.deaths == 0
    assert report.execution.llm_response_rate >= 0.95
    assert report.dps.ability_usage["fire_iv"] == 100
    assert report.gcd.gaps == 0


def test_gcd_gap_detection_with_known_timing_data() -> None:
    monitor = PerformanceMonitor(_job_config())
    prev = _state(0.0)
    for ts in (2.5, 5.0, 8.5, 11.0):
        curr = _state(ts)
        action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="llm_decision")
        monitor.update(curr, action, prev)
        prev = curr

    report = monitor.get_report()
    assert report.gcd.gaps == 1
    assert report.gcd.clips == 0
    assert report.gcd.intervals_tracked == 3


def test_suggestions_generate_for_bad_patterns() -> None:
    monitor = PerformanceMonitor(_job_config())
    prev = _state(0.0)

    # Parse error and timeout handling.
    curr = _state(1.0, dot_active=False)
    monitor.update(curr, Action.wait("parse_error: malformed_json"), prev)
    prev = curr
    curr = _state(2.0, dot_active=False)
    monitor.update(curr, Action.wait("llm_timeout"), prev)
    prev = curr

    # Force avoidable AoE damage event.
    threatening = _state(4.0, hp=0.9, aoe_threat=True)
    non_dodge = _state(5.0, hp=0.7, aoe_threat=True)
    monitor.update(non_dodge, Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="llm_decision"), threatening)
    prev = non_dodge

    # oGCD drift (120s recast, reused 12s late).
    curr = _state(10.0)
    monitor.update(curr, Action(type=ActionType.ABILITY, ability_name="ley_lines", reason="llm_decision"), prev)
    prev = curr
    curr = _state(142.0)
    monitor.update(curr, Action(type=ActionType.ABILITY, ability_name="ley_lines", reason="llm_decision"), prev)

    suggestions = monitor.get_suggestions()
    joined = " | ".join(suggestions)
    assert "GCD uptime" in joined
    assert "avoidable damage" in joined
    assert "Parse error rate" in joined
    assert "oGCD drift" in joined


def test_adaptive_system_triggers_on_threshold_violations() -> None:
    monitor = PerformanceMonitor(_job_config())
    prev = _state(0.0)

    # Create clipped GCD pattern.
    for ts in (2.0, 3.8, 5.6, 7.4, 9.2):
        curr = _state(ts)
        monitor.update(curr, Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="llm_decision"), prev)
        prev = curr

    # Add parse errors/timeouts.
    for ts in (12.0, 14.0, 16.0):
        curr = _state(ts)
        monitor.update(curr, Action.wait("parse_error: bad_json"), prev)
        prev = curr
    for ts in (18.0, 20.0, 22.0):
        curr = _state(ts)
        monitor.update(curr, Action.wait("llm_timeout"), prev)
        prev = curr

    # Drive high rule override rate.
    for ts in (
        24.0,
        26.0,
        28.0,
        30.0,
        32.0,
        34.0,
        36.0,
        38.0,
        40.0,
        42.0,
        44.0,
        46.0,
        48.0,
        50.0,
        52.0,
        54.0,
        56.0,
        58.0,
        60.0,
        62.0,
    ):
        curr = _state(ts)
        monitor.update(
            curr,
            Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="job_rule:emergency"),
            prev,
        )
        prev = curr

    config = {
        "llm": {"max_tokens": 150},
        "strategy": {
            "aoe_dodge_threshold_sec": 1.5,
            "state_change_thresholds": {"hp_delta": 0.05, "mp_delta": 0.10},
            "llm_call_interval_ms": 500,
        },
        "executor": {"gcd_delay_ms": 0},
    }
    adaptive = AdaptiveSystem(monitor, config)
    changes = adaptive.adapt()

    assert changes
    assert config["llm"]["use_grammar"] is True
    assert config["executor"]["gcd_delay_ms"] >= 50
    assert config["strategy"]["llm_call_interval_ms"] < 500
    assert adaptive.should_adjust_difficulty() == "simplify"
