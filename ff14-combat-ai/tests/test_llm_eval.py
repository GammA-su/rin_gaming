"""Tests for LLM evaluation tooling."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.models.action import Action, ActionType
from src.models.game_state import (
    AbilityState,
    EntityState,
    GameState,
    JobGauge,
    PlayerState,
)
from tools.llm_eval import EvalActionSpec, EvalScenario, LLMEvaluator


def _state() -> GameState:
    return GameState(
        timestamp=1.0,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.9,
            mp_pct=0.6,
            buffs=[],
            debuffs=[],
            abilities=[
                AbilityState(name="fire_iv", hotbar_slot=1, ready=True, cooldown_remaining=0.0, is_proc=False),
                AbilityState(name="blizzard_iv", hotbar_slot=2, ready=True, cooldown_remaining=0.0, is_proc=False),
            ],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={"astral_fire": 3}),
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
        party=[],
        ground_aoes=[],
        fight_time_sec=30.0,
        phase=1,
    )


def test_scenario_loading_and_validation(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenarios.yaml"
    scenarios = [
        EvalScenario(
            name="valid scenario",
            state=_state(),
            acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="fire_iv")],
            priority_tags=["rotation"],
        ).model_dump(mode="json")
    ]
    scenario_path.write_text(yaml.safe_dump(scenarios, sort_keys=False), encoding="utf-8")

    evaluator = LLMEvaluator(str(scenario_path))
    assert len(evaluator.scenarios) == 1
    assert evaluator.scenarios[0].name == "valid scenario"


def test_evaluation_scoring_logic(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenarios.yaml"
    scenarios = [
        EvalScenario(
            name="scenario_a",
            state=_state(),
            acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="fire_iv")],
            unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
            priority_tags=["rotation"],
            trigger_reasons=["reason_a"],
        ),
        EvalScenario(
            name="scenario_b",
            state=_state(),
            acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="blizzard_iv")],
            unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
            priority_tags=["rotation"],
            trigger_reasons=["reason_b"],
        ),
    ]
    scenario_path.write_text(
        yaml.safe_dump([scenario.model_dump(mode="json") for scenario in scenarios], sort_keys=False),
        encoding="utf-8",
    )

    evaluator = LLMEvaluator(str(scenario_path))

    def _fake_query_action(*, user_prompt: str, **_kwargs):
        if "reason_a" in user_prompt:
            action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="ok")
        else:
            action = Action.wait("bad")
        return action, {"latency_ms": 10.0, "input_tokens": 20, "output_tokens": 8, "parse_ok": True}

    evaluator._query_action = _fake_query_action  # type: ignore[method-assign]
    summary = evaluator.evaluate(num_runs=1)

    assert abs(summary["overall_accuracy"] - 0.5) < 1e-6
    assert summary["accuracy_by_category"]["rotation"] == 0.5
    assert len(summary["critical_failures"]) == 1


def test_prompt_compression_produces_valid_prompts(tmp_path: Path) -> None:
    scenario = EvalScenario(
        name="compression",
        state=_state(),
        acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="fire_iv")],
        priority_tags=["rotation"],
        trigger_reasons=["target started casting X"],
        diff_hint="target started casting X",
    )
    scenario_path = tmp_path / "scenarios.yaml"
    scenario_path.write_text(yaml.safe_dump([scenario.model_dump(mode="json")], sort_keys=False), encoding="utf-8")

    evaluator = LLMEvaluator(str(scenario_path))
    full_prompt = evaluator.build_prompt_variant(scenario, "full_json")
    compact_prompt = evaluator.build_prompt_variant(scenario, "compact_json")
    natural_prompt = evaluator.build_prompt_variant(scenario, "natural_language")
    diff_prompt = evaluator.build_prompt_variant(scenario, "diff_only")

    assert "STATE:" in full_prompt
    assert "{" in full_prompt
    assert "STATE:" in compact_prompt
    assert "STATE:" in natural_prompt
    assert "target started casting X" in diff_prompt


def test_report_generation(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenarios.yaml"
    scenario_path.write_text("[]\n", encoding="utf-8")
    evaluator = LLMEvaluator(str(scenario_path))
    evaluator.reports_dir = tmp_path / "reports"
    evaluator.last_evaluation = {"overall_accuracy": 0.9}
    evaluator.last_optimization = {"recommended_model": "mistral-7b-instruct"}
    evaluator.last_model_comparison = {"mistral-7b-instruct": {"overall_accuracy": 0.9}}

    markdown = evaluator.generate_report()
    assert "LLM Evaluation Report" in markdown
    assert "Evaluation Summary" in markdown
    assert evaluator.last_report_path is not None
    assert evaluator.last_report_path.exists()
