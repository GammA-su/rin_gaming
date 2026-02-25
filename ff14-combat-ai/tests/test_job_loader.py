"""Validation tests for role job configs and JobLoader."""

from __future__ import annotations

import re

from src.strategy.job_loader import JobLoader, is_valid_condition_field, parse_condition_field


EXPECTED_JOBS = ["black_mage", "warrior", "white_mage", "samurai"]


def _extract_action_abilities(rules: list[dict]) -> list[str]:
    names: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        action = rule.get("action")
        if isinstance(action, str):
            if action in {"dodge", "move", "wait", "target"}:
                continue
            names.append(action)
            continue
        if isinstance(action, dict):
            if str(action.get("type", "ability")).lower() == "ability":
                ability_name = action.get("ability_name")
                if isinstance(ability_name, str):
                    names.append(ability_name)
    return names


def _extract_condition_fields(rules: list[dict]) -> list[str]:
    fields: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        condition = rule.get("condition")
        if isinstance(condition, dict):
            field = condition.get("field")
            if isinstance(field, str):
                fields.append(field)
        elif isinstance(condition, str):
            field = parse_condition_field(condition)
            if field:
                fields.append(field)
    return fields


def test_load_each_job_config_validates_without_error() -> None:
    loader = JobLoader()
    available = loader.list_jobs()
    for job in EXPECTED_JOBS:
        assert job in available
        config = loader.load(job)
        assert config.job_name
        assert config.abilities


def test_all_referenced_abilities_exist_in_ability_dict() -> None:
    loader = JobLoader()
    for job in EXPECTED_JOBS:
        config = loader.load(job)
        ability_names = set(config.abilities.keys())

        rotation_refs = set(re.findall(r"`([a-z0-9_]+)`", config.rotation_text))
        assert rotation_refs <= ability_names

        rule_refs = _extract_action_abilities(config.rules) + _extract_action_abilities(config.priority_rules)
        assert set(rule_refs) <= ability_names


def test_opener_contains_only_valid_ability_names() -> None:
    loader = JobLoader()
    for job in EXPECTED_JOBS:
        config = loader.load(job)
        ability_names = set(config.abilities.keys())
        assert set(config.opener) <= ability_names


def test_rule_conditions_reference_valid_game_state_fields() -> None:
    loader = JobLoader()
    for job in EXPECTED_JOBS:
        config = loader.load(job)
        fields = _extract_condition_fields(config.rules) + _extract_condition_fields(config.priority_rules)
        for field in fields:
            assert is_valid_condition_field(field, config.gauge_fields), f"{job}: invalid rule field {field}"
