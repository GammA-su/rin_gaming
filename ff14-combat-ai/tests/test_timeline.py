"""Tests for fight timeline loading/query behavior."""

from __future__ import annotations

from pathlib import Path

import yaml

from src.strategy.timeline import FightTimeline


def _write_yaml(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=False)


def _sample_timeline_payload() -> dict:
    return {
        "fight_name": "Timeline Test",
        "abbreviation": "TST",
        "boss_name": "Dummy",
        "total_duration_approx": 400,
        "enrage_time": 420,
        "phases": [
            {
                "phase": 2,
                "start_time": 180,
                "end_time": 360,
                "mechanics": [
                    {
                        "time": 195,
                        "name": "Second Phase Raidwide",
                        "type": "raidwide",
                        "description": "mitigate",
                    },
                    {
                        "time": 188,
                        "name": "Second Phase Buster",
                        "type": "tankbuster",
                        "description": "mitigate tank",
                    },
                ],
            },
            {
                "phase": 1,
                "start_time": 0,
                "end_time": 180,
                "mechanics": [
                    {
                        "time": 15,
                        "name": "Opening Buster",
                        "type": "tankbuster",
                        "description": "mitigate tank",
                    },
                    {
                        "time": 8,
                        "name": "Opening Positional",
                        "type": "positional",
                        "description": "move to safe spot",
                    },
                ],
            },
            {
                "phase": 3,
                "start_time": 360,
                "end_time": 420,
                "mechanics": [
                    {
                        "time": 400,
                        "name": "Hard Enrage",
                        "type": "enrage",
                        "description": "wipe",
                    }
                ],
            },
        ],
    }


def test_get_upcoming_returns_expected_mechanics(tmp_path: Path) -> None:
    timeline_path = tmp_path / "fight.yaml"
    _write_yaml(timeline_path, _sample_timeline_payload())
    timeline = FightTimeline(timeline_path)

    upcoming = timeline.get_upcoming(5, lookahead_sec=15)
    names = [mechanic.name for mechanic in upcoming]

    assert names == ["Opening Positional", "Opening Buster"]


def test_phase_detection_works_on_boundaries(tmp_path: Path) -> None:
    timeline_path = tmp_path / "fight.yaml"
    _write_yaml(timeline_path, _sample_timeline_payload())
    timeline = FightTimeline(timeline_path)

    assert timeline.get_current_phase(0) == 1
    assert timeline.get_current_phase(179.99) == 1
    assert timeline.get_current_phase(180.0) == 2
    assert timeline.get_current_phase(359.99) == 2
    assert timeline.get_current_phase(360.0) == 3
    assert timeline.get_current_phase(999.0) == 3


def test_empty_timeline_does_not_crash(tmp_path: Path) -> None:
    timeline_path = tmp_path / "empty.yaml"
    _write_yaml(timeline_path, {})
    timeline = FightTimeline(timeline_path)

    assert timeline.get_current_phase(15) == 1
    assert timeline.get_upcoming(0, lookahead_sec=30) == []
    assert timeline.get_phase_mechanics(1) == []


def test_mechanics_sorted_by_time(tmp_path: Path) -> None:
    timeline_path = tmp_path / "fight.yaml"
    _write_yaml(timeline_path, _sample_timeline_payload())
    timeline = FightTimeline(timeline_path)

    times_all = [mechanic.time for mechanic in timeline.mechanics]
    assert times_all == sorted(times_all)

    phase1_times = [mechanic.time for mechanic in timeline.get_phase_mechanics(1)]
    assert phase1_times == sorted(phase1_times)
