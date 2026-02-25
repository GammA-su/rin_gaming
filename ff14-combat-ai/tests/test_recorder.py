"""Tests for recording, replay, analysis, and training mode behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, EntityState, GameState, JobGauge, PlayerState
from src.recorder import CombatRecorder, CombatReplayer, TrainingMode


def _state(ts: float, hp: float = 0.9, aoe: bool = False) -> GameState:
    return GameState(
        timestamp=ts,
        player=PlayerState(
            job="black_mage",
            hp_pct=hp,
            mp_pct=0.6,
            buffs=[],
            debuffs=[],
            abilities=[
                AbilityState(
                    name="fire_iv",
                    hotbar_slot=1,
                    ready=True,
                    cooldown_remaining=0.0,
                    is_proc=False,
                )
            ],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={}),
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
        enemy_list=[],
        ground_aoes=(
            [{"shape": "circle", "threatens_player": True, "time_to_resolve": 1.0}] if aoe else []
        ),
        fight_time_sec=max(ts, 0.0),
        phase=1,
    )


def _create_recording(root: Path, count: int = 3) -> Path:
    recorder = CombatRecorder(str(root))
    recorder.start_recording({"job": "black_mage", "fight": "dummy"})
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    for idx in range(1, count + 1):
        ts = float(idx)
        state = _state(ts, hp=0.9 - (0.1 * (idx - 1)))
        frame_index = recorder.record_frame_state(frame, state, timestamp=ts, jpeg_quality=60)
        action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="rotation")
        recorder.log_llm_event(
            time_sec=ts,
            prompt="prompt",
            response='{"type":"ability","ability_name":"fire_iv","reason":"rotation"}',
            latency_ms=35.0,
            action=action,
            frame_index=frame_index,
        )
        recorder.log_action_event(
            time_sec=ts,
            action=action,
            source="llm:high",
            executed=True,
            frame_index=frame_index,
            executed_keybind={"detail": "pressed:1"},
        )
        recorder.log_rule_evaluation(
            time_sec=ts,
            state_summary=state.summary(),
            rule_action=None,
            frame_index=frame_index,
        )
        recorder.log_metrics(
            time_sec=ts,
            fps=15.0,
            latency_breakdown={"state_builder_ms": 45.0},
            frame_index=frame_index,
        )
    path = Path(recorder.stop_recording())
    return path


def test_recording_creates_all_expected_files(tmp_path: Path) -> None:
    path = _create_recording(tmp_path, count=1)

    assert (path / "frames" / "000001.jpg").exists()
    assert (path / "states" / "000001.json").exists()
    assert (path / "llm_log.jsonl").exists()
    assert (path / "actions.jsonl").exists()
    assert (path / "metrics.jsonl").exists()
    assert (path / "metadata.json").exists()


def test_replay_loads_and_iterates_frames_correctly(tmp_path: Path, monkeypatch) -> None:
    recording_path = _create_recording(tmp_path, count=3)
    replayer = CombatReplayer(str(recording_path))
    records = replayer.iter_records()

    assert len(records) == 3
    assert records[0].frame_index == 1
    assert records[-1].frame_index == 3
    assert records[1].frame is not None
    assert records[1].state is not None

    monkeypatch.setenv("FF14_REPLAY_HEADLESS", "1")
    replayer.replay(speed=2.0)


def test_analysis_detects_known_gcd_gaps(tmp_path: Path) -> None:
    recorder = CombatRecorder(str(tmp_path))
    recorder.start_recording({"job": "black_mage", "opener": ["fire_iv", "fire_iv", "fire_iv"]})
    frame = np.zeros((64, 96, 3), dtype=np.uint8)

    timeline = [1.0, 4.2, 6.5]
    for idx, ts in enumerate(timeline, start=1):
        state = _state(ts, hp=0.9 if idx < 2 else 0.8, aoe=(idx == 2))
        frame_index = recorder.record_frame_state(frame, state, timestamp=ts)
        action = Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="test")
        recorder.log_action_event(
            time_sec=ts,
            action=action,
            source="rule",
            executed=True,
            frame_index=frame_index,
        )
    recording_path = Path(recorder.stop_recording())

    analysis = CombatReplayer(str(recording_path)).analyze()
    assert analysis.gcd_gap_count >= 1
    assert any(event["gap_sec"] > 2.8 for event in analysis.gcd_gap_events)


def test_training_mode_detects_human_keypresses() -> None:
    clock = {"t": 100.0}

    def _time() -> float:
        return clock["t"]

    def _state_provider(now: float) -> GameState:
        return _state(now)

    def _ai_provider(_state_obj: GameState) -> Action:
        return Action(type=ActionType.ABILITY, ability_name="fire_iv", reason="test")

    mode = TrainingMode(
        {
            "state_provider": _state_provider,
            "ai_action_provider": _ai_provider,
            "time_provider": _time,
            "poll_interval_sec": 0.0,
            "max_iterations": 1,
            "enable_keyboard_monitor": False,
            "keybind_map": {"fire_iv": {"key": "1"}},
        }
    )
    mode.inject_human_keypress("1", timestamp=100.0)
    report = mode.run()

    assert report["compared"] == 1
    assert report["agreements"] == 1
    assert report["agreement_rate"] == 1.0
