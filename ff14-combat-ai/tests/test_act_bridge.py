"""Tests for ACT/Dalamud bridge integration and external-state merge flow."""

from __future__ import annotations

import json

import numpy as np

from src.models.action import Action, ActionType
from src.models.game_state import AbilityState, EntityState, GameState, GroundAoE, JobGauge, PlayerState
from src.perception.act_bridge import ACTBridge
from src.perception.state_builder import StateBuilder


class _FakeWS:
    def __init__(self, messages: list[str], fail_after: bool = False):
        self._messages = list(messages)
        self._fail_after = fail_after
        self.closed = False

    def recv(self):
        if self._messages:
            return self._messages.pop(0)
        if self._fail_after:
            raise RuntimeError("socket closed")
        return ""

    def close(self) -> None:
        self.closed = True


class _DummyROIManager:
    def get_all_rois(self, _frame: np.ndarray):
        return {}

    def get_hotbar_slots(self, _frame: np.ndarray, hotbar: int = 1):
        return []


class _DummyBarReader:
    last_confidence_by_bar: dict[str, float] = {}

    def read_bar(self, _roi: np.ndarray, _bar_type: str) -> float:
        return 0.5

    def read_bar_segmented(self, _roi: np.ndarray, _segments: int):
        return []

    def detect_bar_color_phase(self, _roi: np.ndarray) -> str:
        return "unknown"


class _DummyIconDetector:
    def detect_slot_state(self, _slot: np.ndarray):
        return {
            "ready": True,
            "on_cooldown": False,
            "cooldown_pct": 1.0,
            "is_proc": False,
            "matched_ability": "unknown",
            "match_confidence": 0.0,
        }


class _DummyOCRReader:
    def read_cast_bar(self, _roi: np.ndarray):
        return "", 0.0

    def read_text(self, _roi: np.ndarray, preprocess: str = "default"):
        return ""

    def read_buff_bar(self, _roi: np.ndarray, max_buffs: int = 30):
        return []

    def read_number(self, _roi: np.ndarray):
        return None


class _DummyAOEDetector:
    def detect(self, _frame: np.ndarray):
        return [GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.2)]


def _sample_cv_state() -> GameState:
    return GameState(
        timestamp=10.0,
        player=PlayerState(
            job="black_mage",
            hp_pct=0.50,
            mp_pct=0.40,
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
        job_gauge=JobGauge(raw_values={"cv_source": True}),
        target=EntityState(
            name="boss",
            hp_pct=0.30,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=[],
        ground_aoes=[GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.0)],
        fight_time_sec=10.0,
        phase=1,
    )


def test_act_bridge_websocket_connection_with_mock_server() -> None:
    payload = {
        "player_hp": 9000,
        "player_hp_max": 10000,
        "player_mp": 7000,
        "player_mp_max": 10000,
        "target_hp": 45000,
        "target_hp_max": 90000,
        "dps": 12345.6,
        "cast_name": "Shadow Spread",
        "cast_remaining": 2.1,
        "cast_progress": 0.3,
        "buffs": [{"name": "Ley Lines", "remaining": 12.0}],
    }
    ws = _FakeWS(messages=[json.dumps(payload)])
    bridge = ACTBridge(
        {
            "enabled": True,
            "websocket_url": "ws://localhost:10501/MiniParse",
            "_ws_client_factory": lambda _url, _timeout: ws,
        }
    )

    assert bridge.connect() is True
    state = bridge.get_state()
    assert state is not None
    assert state["player_hp"] == 9000
    assert state["cast_name"] == "Shadow Spread"


def test_state_merging_act_overrides_cv_for_hp() -> None:
    cv_state = _sample_cv_state()
    bridge = ACTBridge({"enabled": True})
    act_data = {
        "player_hp": 9000,
        "player_hp_max": 10000,
        "player_mp": 8000,
        "player_mp_max": 10000,
        "target_hp": 50000,
        "target_hp_max": 100000,
        "cast_name": "Shadow Spread",
        "cast_remaining": 2.5,
        "cast_progress": 0.45,
        "buffs": [{"name": "Ley Lines", "remaining": 15.0}],
    }

    merged = bridge.to_game_state(act_data, cv_state)

    assert abs(merged.player.hp_pct - 0.9) < 1e-6
    assert abs(merged.player.mp_pct - 0.8) < 1e-6
    assert merged.target is not None
    assert abs(merged.target.hp_pct - 0.5) < 1e-6
    assert merged.target.casting == "Shadow Spread"
    assert len(merged.ground_aoes) == len(cv_state.ground_aoes)
    assert len(merged.player.abilities) == len(cv_state.player.abilities)


def test_fallback_when_act_disconnects() -> None:
    ws = _FakeWS(messages=[], fail_after=True)
    bridge = ACTBridge(
        {
            "enabled": True,
            "fallback_to_cv": True,
            "_ws_client_factory": lambda _url, _timeout: ws,
        }
    )

    assert bridge.connect() is True
    state = bridge.get_state()
    assert state is None
    assert bridge.connected is False


def test_confidence_merger_flags_disagreements() -> None:
    cv_state = _sample_cv_state()
    bridge = ACTBridge({"enabled": True})
    act_data = {
        "player_hp": 9500,
        "player_hp_max": 10000,
        "player_mp": 1000,
        "player_mp_max": 10000,
        "target_hp": 80000,
        "target_hp_max": 100000,
    }

    _ = bridge.to_game_state(act_data, cv_state)
    disagreements = bridge.get_disagreements()

    assert any("player.hp_pct" in item for item in disagreements)
    assert any("player.mp_pct" in item for item in disagreements)
    assert any("target.hp_pct" in item for item in disagreements)


def test_state_builder_accepts_external_state_override() -> None:
    state_builder = StateBuilder(
        config={"job": "black_mage"},
        roi_manager=_DummyROIManager(),
        bar_reader=_DummyBarReader(),
        icon_detector=_DummyIconDetector(),
        ocr_reader=_DummyOCRReader(),
        aoe_detector=_DummyAOEDetector(),
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    external = {
        "player": {"hp_pct": 0.77, "mp_pct": 0.55},
        "job_gauge": {"raw_values": {"act_dps": 12345.0}},
    }
    state = state_builder.build_state(frame, timestamp=50.0, external_state=external)

    assert abs(state.player.hp_pct - 0.77) < 1e-6
    assert abs(state.player.mp_pct - 0.55) < 1e-6
    assert state.job_gauge is not None
    assert state.job_gauge.raw_values.get("act_dps") == 12345.0
    disagreements = state_builder.get_merge_disagreements()
    assert any("player.hp_pct" in item for item in disagreements)
