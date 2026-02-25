"""Tests for perception state orchestration and timing paths."""

from __future__ import annotations

import time

import cv2
import numpy as np
import yaml

from src.models.game_state import EntityState, GameState, PartyMember
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader, load_color_profiles
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.roi_manager import ROIManager
from src.perception.state_builder import StateBuilder


def _make_rois_config() -> dict[str, object]:
    return {
        "settings": {
            "hotbar_slot_size": 20,
            "hotbar_slot_spacing": 2,
            "hotbar_slot_count": 12,
        },
        "player_hp_bar": {"x": 20, "y": 300, "w": 220, "h": 14},
        "player_mp_bar": {"x": 20, "y": 318, "w": 220, "h": 14},
        "player_job_gauge": {"x": 260, "y": 316, "w": 120, "h": 16},
        "target_hp_bar": {"x": 320, "y": 30, "w": 220, "h": 14},
        "target_cast_bar": {"x": 300, "y": 50, "w": 260, "h": 24},
        "target_info": {"x": 320, "y": 10, "w": 220, "h": 18},
        "focus_target_hp_bar": {"x": 560, "y": 30, "w": 200, "h": 14},
        "focus_target_cast_bar": {"x": 560, "y": 50, "w": 200, "h": 24},
        "party_list": {"x": 620, "y": 100, "w": 150, "h": 220},
        "enemy_list": {"x": 620, "y": 10, "w": 160, "h": 80},
        "hotbar_1": {"x": 220, "y": 338, "w": 262, "h": 24},
        "hotbar_2": {"x": 220, "y": 0, "w": 0, "h": 0},
        "hotbar_3": {"x": 220, "y": 0, "w": 0, "h": 0},
        "buff_bar": {"x": 300, "y": 80, "w": 240, "h": 30},
        "debuff_bar": {"x": 300, "y": 116, "w": 240, "h": 30},
        "game_world": {"x": 0, "y": 0, "w": 800, "h": 380},
    }


def _make_synthetic_frame() -> np.ndarray:
    frame = np.zeros((380, 800, 3), dtype=np.uint8)
    frame[:] = (18, 18, 18)

    # player HP 50%
    frame[300:314, 20:130] = (0, 255, 0)
    # player MP 75%
    frame[318:332, 20:185] = (255, 0, 255)
    # target HP ~40%
    frame[30:44, 320:408] = (0, 255, 0)
    # job gauge
    frame[316:332, 260:340] = (255, 0, 0)

    # cast bar text
    cv2.putText(
        frame,
        "Fire IV",
        (320, 67),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    # hotbar slots (bright = likely ready)
    for index in range(12):
        x1 = 220 + index * 22
        x2 = x1 + 20
        frame[338:358, x1:x2] = (80, 140, 220)
        cv2.rectangle(frame, (x1, 338), (x2 - 1, 357), (220, 220, 220), 1)

    # orange circle in world area for AoE fallback
    cv2.circle(frame, (420, 200), 42, (0, 140, 255), -1)
    return frame


def _build_state_builder(roi_manager: ROIManager) -> StateBuilder:
    color_profiles = load_color_profiles("config/color_profiles.yaml")
    bar_reader = BarReader(color_profiles)
    icon_detector = IconDetector(
        template_dir="training/templates",
        config={"match_threshold": 0.0, "slot_size": 20, "slot_spacing": 2},
    )
    ocr_reader = OCRReader({"engine": "template", "lang": "en", "gpu": False})
    aoe_detector = AOEDetector(
        model_path="",
        config={"enable_yolo": False, "fallback_min_contour_area": 80.0},
    )
    return StateBuilder(
        config={"job": "black_mage", "icon_hotbars": [1], "position_hint": "center"},
        roi_manager=roi_manager,
        bar_reader=bar_reader,
        icon_detector=icon_detector,
        ocr_reader=ocr_reader,
        aoe_detector=aoe_detector,
    )


def test_state_builder_assembles_game_state(tmp_path) -> None:
    rois_path = tmp_path / "rois.yaml"
    with rois_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(_make_rois_config(), handle, sort_keys=False)

    roi_manager = ROIManager(rois_path)
    state_builder = _build_state_builder(roi_manager)
    frame = _make_synthetic_frame()

    state = state_builder.build_state(frame, timestamp=100.0)

    assert isinstance(state, GameState)
    assert abs(state.player.hp_pct - 0.5) <= 0.10
    assert abs(state.player.mp_pct - 0.75) <= 0.10
    assert state.target is not None
    assert abs(state.target.hp_pct - 0.4) <= 0.12
    assert len(state.player.abilities) == 12
    assert len(state.ground_aoes) >= 1


def test_state_builder_parallel_and_sequential_paths(tmp_path) -> None:
    rois_path = tmp_path / "rois.yaml"
    with rois_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(_make_rois_config(), handle, sort_keys=False)

    roi_manager = ROIManager(rois_path)
    state_builder = _build_state_builder(roi_manager)
    frame = _make_synthetic_frame()

    start_seq = time.perf_counter()
    seq_state = state_builder.build_state(frame, timestamp=10.0)
    seq_ms = (time.perf_counter() - start_seq) * 1000.0

    start_par = time.perf_counter()
    par_state = state_builder.build_state_parallel(frame, timestamp=11.0)
    par_ms = (time.perf_counter() - start_par) * 1000.0

    assert isinstance(seq_state, GameState)
    assert isinstance(par_state, GameState)
    assert seq_ms < 1000.0
    assert par_ms < 1000.0

    timings = state_builder.get_timing_stats()
    assert "bars" in timings
    assert "ocr" in timings
    assert "aoe" in timings


def test_state_builder_includes_party_and_enemy_data(tmp_path) -> None:
    class _FakePartyReader:
        def read_party_list(self, _frame: np.ndarray) -> list[PartyMember]:
            return [
                PartyMember(role="tank", hp_pct=0.91, has_aggro=True, name="Tank One"),
                PartyMember(role="healer", hp_pct=0.84, has_aggro=False, name="Healer One"),
            ]

        def detect_party_emergency(self, _party: list[PartyMember]) -> str | None:
            return "party_low_hp"

    class _FakeEnemyReader:
        def read_enemy_list(self, _frame: np.ndarray) -> list[EntityState]:
            return [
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

        def suggest_target_priority(self, _enemies: list[EntityState], _player_role: str) -> int:
            return 0

    rois_path = tmp_path / "rois.yaml"
    with rois_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(_make_rois_config(), handle, sort_keys=False)

    roi_manager = ROIManager(rois_path)
    state_builder = _build_state_builder(roi_manager)
    state_builder.party_reader = _FakePartyReader()
    state_builder.enemy_list_reader = _FakeEnemyReader()
    frame = _make_synthetic_frame()

    state = state_builder.build_state_parallel(frame, timestamp=12.0)
    timings = state_builder.get_timing_stats()

    assert len(state.party) == 2
    assert len(state.enemy_list) == 1
    assert state.job_gauge is not None
    assert state.job_gauge.raw_values.get("party_emergency") == "party_low_hp"
    assert state.job_gauge.raw_values.get("suggested_target_index") == 0
    assert "party" in timings
    assert "enemy_list" in timings
