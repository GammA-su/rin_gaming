"""Tests for state viewer overlays, snapshots, and web dashboard updates."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.models.action import Action
from src.models.game_state import EntityState, GameState, JobGauge, PlayerState
from tools.state_viewer import StateViewer, WebDashboard


def _minimal_state() -> GameState:
    return GameState(
        timestamp=10.0,
        player=PlayerState(
            job="black_mage",
            hp_pct=1.0,
            mp_pct=1.0,
            buffs=[],
            debuffs=[],
            abilities=[],
            gcd_ready=True,
            position_hint="center",
        ),
        job_gauge=JobGauge(raw_values={}),
        target=EntityState(
            name="boss",
            hp_pct=1.0,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
        ),
        focus_target=None,
        party=[],
        ground_aoes=[],
        fight_time_sec=10.0,
        phase=1,
    )


def test_overlay_drawing_does_not_crash_on_empty_state() -> None:
    viewer = StateViewer.__new__(StateViewer)
    viewer.roi_visible = True
    viewer._roi_toggle = {}
    viewer.roi_manager = SimpleNamespace(regions={}, get_region=lambda _name: None, get_hotbar_slot_regions=lambda hotbar=1: [])
    viewer.bar_reader = SimpleNamespace(last_confidence_by_bar={})
    viewer.aoe_detector = SimpleNamespace(last_raw_detections=[])
    viewer.confidence_threshold = 0.35

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    state = _minimal_state()

    viewer._draw_rois(frame, state)
    viewer._draw_perception_readouts(frame, state)
    viewer._draw_aoe_boxes(frame)

    assert frame.shape == (120, 160, 3)


def test_snapshot_saving_creates_valid_files(tmp_path: Path) -> None:
    viewer = StateViewer.__new__(StateViewer)
    viewer.snapshot_dir = tmp_path
    viewer.current_action = Action.wait("test")
    viewer.action_history = ["wait reason=test"]
    viewer.llm_call_count = 1
    viewer.llm_total_latency_ms = 12.5
    viewer.last_prompt = "prompt"
    viewer.last_response = "response"
    viewer.last_parse_status = "OK"
    viewer.capture = SimpleNamespace(fps=15.0)
    viewer.last_build_ms = 8.0
    viewer.state_builder = SimpleNamespace(get_timing_stats=lambda: {"bars": 1.0, "ocr": 2.0})

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    state = _minimal_state()
    image_path, json_path = viewer._save_snapshot(frame, state)

    assert image_path.exists()
    assert json_path.exists()

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert "state" in payload
    assert "action" in payload
    assert payload["action"]["type"] == "wait"


def test_web_dashboard_serves_and_accepts_websocket_connections() -> None:
    pytest.importorskip("flask")
    pytest.importorskip("flask_socketio")

    dashboard = WebDashboard(host="127.0.0.1", port=5555)
    controls: list[dict[str, str]] = []
    dashboard.set_control_handler(lambda payload: controls.append(payload))

    client = dashboard.create_test_client()
    assert client.is_connected()

    client.emit("control", {"action": "pause"})
    assert controls
    assert controls[0]["action"] == "pause"

    dashboard.emit_update({"state_panel": {"ok": True}})
    packets = client.get_received()
    assert any(packet.get("name") == "state_update" for packet in packets)
