"""Synthetic tests for icon readiness/cooldown/proc detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.perception.icon_detector import IconDetector


def _create_base_icon() -> np.ndarray:
    icon = np.zeros((40, 40, 3), dtype=np.uint8)
    icon[:] = (70, 90, 120)
    cv2.rectangle(icon, (4, 4), (35, 35), (80, 180, 240), 2)
    cv2.circle(icon, (20, 20), 7, (20, 50, 200), -1)
    cv2.line(icon, (8, 30), (32, 10), (200, 200, 70), 2)
    return icon


def _write_template(template_root: Path, ability_name: str, icon: np.ndarray) -> None:
    template_root.mkdir(parents=True, exist_ok=True)
    output_path = template_root / f"{ability_name}.png"
    assert cv2.imwrite(str(output_path), icon)


def test_detect_slot_state_ready(tmp_path: Path) -> None:
    icon = _create_base_icon()
    _write_template(tmp_path, "fire_iv", icon)
    detector = IconDetector(
        tmp_path,
        {
            "match_threshold": 0.75,
            "cooldown_brightness_threshold": 0.52,
            "proc_brightness_threshold": 0.85,
        },
    )

    state = detector.detect_slot_state(icon)

    assert state["matched_ability"] == "fire_iv"
    assert state["match_confidence"] >= 0.75
    assert state["ready"] is True
    assert state["on_cooldown"] is False


def test_detect_slot_state_cooldown(tmp_path: Path) -> None:
    icon = _create_base_icon()
    _write_template(tmp_path, "fire_iv", icon)
    detector = IconDetector(
        tmp_path,
        {
            "match_threshold": 0.70,
            "cooldown_brightness_threshold": 0.52,
        },
    )

    cooldown_icon = (icon.astype(np.float32) * 0.25).astype(np.uint8)
    cv2.putText(cooldown_icon, "8", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    state = detector.detect_slot_state(cooldown_icon)

    assert state["on_cooldown"] is True
    assert state["ready"] is False
    assert 0.0 <= state["cooldown_pct"] < 1.0


def test_detect_slot_state_proc(tmp_path: Path) -> None:
    icon = _create_base_icon()
    _write_template(tmp_path, "fire_iv", icon)
    detector = IconDetector(
        tmp_path,
        {
            "match_threshold": 0.70,
            "cooldown_brightness_threshold": 0.50,
            "proc_brightness_threshold": 0.82,
            "proc_border_px": 4,
        },
    )

    proc_icon = icon.copy()
    proc_icon[0:4, :, :] = 255
    proc_icon[-4:, :, :] = 255
    proc_icon[:, 0:4, :] = 255
    proc_icon[:, -4:, :] = 255

    state = detector.detect_slot_state(proc_icon)

    assert state["is_proc"] is True
