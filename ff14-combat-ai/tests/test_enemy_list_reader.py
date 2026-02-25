"""Tests for enemy list perception and target priority heuristics."""

from __future__ import annotations

import numpy as np

from src.models.game_state import EntityState
from src.perception.enemy_list_reader import EnemyListReader


def _make_enemy_frame(rows: int = 3, row_height: int = 28, width: int = 220) -> np.ndarray:
    frame = np.zeros((rows * row_height, width, 3), dtype=np.uint8)
    frame[:] = (18, 18, 18)
    return frame


def _paint_enemy_row(
    frame: np.ndarray,
    row_index: int,
    *,
    row_height: int = 28,
    hp_pct: float = 1.0,
    has_aggro: bool = False,
    marker_color: tuple[int, int, int] | None = None,
) -> None:
    y1 = row_index * row_height
    y2 = y1 + row_height
    row = frame[y1:y2, :]
    hp_w = int(140 * max(0.0, min(1.0, hp_pct)))
    if hp_w > 0:
        row[18:26, 20 : 20 + hp_w] = (0, 255, 0)
    if has_aggro:
        row[2:14, 2:14] = (0, 0, 255)
    if marker_color is not None:
        row[2:16, 164:178] = marker_color


def test_enemy_list_reader_with_multiple_enemies() -> None:
    frame = _make_enemy_frame(rows=3)
    _paint_enemy_row(frame, 0, hp_pct=0.70, has_aggro=False, marker_color=(0, 255, 255))  # marker 2
    _paint_enemy_row(frame, 1, hp_pct=0.95, has_aggro=True, marker_color=(0, 0, 255))  # marker 1
    _paint_enemy_row(frame, 2, hp_pct=0.35, has_aggro=False, marker_color=None)

    names = iter(["Add Orb", "Boss Prime", "Add Soldier"])
    reader = EnemyListReader(
        {
            "enemy_list_roi": [0, 0, frame.shape[1], frame.shape[0]],
            "max_enemies": 3,
            "row_height": 28,
            "name_reader": lambda _roi: next(names, ""),
        }
    )

    enemies = reader.read_enemy_list(frame)

    assert len(enemies) == 3
    assert enemies[0].name == "Add Orb"
    assert enemies[1].has_aggro is True
    assert enemies[0].target_marker == 2
    assert enemies[1].target_marker == 1
    assert enemies[0].is_add is True
    assert enemies[1].is_add is False
    assert enemies[2].hp_pct < enemies[0].hp_pct


def test_target_priority_logic() -> None:
    reader = EnemyListReader({})
    enemies = [
        EntityState(
            name="Add A",
            hp_pct=0.60,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=False,
            target_marker=2,
            is_add=True,
        ),
        EntityState(
            name="Boss",
            hp_pct=0.62,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=True,
            target_marker=1,
            is_add=False,
        ),
        EntityState(
            name="Add B",
            hp_pct=0.30,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=False,
            target_marker=None,
            is_add=True,
        ),
    ]

    assert reader.suggest_target_priority(enemies, "dps") == 2
    assert reader.suggest_target_priority(enemies, "tank") == 0
    assert reader.suggest_target_priority([], "dps") == -1


def test_target_priority_prefers_markers_when_hp_similar() -> None:
    reader = EnemyListReader({"similar_hp_threshold": 0.10})
    enemies = [
        EntityState(
            name="Mob A",
            hp_pct=0.55,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=True,
            target_marker=3,
            is_add=False,
        ),
        EntityState(
            name="Mob B",
            hp_pct=0.58,
            casting=None,
            cast_progress=0.0,
            cast_remaining=0.0,
            distance="ranged",
            debuffs=[],
            has_aggro=True,
            target_marker=1,
            is_add=False,
        ),
    ]
    assert reader.suggest_target_priority(enemies, "dps") == 1
