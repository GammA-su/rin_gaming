"""Tests for party list perception and emergency detection."""

from __future__ import annotations

import numpy as np

from src.models.game_state import Buff, PartyMember
from src.perception.party_reader import PartyReader


def _make_party_frame(rows: int = 4, row_height: int = 32, width: int = 340) -> np.ndarray:
    frame = np.zeros((rows * row_height, width, 3), dtype=np.uint8)
    frame[:] = (18, 18, 18)
    return frame


def _paint_row(
    frame: np.ndarray,
    row_index: int,
    *,
    row_height: int = 32,
    role_color: tuple[int, int, int] = (0, 0, 255),
    hp_pct: float = 1.0,
    mp_pct: float = 1.0,
    aggro: bool = False,
    dead: bool = False,
    doom: bool = False,
) -> None:
    y1 = row_index * row_height
    y2 = y1 + row_height
    row = frame[y1:y2, :]
    if dead:
        row[:] = (80, 80, 80)
    row[0:24, 0:24] = role_color

    hp_w = int(140 * max(0.0, min(1.0, hp_pct)))
    if hp_w > 0:
        row[4:14, 28 : 28 + hp_w] = (0, 255, 0)

    mp_w = int(100 * max(0.0, min(1.0, mp_pct)))
    if mp_w > 0:
        row[18:26, 28 : 28 + mp_w] = (255, 0, 255)

    if aggro:
        row[0:10, 0:10] = (0, 255, 255)

    if doom:
        row[4:20, 172:188] = (255, 0, 255)


def test_party_reader_reads_roles_hp_aggro_dead_and_debuffs() -> None:
    row_height = 32
    frame = _make_party_frame(rows=4, row_height=row_height)
    _paint_row(frame, 0, row_height=row_height, role_color=(255, 0, 0), hp_pct=0.95, mp_pct=0.90, aggro=True)  # tank
    _paint_row(frame, 1, row_height=row_height, role_color=(0, 255, 0), hp_pct=0.88, mp_pct=0.70)  # healer
    _paint_row(frame, 2, row_height=row_height, role_color=(0, 0, 255), hp_pct=0.42, mp_pct=0.55, doom=True)  # dps + doom
    _paint_row(frame, 3, row_height=row_height, role_color=(255, 0, 0), hp_pct=0.0, mp_pct=0.0, dead=True)  # dead tank

    reader = PartyReader(
        {
            "party_list_roi": [0, 0, frame.shape[1], frame.shape[0]],
            "member_count": 4,
            "row_height": row_height,
        }
    )
    party = reader.read_party_list(frame)

    assert len(party) == 4
    assert party[0].role == "tank"
    assert party[1].role == "healer"
    assert party[2].role == "dps"
    assert party[0].has_aggro is True
    assert party[0].hp_pct > 0.9
    assert party[3].is_dead is True
    assert any(buff.name == "doom" for buff in party[2].debuffs)

    emergency = reader.detect_party_emergency(party)
    assert emergency == "tank_dead"


def test_party_reader_party_low_hp_emergency() -> None:
    reader = PartyReader({})
    party = [
        PartyMember(role="tank", hp_pct=0.49, has_aggro=True, debuffs=[]),
        PartyMember(role="healer", hp_pct=0.48, has_aggro=False, debuffs=[]),
        PartyMember(role="dps", hp_pct=0.95, has_aggro=False, debuffs=[]),
    ]
    assert reader.detect_party_emergency(party) == "party_low_hp"


def test_party_reader_doom_emergency_when_no_death() -> None:
    reader = PartyReader({})
    party = [
        PartyMember(role="tank", hp_pct=0.90, has_aggro=True, debuffs=[]),
        PartyMember(role="healer", hp_pct=0.88, has_aggro=False, debuffs=[Buff(name="doom", remaining=5.0)]),
    ]
    assert reader.detect_party_emergency(party) == "doom_cleanse_needed"
