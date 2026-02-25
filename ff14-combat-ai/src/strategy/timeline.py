"""Fight timeline models and query utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
import yaml


MECHANIC_TYPES = {
    "raidwide",
    "tankbuster",
    "stack",
    "spread",
    "positional",
    "adds",
    "enrage",
    "movement",
    "downtime",
    "misc",
}


class Mechanic(BaseModel):
    """One scheduled mechanic in a fight timeline."""

    model_config = ConfigDict(extra="allow")

    time: float = Field(ge=0.0)
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)
    description: str = Field(default="")
    dodge_direction: str | None = None
    pre_position_time: float = Field(default=3.0, ge=0.0)
    mitigation_needed: bool = False
    healing_needed: bool = False
    phase: int | None = Field(default=None, ge=1)

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        text = value.strip().lower()
        if text not in MECHANIC_TYPES:
            raise ValueError(
                f"unsupported mechanic type '{value}'. Allowed: {sorted(MECHANIC_TYPES)}"
            )
        return text

    @field_validator("name", "description")
    @classmethod
    def strip_text_fields(cls, value: str) -> str:
        return value.strip()


class _PhaseWindow(BaseModel):
    """Internal phase representation."""

    phase: int = Field(ge=1)
    start_time: float = Field(ge=0.0)
    end_time: float | None = Field(default=None, ge=0.0)
    mechanics: list[Mechanic] = Field(default_factory=list)


class FightTimeline:
    """Load and query phased fight timelines for proactive planning."""

    def __init__(self, timeline_path: str | Path):
        """Load fight timeline YAML."""
        self.timeline_path = Path(timeline_path)
        self.raw: dict[str, Any] = {}
        self.fight_name: str = ""
        self.abbreviation: str = ""
        self.boss_name: str = ""
        self.total_duration_approx: float = 0.0
        self.enrage_time: float = 0.0
        self.notes: list[str] = []
        self.phases: list[_PhaseWindow] = []
        self._all_mechanics: list[Mechanic] = []

        if self.timeline_path.exists():
            with self.timeline_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            if isinstance(loaded, dict):
                self.raw = dict(loaded)
        self._parse()

    def get_upcoming(self, fight_time_sec: float, lookahead_sec: float = 15) -> list[Mechanic]:
        """Return mechanics happening in the next N seconds."""
        now = max(0.0, float(fight_time_sec))
        end = now + max(0.0, float(lookahead_sec))
        return [
            mechanic
            for mechanic in self._all_mechanics
            if now <= mechanic.time <= end
        ]

    def get_current_phase(self, fight_time_sec: float) -> int:
        """Determine current phase based on fight time."""
        if not self.phases:
            return 1
        t = max(0.0, float(fight_time_sec))
        for phase in self.phases:
            phase_end = phase.end_time if phase.end_time is not None else float("inf")
            if phase.start_time <= t < phase_end:
                return int(phase.phase)
        if t >= (self.phases[-1].end_time or self.phases[-1].start_time):
            return int(self.phases[-1].phase)
        return int(self.phases[0].phase)

    def get_phase_mechanics(self, phase: int) -> list[Mechanic]:
        """Get all mechanics in a phase."""
        target = int(phase)
        for phase_window in self.phases:
            if phase_window.phase == target:
                return list(phase_window.mechanics)
        return []

    @property
    def mechanics(self) -> list[Mechanic]:
        """Return all mechanics sorted by absolute time."""
        return list(self._all_mechanics)

    def _parse(self) -> None:
        self.fight_name = str(self.raw.get("fight_name", "Unknown Fight"))
        self.abbreviation = str(self.raw.get("abbreviation", "")).strip()
        self.boss_name = str(self.raw.get("boss_name", "")).strip()
        self.total_duration_approx = float(self.raw.get("total_duration_approx", 0.0) or 0.0)
        self.enrage_time = float(self.raw.get("enrage_time", 0.0) or 0.0)

        raw_notes = self.raw.get("notes", [])
        if isinstance(raw_notes, str):
            self.notes = [raw_notes.strip()]
        elif isinstance(raw_notes, list):
            self.notes = [str(item).strip() for item in raw_notes if str(item).strip()]
        else:
            self.notes = []

        if isinstance(self.raw.get("phases"), list):
            self._parse_phases(self.raw["phases"])
        elif isinstance(self.raw.get("timeline"), list):
            self._parse_legacy_timeline(self.raw["timeline"])
        else:
            self.phases = []
            self._all_mechanics = []

        self.phases.sort(key=lambda item: (item.start_time, item.phase))
        for phase in self.phases:
            phase.mechanics.sort(key=lambda mechanic: mechanic.time)
        self._all_mechanics = sorted(
            [mechanic for phase in self.phases for mechanic in phase.mechanics],
            key=lambda mechanic: mechanic.time,
        )

    def _parse_phases(self, raw_phases: list[Any]) -> None:
        phases: list[_PhaseWindow] = []
        for index, item in enumerate(raw_phases, start=1):
            if not isinstance(item, dict):
                continue
            phase_num = int(item.get("phase", index))
            start_time = float(item.get("start_time", 0.0))
            end_raw = item.get("end_time")
            end_time = float(end_raw) if end_raw is not None else None
            mechanics = self._parse_mechanics(
                raw_mechanics=item.get("mechanics", []),
                fallback_phase=phase_num,
            )
            phases.append(
                _PhaseWindow(
                    phase=phase_num,
                    start_time=start_time,
                    end_time=end_time,
                    mechanics=mechanics,
                )
            )
        self.phases = phases

    def _parse_legacy_timeline(self, raw_timeline: list[Any]) -> None:
        mechanics = self._parse_mechanics(raw_timeline, fallback_phase=1, legacy=True)
        max_time = max((mechanic.time for mechanic in mechanics), default=0.0)
        self.phases = [
            _PhaseWindow(
                phase=1,
                start_time=0.0,
                end_time=max_time if max_time > 0 else None,
                mechanics=mechanics,
            )
        ]

    @staticmethod
    def _parse_mechanics(
        raw_mechanics: Any,
        fallback_phase: int,
        legacy: bool = False,
    ) -> list[Mechanic]:
        if not isinstance(raw_mechanics, list):
            return []
        mechanics: list[Mechanic] = []
        for entry in raw_mechanics:
            if not isinstance(entry, dict):
                continue

            if legacy:
                payload = {
                    "time": entry.get("time", 0.0),
                    "name": entry.get("name", entry.get("mechanic", "unknown")),
                    "type": entry.get("type", "misc"),
                    "description": entry.get("description", entry.get("note", "")),
                    "dodge_direction": entry.get("dodge_direction"),
                    "pre_position_time": entry.get("pre_position_time", 3.0),
                    "mitigation_needed": bool(entry.get("mitigation_needed", False)),
                    "healing_needed": bool(entry.get("healing_needed", False)),
                    "phase": fallback_phase,
                }
            else:
                payload = {
                    "time": entry.get("time", 0.0),
                    "name": entry.get("name", entry.get("mechanic", "unknown")),
                    "type": entry.get("type", "misc"),
                    "description": entry.get("description", entry.get("note", "")),
                    "dodge_direction": entry.get("dodge_direction"),
                    "pre_position_time": entry.get("pre_position_time", 3.0),
                    "mitigation_needed": bool(entry.get("mitigation_needed", False)),
                    "healing_needed": bool(entry.get("healing_needed", False)),
                    "phase": int(entry.get("phase", fallback_phase)),
                }

            try:
                mechanics.append(Mechanic.model_validate(payload))
            except ValidationError:
                continue
        mechanics.sort(key=lambda mechanic: mechanic.time)
        return mechanics
