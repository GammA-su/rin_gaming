"""Structured Pydantic models that represent FF14 combat state."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AbilityState(BaseModel):
    """Current usability information for a single ability hotbar slot."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    hotbar_slot: int = Field(ge=1, le=12, description="1-12 hotbar position")
    ready: bool
    cooldown_remaining: float = Field(ge=0.0, description="Seconds remaining; 0.0 if ready")
    is_proc: bool

    @model_validator(mode="after")
    def validate_ready_vs_cooldown(self) -> "AbilityState":
        """Ensure cooldown and ready flags are logically consistent."""
        if self.ready and self.cooldown_remaining > 0.0:
            raise ValueError("ready ability cannot have cooldown_remaining > 0")
        return self


class Buff(BaseModel):
    """Buff/debuff entry with remaining duration and stack count."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    remaining: float = Field(ge=0.0)
    stacks: int = Field(default=1, ge=1)


class EntityState(BaseModel):
    """Observed state for target/focus-target entities."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    hp_pct: float = Field(ge=0.0, le=1.0)
    casting: str | None = None
    cast_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    cast_remaining: float = Field(default=0.0, ge=0.0)
    distance: Literal["melee", "ranged", "far"]
    debuffs: list[Buff] = Field(default_factory=list)
    has_aggro: bool = False
    target_marker: int | None = Field(default=None, ge=1, le=8)
    is_add: bool = False

    @model_validator(mode="after")
    def validate_cast_fields(self) -> "EntityState":
        """Require cast metrics to be zeroed when no cast is active."""
        if self.casting is None and (self.cast_progress > 0.0 or self.cast_remaining > 0.0):
            raise ValueError("cast_progress/cast_remaining must be 0 when casting is None")
        return self


class PlayerState(BaseModel):
    """Observed player state used by both rules and LLM decisioning."""

    model_config = ConfigDict(extra="forbid")

    job: str = Field(min_length=1)
    hp_pct: float = Field(ge=0.0, le=1.0)
    mp_pct: float = Field(ge=0.0, le=1.0)
    buffs: list[Buff] = Field(default_factory=list)
    debuffs: list[Buff] = Field(default_factory=list)
    abilities: list[AbilityState] = Field(default_factory=list)
    gcd_ready: bool
    position_hint: str = Field(min_length=1)


class JobGauge(BaseModel):
    """Generic job gauge container for job-specific raw values."""

    model_config = ConfigDict(extra="forbid")

    raw_values: dict[str, Any] = Field(default_factory=dict)


class PartyMember(BaseModel):
    """Lightweight party member state used for triage decisions."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["tank", "healer", "dps"]
    hp_pct: float = Field(ge=0.0, le=1.0)
    has_aggro: bool
    name: str | None = None
    mp_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    is_dead: bool = False
    debuffs: list[Buff] = Field(default_factory=list)


class GroundAoE(BaseModel):
    """Detected ground danger shape and threat estimate."""

    model_config = ConfigDict(extra="forbid")

    shape: Literal[
        "circle",
        "cone",
        "line",
        "donut",
        "stack_marker",
        "spread_marker",
        "proximity_marker",
        "gaze_marker",
    ]
    threatens_player: bool
    time_to_resolve: float | None = Field(default=None, ge=0.0)


class GameState(BaseModel):
    """Top-level immutable combat snapshot consumed by strategy and LLM."""

    model_config = ConfigDict(extra="forbid")

    timestamp: float
    player: PlayerState
    job_gauge: JobGauge | None = None
    target: EntityState | None = None
    focus_target: EntityState | None = None
    party: list[PartyMember] = Field(default_factory=list)
    enemy_list: list[EntityState] = Field(default_factory=list)
    ground_aoes: list[GroundAoE] = Field(default_factory=list)
    fight_time_sec: float = Field(ge=0.0)
    phase: int | None = Field(default=None, ge=1)

    def summary(self) -> str:
        """Return a compact text summary suitable for prompt injection."""
        parts: list[str] = [
            f"job={self.player.job}",
            f"hp={self.player.hp_pct:.2f}",
            f"mp={self.player.mp_pct:.2f}",
            f"gcd={int(self.player.gcd_ready)}",
            f"pos={self.player.position_hint}",
            f"ft={self.fight_time_sec:.1f}",
        ]

        if self.phase is not None:
            parts.append(f"ph={self.phase}")

        if self.target is not None:
            target_desc = f"tgt={self.target.name}:{self.target.hp_pct:.2f}:{self.target.distance}"
            if self.target.casting:
                target_desc += (
                    f":cast={self.target.casting}@{self.target.cast_progress:.2f}/"
                    f"{self.target.cast_remaining:.1f}s"
                )
            parts.append(target_desc)

        proc_names = [ability.name for ability in self.player.abilities if ability.is_proc][:3]
        if proc_names:
            parts.append("proc=" + ",".join(proc_names))

        aoe_threats = sum(1 for aoe in self.ground_aoes if aoe.threatens_player)
        if aoe_threats:
            parts.append(f"aoe={aoe_threats}")

        if self.party:
            alive = sum(1 for member in self.party if not member.is_dead)
            parts.append(f"pty={alive}/{len(self.party)}")

        if self.enemy_list:
            parts.append(f"en={len(self.enemy_list)}")

        return " ".join(parts)

    def to_compact_json(self) -> str:
        """Serialize with abbreviated keys while dropping `None`/zero values."""
        payload: dict[str, Any] = {
            "ts": self.timestamp,
            "p": self._encode_player(self.player),
            "ft": self.fight_time_sec,
            "pt": [self._encode_party_member(member) for member in self.party],
            "el": [self._encode_entity(enemy) for enemy in self.enemy_list],
            "aoe": [self._encode_ground_aoe(aoe) for aoe in self.ground_aoes],
        }

        if self.job_gauge is not None:
            payload["jg"] = {"rv": self.job_gauge.raw_values}
        if self.target is not None:
            payload["t"] = self._encode_entity(self.target)
        if self.focus_target is not None:
            payload["ftg"] = self._encode_entity(self.focus_target)
        if self.phase is not None:
            payload["ph"] = self.phase

        compact = self._prune_payload(payload)
        return json.dumps(compact, separators=(",", ":"), ensure_ascii=True)

    @staticmethod
    def _encode_ability(ability: AbilityState) -> dict[str, Any]:
        return {
            "n": ability.name,
            "s": ability.hotbar_slot,
            "r": ability.ready,
            "cd": ability.cooldown_remaining,
            "p": ability.is_proc,
        }

    @staticmethod
    def _encode_buff(buff: Buff) -> dict[str, Any]:
        return {
            "n": buff.name,
            "r": buff.remaining,
            "s": buff.stacks,
        }

    def _encode_entity(self, entity: EntityState) -> dict[str, Any]:
        return {
            "n": entity.name,
            "h": entity.hp_pct,
            "c": entity.casting,
            "cp": entity.cast_progress,
            "cr": entity.cast_remaining,
            "di": entity.distance,
            "d": [self._encode_buff(buff) for buff in entity.debuffs],
            "ag": True if entity.has_aggro else None,
            "tm": entity.target_marker,
            "ia": True if entity.is_add else None,
        }

    def _encode_player(self, player: PlayerState) -> dict[str, Any]:
        return {
            "j": player.job,
            "h": player.hp_pct,
            "m": player.mp_pct,
            "b": [self._encode_buff(buff) for buff in player.buffs],
            "d": [self._encode_buff(debuff) for debuff in player.debuffs],
            "a": [self._encode_ability(ability) for ability in player.abilities],
            "g": player.gcd_ready,
            "pos": player.position_hint,
        }

    @staticmethod
    def _encode_party_member(member: PartyMember) -> dict[str, Any]:
        return {
            "r": member.role,
            "h": member.hp_pct,
            "a": member.has_aggro,
            "n": member.name,
            "m": member.mp_pct,
            "x": True if member.is_dead else None,
            "d": [GameState._encode_buff(buff) for buff in member.debuffs],
        }

    @staticmethod
    def _encode_ground_aoe(aoe: GroundAoE) -> dict[str, Any]:
        return {
            "sh": aoe.shape,
            "t": aoe.threatens_player,
            "tr": aoe.time_to_resolve,
        }

    @classmethod
    def _prune_payload(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return None if value == 0 else value
        if isinstance(value, str):
            return value if value else None
        if isinstance(value, list):
            items = [cls._prune_payload(item) for item in value]
            filtered = [item for item in items if item not in (None, {}, [])]
            return filtered or None
        if isinstance(value, dict):
            reduced: dict[str, Any] = {}
            for key, item in value.items():
                pruned = cls._prune_payload(item)
                if pruned not in (None, {}, []):
                    reduced[key] = pruned
            return reduced or None
        return value
