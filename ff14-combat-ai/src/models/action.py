"""Action-space models for FF14 combat control."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ActionType(str, Enum):
    """Supported action families emitted by rules/LLM."""

    ABILITY = "ability"
    DODGE = "dodge"
    MOVE = "move"
    TARGET_SWITCH = "target"
    WAIT = "wait"


class Action(BaseModel):
    """Concrete action command consumed by the execution layer."""

    model_config = ConfigDict(extra="forbid")

    type: ActionType
    ability_name: str | None = None
    hotbar_slot: int | None = Field(default=None, ge=1, le=12)
    direction: Literal["left", "right", "in", "out", "stack"] | None = None
    target_index: int | None = Field(default=None, ge=0)
    key: str | None = None
    modifier: Literal["ctrl", "shift", "alt"] | None = None
    duration_ms: int | None = Field(default=None, ge=1)
    reason: str = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        """Require non-empty reason text after trimming whitespace."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("reason must not be empty")
        return stripped

    @model_validator(mode="after")
    def validate_type_specific_fields(self) -> "Action":
        """Enforce legal field combinations per action type."""
        if self.type == ActionType.ABILITY:
            if self.ability_name is None and self.hotbar_slot is None:
                raise ValueError("ABILITY action requires ability_name or hotbar_slot")
        else:
            if self.ability_name is not None or self.hotbar_slot is not None:
                raise ValueError("ability_name/hotbar_slot only valid for ABILITY actions")

        if self.type in (ActionType.DODGE, ActionType.MOVE):
            if self.direction is None:
                raise ValueError("DODGE/MOVE actions require direction")
        elif self.direction is not None:
            raise ValueError("direction only valid for DODGE/MOVE actions")

        if self.type == ActionType.TARGET_SWITCH:
            if self.target_index is None:
                raise ValueError("TARGET_SWITCH action requires target_index")
        elif self.target_index is not None:
            raise ValueError("target_index only valid for TARGET_SWITCH actions")

        return self

    @classmethod
    def wait(cls, reason: str = "no action needed") -> "Action":
        """Construct a WAIT action with a default reason."""
        return cls(type=ActionType.WAIT, reason=reason)
