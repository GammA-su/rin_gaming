"""Job configuration discovery, loading, and validation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
import yaml


_COND_REGEX = re.compile(r"^\s*([A-Za-z0-9_.]+)\s*(<=|>=|==|!=|<|>)\s*(.+?)\s*$")


def _safe_load_yaml(path: Path) -> Any:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def parse_condition_field(expression: str) -> str | None:
    """Extract the left-hand field path from a simple condition expression."""
    match = _COND_REGEX.match(str(expression).strip())
    if match is None:
        return None
    field = match.group(1).strip()
    if field.startswith("job_gauge.") and not field.startswith("job_gauge.raw_values."):
        return "job_gauge.raw_values." + field.split(".", 1)[1]
    return field


def is_valid_condition_field(field: str, gauge_fields: list[str]) -> bool:
    """Check whether a rule condition field path is valid for `GameState`."""
    text = str(field).strip()
    if not text:
        return False

    if text in {"timestamp", "fight_time_sec", "phase"}:
        return True

    if text.startswith("job_gauge.raw_values."):
        gauge_key = text.split(".", 3)[-1]
        return bool(gauge_key) and gauge_key in {item.strip() for item in gauge_fields}

    if text.startswith("player."):
        token = text.split(".", 2)[1] if "." in text else ""
        return token in {
            "job",
            "hp_pct",
            "mp_pct",
            "buffs",
            "debuffs",
            "abilities",
            "gcd_ready",
            "position_hint",
        }

    if text.startswith("target."):
        token = text.split(".", 2)[1] if "." in text else ""
        return token in {"name", "hp_pct", "casting", "cast_progress", "cast_remaining", "distance", "debuffs"}

    if text.startswith("focus_target."):
        token = text.split(".", 2)[1] if "." in text else ""
        return token in {"name", "hp_pct", "casting", "cast_progress", "cast_remaining", "distance", "debuffs"}

    if re.match(r"^party\.\d+\.(role|hp_pct|has_aggro|name|mp_pct|is_dead|debuffs)$", text):
        return True

    if re.match(r"^ground_aoes\.\d+\.(shape|threatens_player|time_to_resolve)$", text):
        return True

    if re.match(
        r"^enemy_list\.\d+\.(name|hp_pct|has_aggro|target_marker|is_add|casting|cast_progress|cast_remaining|distance|debuffs)$",
        text,
    ):
        return True

    if re.match(r"^player\.abilities\.\d+\.(name|hotbar_slot|ready|cooldown_remaining|is_proc)$", text):
        return True

    if re.match(r"^target\.debuffs\.\d+\.(name|remaining|stacks)$", text):
        return True

    if re.match(r"^party\.\d+\.debuffs\.\d+\.(name|remaining|stacks)$", text):
        return True

    if re.match(r"^enemy_list\.\d+\.debuffs\.\d+\.(name|remaining|stacks)$", text):
        return True

    return False


class JobConfig(BaseModel):
    """Validated job-definition payload consumed by LLM + rule systems."""

    model_config = ConfigDict(extra="allow")

    job_name: str = Field(min_length=1)
    abbreviation: str | None = None
    role: Literal["tank", "healer", "melee_dps", "ranged_dps", "caster_dps"]
    gcd_base: float = Field(gt=0.0)
    rotation_text: str = Field(min_length=1)
    priority_rules: list[dict[str, Any]] = Field(default_factory=list)
    abilities: dict[str, dict[str, Any]] = Field(default_factory=dict)
    gauge_fields: list[str] = Field(default_factory=list)
    opener: list[str] = Field(default_factory=list)
    important_buffs: list[str] = Field(default_factory=list)
    important_debuffs: list[str] = Field(default_factory=list)

    # Compatibility fields used by existing runtime modules.
    rotation_priority: str | None = None
    gcd_abilities: list[str] = Field(default_factory=list)
    ogcd_abilities: list[str] = Field(default_factory=list)
    rules: list[dict[str, Any]] = Field(default_factory=list)
    defensive_abilities: list[str] = Field(default_factory=list)
    interrupt_abilities: list[str] = Field(default_factory=list)
    sprint_ability: str | None = None
    interruptible_casts: list[str] = Field(default_factory=list)
    dot_ability: str | None = None
    dot_refresh_sec: float | None = None
    healer_filler: str | None = None
    melee_combo: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_config(self) -> "JobConfig":
        """Cross-field validation for ability/rule/opening consistency."""
        if not self.rotation_priority:
            self.rotation_priority = self.rotation_text

        if not self.abilities:
            raise ValueError("abilities must define at least one ability")
        ability_names = set(self.abilities.keys())

        if not self.gcd_abilities or not self.ogcd_abilities:
            gcd = [name for name, meta in self.abilities.items() if str(meta.get("type", "")).lower() == "gcd"]
            ogcd = [name for name, meta in self.abilities.items() if str(meta.get("type", "")).lower() == "ogcd"]
            self.gcd_abilities = self.gcd_abilities or gcd
            self.ogcd_abilities = self.ogcd_abilities or ogcd

        for sequence_name, sequence in (
            ("opener", self.opener),
            ("gcd_abilities", self.gcd_abilities),
            ("ogcd_abilities", self.ogcd_abilities),
            ("defensive_abilities", self.defensive_abilities),
            ("interrupt_abilities", self.interrupt_abilities),
            ("melee_combo", self.melee_combo),
        ):
            missing = [item for item in sequence if item not in ability_names]
            if missing:
                raise ValueError(f"{sequence_name} contains undefined abilities: {missing}")

        if self.sprint_ability and self.sprint_ability not in ability_names:
            raise ValueError(f"sprint_ability '{self.sprint_ability}' is not in abilities")
        if self.dot_ability and self.dot_ability not in ability_names:
            raise ValueError(f"dot_ability '{self.dot_ability}' is not in abilities")
        if self.healer_filler and self.healer_filler not in ability_names:
            raise ValueError(f"healer_filler '{self.healer_filler}' is not in abilities")

        rotation_refs = set(re.findall(r"`([a-z0-9_]+)`", self.rotation_text))
        missing_rotation = sorted(name for name in rotation_refs if name not in ability_names)
        if missing_rotation:
            raise ValueError(f"rotation_text references undefined abilities: {missing_rotation}")

        self._validate_rule_actions(ability_names)
        self._validate_rule_conditions()
        return self

    def _validate_rule_actions(self, ability_names: set[str]) -> None:
        for group_name, rules in (("priority_rules", self.priority_rules), ("rules", self.rules)):
            for rule in rules:
                if not isinstance(rule, dict):
                    raise ValueError(f"{group_name} entries must be objects")
                action = rule.get("action")

                if isinstance(action, str):
                    action_name = action.strip().lower()
                    if action_name in {"dodge", "move", "wait", "target"}:
                        continue
                    if action_name not in ability_names:
                        raise ValueError(f"{group_name} action '{action_name}' is not in abilities")
                    continue

                if isinstance(action, dict):
                    action_type = str(action.get("type", "ability")).strip().lower()
                    if action_type == "ability":
                        ability_name = action.get("ability_name")
                        if not isinstance(ability_name, str) or ability_name not in ability_names:
                            raise ValueError(
                                f"{group_name} ability action '{ability_name}' is not in abilities"
                            )
                    continue

                if action is not None:
                    raise ValueError(f"{group_name} action has unsupported format: {action!r}")

    def _validate_rule_conditions(self) -> None:
        for group_name, rules in (("priority_rules", self.priority_rules), ("rules", self.rules)):
            for rule in rules:
                if not isinstance(rule, dict):
                    continue
                condition = rule.get("condition")

                field_name: str | None = None
                if isinstance(condition, dict):
                    field_raw = condition.get("field")
                    if isinstance(field_raw, str):
                        field_name = field_raw
                elif isinstance(condition, str):
                    field_name = parse_condition_field(condition)

                if field_name is None:
                    continue
                if not is_valid_condition_field(field_name, self.gauge_fields):
                    raise ValueError(
                        f"{group_name} condition references invalid GameState field: {field_name}"
                    )


class JobLoader:
    """Discover and load validated job configuration files."""

    def __init__(self):
        """Discovers available job configs."""
        self.project_root = Path(__file__).resolve().parents[2]
        self.jobs_dir = self.project_root / "config" / "jobs"
        self._canonical_jobs: dict[str, Path] = {}
        self._aliases: dict[str, str] = {}
        self._discover()

    def load(self, job_name: str) -> JobConfig:
        """Load and validate a job config."""
        if not self._canonical_jobs:
            self._discover()

        normalized = self._normalize_name(job_name)
        canonical = self._aliases.get(normalized, normalized)
        path = self._canonical_jobs.get(canonical)
        if path is None:
            raise FileNotFoundError(f"Unknown job config: {job_name}")

        payload = _safe_load_yaml(path)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid job config structure: {path}")
        try:
            config = JobConfig.model_validate(payload)
        except ValidationError as exc:
            raise ValueError(f"Invalid job config '{path.name}': {exc}") from exc
        return config

    def list_jobs(self) -> list[str]:
        """List all configured jobs."""
        if not self._canonical_jobs:
            self._discover()
        return sorted(self._canonical_jobs.keys())

    def _discover(self) -> None:
        self._canonical_jobs.clear()
        self._aliases.clear()

        if not self.jobs_dir.exists():
            return

        for path in sorted(self.jobs_dir.glob("*.y*ml")):
            if path.name.startswith("."):
                continue
            canonical = path.stem.strip().lower()
            if not canonical:
                continue
            self._canonical_jobs[canonical] = path
            self._aliases[canonical] = canonical

            payload = _safe_load_yaml(path)
            if isinstance(payload, dict):
                job_name = payload.get("job_name")
                abbreviation = payload.get("abbreviation")

                if isinstance(job_name, str) and job_name.strip():
                    self._aliases[self._normalize_name(job_name)] = canonical
                if isinstance(abbreviation, str) and abbreviation.strip():
                    self._aliases[self._normalize_name(abbreviation)] = canonical

    @staticmethod
    def _normalize_name(value: str) -> str:
        text = str(value).strip().lower()
        text = text.replace(" ", "_").replace("-", "_")
        return re.sub(r"__+", "_", text)
