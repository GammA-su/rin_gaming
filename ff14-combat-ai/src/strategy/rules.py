"""Low-latency rule engine for time-critical combat actions."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.models.action import Action, ActionType
from src.models.game_state import GameState


@dataclass(frozen=True)
class _CompiledRule:
    """Internal immutable representation of one job-specific rule."""

    name: str
    priority: int
    condition: "RuleCondition"
    action_spec: dict[str, Any]


class RuleCondition(BaseModel):
    """Safe condition definition for dot-path comparisons."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    value: Any

    def evaluate(self, state: GameState) -> bool:
        """Evaluate this condition against `GameState` without using `eval`."""
        left = _resolve_dot_path(state, self.field)
        op = self.operator.strip().lower()

        if op == "<":
            return _compare_numeric(left, self.value, lambda a, b: a < b)
        if op == ">":
            return _compare_numeric(left, self.value, lambda a, b: a > b)
        if op == "<=":
            return _compare_numeric(left, self.value, lambda a, b: a <= b)
        if op == ">=":
            return _compare_numeric(left, self.value, lambda a, b: a >= b)
        if op == "==":
            return left == self.value
        if op == "!=":
            return left != self.value
        if op == "in":
            if isinstance(self.value, (list, tuple, set)):
                return left in self.value
            return str(left) in str(self.value)
        if op == "not_in":
            if isinstance(self.value, (list, tuple, set)):
                return left not in self.value
            return str(left) not in str(self.value)
        return False


class RuleEngine:
    """Evaluate universal + job-specific priority rules between LLM calls."""

    def __init__(self, job_config: dict[str, Any]) -> None:
        self.job_config = dict(job_config or {})
        self.role = str(self.job_config.get("role", "ranged_dps")).lower()

        self.defensive_abilities: list[str] = [
            str(name)
            for name in self.job_config.get(
                "defensive_abilities",
                ["manaward", "addle", "surecast", "second_wind", "equilibrium", "benediction"],
            )
        ]
        self.interrupt_abilities: list[str] = [
            str(name)
            for name in self.job_config.get(
                "interrupt_abilities",
                ["interject", "head_graze"],
            )
        ]
        self.sprint_ability: str = str(self.job_config.get("sprint_ability", "sprint"))
        self.interruptible_casts: set[str] = {
            str(name).lower() for name in self.job_config.get("interruptible_casts", [])
        }
        self.party_heal_abilities: list[str] = [
            str(name).strip().lower()
            for name in self.job_config.get(
                "party_heal_abilities",
                ["benediction", "tetragrammaton", "assize", "afflatus_rapture", "medica_ii", "cure_ii"],
            )
        ]
        self.provoke_ability: str = str(self.job_config.get("provoke_ability", "provoke")).strip().lower()
        self.add_target_policy: str = str(self.job_config.get("add_target_policy", "marked_then_lowest")).strip().lower()

        self.job_rules: list[_CompiledRule] = []
        self._load_rules_from_yaml_schema()
        self._load_rules_from_priority_schema()
        self.job_rules.sort(key=lambda item: item.priority, reverse=True)

    def evaluate(self, state: GameState) -> Action | None:
        """Evaluate rules in priority order and return first matching action."""
        defensive = self._find_ready_ability(state, self.defensive_abilities)
        if state.player.hp_pct < 0.15 and defensive is not None:
            return Action(
                type=ActionType.ABILITY,
                ability_name=defensive,
                reason=f"survival_hp_low:{state.player.hp_pct:.2f}",
            )

        urgent_dodge = self._urgent_dodge_needed(state)
        if urgent_dodge:
            return Action(
                type=ActionType.DODGE,
                direction=self.evaluate_dodge_direction(state),
                reason="ground_aoe_imminent",
            )

        if self._target_cast_is_interruptible(state):
            interrupt = self._find_ready_ability(state, self.interrupt_abilities)
            if interrupt is not None:
                cast_name = state.target.casting if state.target is not None else "cast"
                return Action(
                    type=ActionType.ABILITY,
                    ability_name=interrupt,
                    reason=f"interrupt:{cast_name}",
                )

        if self._dodge_needed(state):
            sprint = self._find_ready_ability(state, [self.sprint_ability])
            if sprint is not None:
                return Action(
                    type=ActionType.ABILITY,
                    ability_name=sprint,
                    reason="sprint_for_movement",
                )

        if self.role == "healer":
            heal_target_index = self._find_low_party_member_index(state)
            if heal_target_index is not None:
                heal_ability = self._find_ready_ability(state, self.party_heal_abilities)
                if heal_ability is not None:
                    return Action(
                        type=ActionType.ABILITY,
                        ability_name=heal_ability,
                        reason=f"party_heal_emergency:p{heal_target_index}",
                    )

        if self.role == "tank":
            if self._co_tank_dead(state):
                if self._is_ability_ready(state, self.provoke_ability):
                    return Action(
                        type=ActionType.ABILITY,
                        ability_name=self.provoke_ability,
                        reason="co_tank_dead_provoke",
                    )

        if self.role in {"dps", "melee_dps", "ranged_dps", "caster_dps"}:
            switch_target = self._dps_target_switch_index(state)
            if switch_target is not None and switch_target >= 0:
                return Action(
                    type=ActionType.TARGET_SWITCH,
                    target_index=int(switch_target),
                    reason="dps_add_target_switch",
                )

        for rule in self.job_rules:
            if not rule.condition.evaluate(state):
                continue
            action = self._action_from_spec(rule.action_spec, reason=f"job_rule:{rule.name}")
            if action is None:
                continue
            if action.type == ActionType.ABILITY and action.ability_name is not None:
                if not self._is_ability_ready(state, action.ability_name):
                    continue
            return action

        return None

    def evaluate_dodge_direction(self, state: GameState) -> str:
        """Pick a conservative dodge direction from available AoE hints."""
        threatening = [aoe for aoe in state.ground_aoes if aoe.threatens_player]
        if any(aoe.shape == "donut" for aoe in threatening):
            return "in"

        positions = self._get_aoe_relative_positions(state)
        left = sum(1 for value in positions if value == "left")
        right = sum(1 for value in positions if value == "right")
        center = sum(1 for value in positions if value in {"center", "mid"})

        if left > right and left >= center:
            return "right"
        if right > left and right >= center:
            return "left"
        if center > 0:
            return "out"
        if len(threatening) > 1:
            return "out"
        return "out"

    def get_auto_attack_action(self, state: GameState) -> Action:
        """Fallback action when no explicit rule matched."""
        if self.role in {"melee", "melee_dps", "tank"}:
            combo = [str(name) for name in self.job_config.get("melee_combo", [])]
            for ability in combo:
                if self._is_ability_ready(state, ability):
                    return Action(
                        type=ActionType.ABILITY,
                        ability_name=ability,
                        reason="fallback_melee_combo",
                    )
            return Action.wait(reason="fallback_melee_wait")

        if self.role in {"healer"}:
            filler = str(self.job_config.get("healer_filler", "glare"))
            if self._is_ability_ready(state, filler):
                return Action(
                    type=ActionType.ABILITY,
                    ability_name=filler,
                    reason="fallback_healer_filler",
                )
            return Action.wait(reason="fallback_healer_wait")

        dot_name = str(self.job_config.get("dot_ability", "thunder_iii"))
        dot_threshold = float(self.job_config.get("dot_refresh_sec", 3.0))
        if self._should_refresh_dot(state, dot_name, dot_threshold) and self._is_ability_ready(state, dot_name):
            return Action(
                type=ActionType.ABILITY,
                ability_name=dot_name,
                reason="fallback_refresh_dot",
            )
        return Action.wait(reason="fallback_wait_llm")

    def choose_action(self, state: GameState) -> Action:
        """Backward-compatible entrypoint used by existing main loop."""
        action = self.evaluate(state)
        if action is not None:
            return action
        return self.get_auto_attack_action(state)

    def _load_rules_from_yaml_schema(self) -> None:
        for index, raw in enumerate(self.job_config.get("rules", [])):
            if not isinstance(raw, dict):
                continue
            condition_raw = raw.get("condition")
            action_raw = raw.get("action")
            if not isinstance(condition_raw, dict) or not isinstance(action_raw, dict):
                continue

            try:
                condition = RuleCondition(
                    field=str(condition_raw["field"]),
                    operator=str(condition_raw["operator"]),
                    value=condition_raw.get("value"),
                )
            except (ValidationError, KeyError):
                continue

            compiled = _CompiledRule(
                name=str(raw.get("name", f"rule_{index}")),
                priority=int(raw.get("priority", 0)),
                condition=condition,
                action_spec=dict(action_raw),
            )
            self.job_rules.append(compiled)

    def _load_rules_from_priority_schema(self) -> None:
        for index, raw in enumerate(self.job_config.get("priority_rules", [])):
            if not isinstance(raw, dict):
                continue
            expression = raw.get("condition")
            if not isinstance(expression, str):
                continue
            parsed = _parse_simple_condition(expression)
            if parsed is None:
                continue

            action_raw = raw.get("action")
            action_spec = self._normalize_priority_action(action_raw)
            if action_spec is None:
                continue

            self.job_rules.append(
                _CompiledRule(
                    name=str(raw.get("name", f"priority_rule_{index}")),
                    priority=int(raw.get("priority", 50 - index)),
                    condition=parsed,
                    action_spec=action_spec,
                )
            )

    @staticmethod
    def _normalize_priority_action(action: Any) -> dict[str, Any] | None:
        if isinstance(action, str):
            text = action.strip().lower()
            if text == "dodge":
                return {"type": "dodge", "direction": "out"}
            return {"type": "ability", "ability_name": text}
        if isinstance(action, dict):
            return dict(action)
        return None

    @staticmethod
    def _action_from_spec(spec: dict[str, Any], reason: str) -> Action | None:
        raw_type = str(spec.get("type", "ability")).lower()
        if raw_type not in {item.value for item in ActionType}:
            return None

        action_type = ActionType(raw_type)
        try:
            return Action(
                type=action_type,
                ability_name=spec.get("ability_name"),
                hotbar_slot=spec.get("hotbar_slot"),
                direction=spec.get("direction"),
                target_index=spec.get("target_index"),
                reason=reason,
            )
        except ValidationError:
            return None

    @staticmethod
    def _find_ready_ability(state: GameState, ability_names: list[str]) -> str | None:
        for ability_name in ability_names:
            if _is_ability_ready_by_name(state, ability_name):
                return ability_name
        return None

    @staticmethod
    def _is_ability_ready(state: GameState, ability_name: str) -> bool:
        return _is_ability_ready_by_name(state, ability_name)

    @staticmethod
    def _dodge_needed(state: GameState) -> bool:
        return any(aoe.threatens_player for aoe in state.ground_aoes)

    @staticmethod
    def _urgent_dodge_needed(state: GameState) -> bool:
        for aoe in state.ground_aoes:
            if not aoe.threatens_player:
                continue
            if aoe.time_to_resolve is None or aoe.time_to_resolve < 1.5:
                return True
        return False

    def _target_cast_is_interruptible(self, state: GameState) -> bool:
        if state.target is None or not state.target.casting:
            return False
        cast_name = state.target.casting.strip().lower()
        if not cast_name:
            return False
        if not self.interruptible_casts:
            return state.target.cast_remaining > 0.0
        return cast_name in self.interruptible_casts

    @staticmethod
    def _find_low_party_member_index(state: GameState) -> int | None:
        urgent = [
            (idx, member.hp_pct)
            for idx, member in enumerate(state.party)
            if (not member.is_dead) and member.hp_pct < 0.5
        ]
        if not urgent:
            return None
        urgent.sort(key=lambda item: item[1])
        return int(urgent[0][0])

    @staticmethod
    def _co_tank_dead(state: GameState) -> bool:
        tanks = [member for member in state.party if member.role == "tank"]
        if not tanks:
            return False
        return any(member.is_dead for member in tanks)

    def _dps_target_switch_index(self, state: GameState) -> int | None:
        enemies = list(state.enemy_list)
        if not enemies:
            suggested = _read_suggested_target_index(state)
            return suggested if suggested >= 0 else None

        add_indices = [idx for idx, enemy in enumerate(enemies) if enemy.is_add]
        marked_add = [
            (idx, int(enemy.target_marker))
            for idx, enemy in enumerate(enemies)
            if enemy.is_add and enemy.target_marker is not None
        ]

        if self.add_target_policy == "marked_then_lowest":
            if marked_add:
                marked_add.sort(key=lambda item: item[1])
                return int(marked_add[0][0])
            if add_indices:
                return int(min(add_indices, key=lambda idx: enemies[idx].hp_pct))

        if add_indices:
            return int(min(add_indices, key=lambda idx: enemies[idx].hp_pct))

        marked_any = [
            (idx, int(enemy.target_marker))
            for idx, enemy in enumerate(enemies)
            if enemy.target_marker is not None
        ]
        if marked_any:
            marked_any.sort(key=lambda item: item[1])
            return int(marked_any[0][0])

        suggested = _read_suggested_target_index(state)
        return suggested if suggested >= 0 else None

    @staticmethod
    def _should_refresh_dot(state: GameState, dot_name: str, threshold: float) -> bool:
        if state.target is None:
            return False
        needle = dot_name.strip().lower()
        for debuff in state.target.debuffs:
            if debuff.name.strip().lower() == needle:
                return debuff.remaining < threshold
        return True

    @staticmethod
    def _get_aoe_relative_positions(state: GameState) -> list[str]:
        if state.job_gauge is None:
            return []
        raw = state.job_gauge.raw_values
        if not isinstance(raw, dict):
            return []
        positions = raw.get("aoe_relative_positions")
        if isinstance(positions, str):
            return [positions.strip().lower()]
        if isinstance(positions, list):
            return [str(item).strip().lower() for item in positions]
        return []


def _is_ability_ready_by_name(state: GameState, ability_name: str) -> bool:
    needle = ability_name.strip().lower()
    for ability in state.player.abilities:
        if ability.name.strip().lower() == needle:
            return bool(ability.ready)
    return False


def _compare_numeric(left: Any, right: Any, comparator: Any) -> bool:
    try:
        left_num = float(left)
        right_num = float(right)
    except (TypeError, ValueError):
        return False
    return bool(comparator(left_num, right_num))


def _resolve_dot_path(state: GameState, path: str) -> Any:
    current: Any = state
    for part in path.split("."):
        token = part.strip()
        if not token:
            return None
        if isinstance(current, dict):
            if token in current:
                current = current[token]
                continue
            return None
        if isinstance(current, (list, tuple)):
            if token.isdigit():
                index = int(token)
                if 0 <= index < len(current):
                    current = current[index]
                    continue
            return None
        if hasattr(current, token):
            current = getattr(current, token)
            continue
        return None
    return current


_COND_REGEX = re.compile(r"^\s*([A-Za-z0-9_.]+)\s*(<=|>=|==|!=|<|>)\s*(.+?)\s*$")


def _parse_simple_condition(expression: str) -> RuleCondition | None:
    match = _COND_REGEX.match(expression.strip())
    if match is None:
        return None
    field_raw, operator, value_raw = match.groups()
    field = field_raw.strip()
    if field.startswith("job_gauge.") and not field.startswith("job_gauge.raw_values."):
        field = "job_gauge.raw_values." + field.split(".", 1)[1]
    value = _parse_scalar(value_raw)
    try:
        return RuleCondition(field=field, operator=operator, value=value)
    except ValidationError:
        return None


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def _read_suggested_target_index(state: GameState) -> int:
    if state.job_gauge is None or not isinstance(state.job_gauge.raw_values, dict):
        return -1
    value = state.job_gauge.raw_values.get("suggested_target_index", -1)
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1
