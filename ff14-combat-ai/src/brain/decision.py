"""Parse and validate LLM decisions; track action history patterns."""

from __future__ import annotations

import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from src.models.action import Action, ActionType
from src.models.game_state import GameState

LOGGER = logging.getLogger(__name__)


class DecisionParser:
    """Convert raw LLM output into validated, executable `Action` objects."""

    def __init__(self, keybind_config: dict[str, Any] | None = None) -> None:
        self.keybind_config = dict(keybind_config or {})

    def parse_llm_response(self, raw_response: str) -> Action:
        """Parse messy model output into `Action`, returning WAIT on parse failures."""
        try:
            payload = self._parse_payload(raw_response)
            return self._payload_to_action(payload)
        except Exception:
            raw_snippet = " ".join(str(raw_response).split())[:120]
            return Action.wait(reason=f"parse_error: {raw_snippet}")

    def resolve_keybind(self, action: Action) -> Action:
        """Attach key/modifier/duration from configured keybind map."""
        if action.type == ActionType.WAIT:
            return action

        mapping_key: str | None = None
        if action.type == ActionType.ABILITY:
            mapping_key = action.ability_name
        elif action.type == ActionType.DODGE and action.direction:
            mapping_key = f"dodge_{action.direction}"
        elif action.type == ActionType.MOVE and action.direction:
            mapping_key = f"move_{action.direction}"

        if not mapping_key:
            return action

        binding = self.keybind_config.get(mapping_key)
        if binding is None and action.type == ActionType.ABILITY and action.hotbar_slot is not None:
            binding = self.keybind_config.get(f"slot_{action.hotbar_slot}")

        if binding is None:
            LOGGER.warning("No keybind found for action mapping key '%s'", mapping_key)
            return Action.wait(reason=f"missing_keybind:{mapping_key}")

        if isinstance(binding, str):
            return action.model_copy(update={"key": binding, "modifier": None, "duration_ms": None})

        if isinstance(binding, dict):
            update = {
                "key": binding.get("key"),
                "modifier": binding.get("modifier"),
                "duration_ms": binding.get("duration_ms"),
            }
            if not update["key"]:
                LOGGER.warning("Keybind for '%s' missing 'key' field", mapping_key)
                return Action.wait(reason=f"invalid_keybind:{mapping_key}")
            return action.model_copy(update=update)

        LOGGER.warning("Unsupported keybind format for '%s': %r", mapping_key, binding)
        return Action.wait(reason=f"invalid_keybind:{mapping_key}")

    def validate_action(self, action: Action, state: GameState) -> Action:
        """Apply sanity checks against current state and correct unsafe outputs."""
        if action.type == ActionType.ABILITY:
            if action.ability_name is None and action.hotbar_slot is None:
                return Action.wait(reason="invalid_action:no_ability")

            matched = self._find_ability_state(state, action)
            if matched is None:
                return Action.wait(reason="invalid_action:ability_not_available")
            if not matched.ready:
                return Action.wait(reason=f"invalid_action:{matched.name}_on_cooldown")
            return action

        if action.type == ActionType.DODGE:
            aoe_exists = any(aoe.threatens_player for aoe in state.ground_aoes)
            if not aoe_exists:
                return action.model_copy(update={"type": ActionType.MOVE, "reason": "dodge_demoted_no_aoe"})
            return action

        if action.type == ActionType.TARGET_SWITCH:
            max_index = len(state.enemy_list)
            if max_index == 0:
                if state.target is not None:
                    max_index += 1
                if state.focus_target is not None:
                    max_index += 1
            if action.target_index is None or action.target_index < 0 or action.target_index >= max_index:
                return Action.wait(reason="invalid_action:target_not_found")
            return action

        return action

    # Backward-compatible interface used by current main loop.
    def parse(self, llm_output: str) -> Action:
        """Legacy parse method used by main loop."""
        action = self.parse_llm_response(llm_output)
        if self.keybind_config:
            return self.resolve_keybind(action)
        return action

    def _payload_to_action(self, payload: dict[str, Any]) -> Action:
        action_type_raw = str(payload.get("type") or payload.get("action") or payload.get("action_type") or "wait")
        try:
            action_type = ActionType(action_type_raw.lower())
        except ValueError:
            action_type = ActionType.WAIT

        try:
            return Action(
                type=action_type,
                ability_name=payload.get("ability_name") or payload.get("ability"),
                hotbar_slot=payload.get("hotbar_slot"),
                direction=payload.get("direction"),
                target_index=payload.get("target_index"),
                reason=str(payload.get("reason", "llm_decision")),
            )
        except ValidationError:
            return Action.wait(reason="invalid_action")

    @staticmethod
    def _find_ability_state(state: GameState, action: Action) -> Any:
        for ability in state.player.abilities:
            if action.ability_name and ability.name == action.ability_name:
                return ability
            if action.hotbar_slot is not None and ability.hotbar_slot == action.hotbar_slot:
                return ability
        return None

    def _parse_payload(self, raw_response: str) -> dict[str, Any]:
        text = str(raw_response)
        text = self._strip_markdown_fences(text)
        text = self._extract_json_like_block(text)
        text = self._normalize_json_quirks(text)
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("Parsed payload is not a JSON object")
        return payload

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        code_block_pattern = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
        match = code_block_pattern.search(text)
        if match:
            return match.group(1).strip()
        return text.strip()

    @staticmethod
    def _extract_json_like_block(text: str) -> str:
        start = text.find("{")
        if start == -1:
            raise ValueError("No JSON object start found")

        depth = 0
        in_string = False
        escape = False
        end = -1
        for idx, char in enumerate(text[start:], start=start):
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
                continue
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = idx
                    break
        if end == -1:
            raise ValueError("No matching JSON object end found")
        return text[start : end + 1]

    @staticmethod
    def _normalize_json_quirks(text: str) -> str:
        # Remove trailing commas in objects/arrays.
        text = re.sub(r",\s*([}\]])", r"\1", text)

        # Quote unquoted object keys.
        text = re.sub(
            r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*:)',
            r'\1"\2"\3',
            text,
        )
        return text


@dataclass(frozen=True)
class _ActionRecord:
    action: Action
    timestamp: float


class ActionHistory:
    """Ring buffer for recent actions and loop/stuck detection."""

    def __init__(self, max_size: int = 20) -> None:
        self._records: deque[_ActionRecord] = deque(maxlen=max_size)

    def add(self, action: Action, timestamp: float) -> None:
        """Record one action with timestamp."""
        self._records.append(_ActionRecord(action=action, timestamp=float(timestamp)))

    def recent(self, n: int = 3) -> list[Action]:
        """Return the most recent `n` actions."""
        if n <= 0:
            return []
        return [record.action for record in list(self._records)[-n:]]

    def detect_stuck(self) -> bool:
        """True if last 5 actions are identical WAIT actions."""
        if len(self._records) < 5:
            return False
        last_five = list(self._records)[-5:]
        first = last_five[0].action
        if first.type != ActionType.WAIT:
            return False
        signature = self._action_signature(first, include_reason=True)
        return all(record.action.type == ActionType.WAIT and self._action_signature(record.action, include_reason=True) == signature for record in last_five)

    def detect_loop(self) -> bool:
        """True when a 1-3 action motif is repeating in the recent history."""
        records = list(self._records)
        if len(records) < 4:
            return False
        actions = [record.action for record in records]

        max_period = min(3, len(actions) // 2)
        for period in range(1, max_period + 1):
            window = period * 2
            sample = actions[-window:]
            motif = [self._action_signature(action, include_reason=False) for action in sample[:period]]
            repeated = True
            for idx in range(period, window):
                if self._action_signature(sample[idx], include_reason=False) != motif[idx % period]:
                    repeated = False
                    break
            if repeated:
                return True
        return False

    def get_actions_per_minute(self) -> float:
        """Return actions/minute over the currently buffered interval."""
        if len(self._records) < 2:
            return 0.0
        first = self._records[0].timestamp
        last = self._records[-1].timestamp
        elapsed_minutes = max((last - first) / 60.0, 1e-6)
        return len(self._records) / elapsed_minutes

    @staticmethod
    def _action_signature(action: Action, include_reason: bool) -> tuple[Any, ...]:
        signature = (
            action.type.value,
            action.ability_name,
            action.hotbar_slot,
            action.direction,
            action.target_index,
        )
        if include_reason:
            return signature + (action.reason,)
        return signature
