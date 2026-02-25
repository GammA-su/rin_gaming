"""Detect meaningful GameState changes and gate LLM calls."""

from __future__ import annotations

import time
from typing import Any

from src.models.game_state import AbilityState, Buff, GameState


class StateChangeDetector:
    """Decide if/why the current frame should trigger an LLM consultation."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Load change thresholds and interval controls."""
        thresholds = dict(config.get("state_change_thresholds", {}))

        self.hp_delta_threshold = float(config.get("hp_delta_threshold", thresholds.get("hp_delta", 0.05)))
        self.mp_delta_threshold = float(config.get("mp_delta_threshold", thresholds.get("mp_delta", 0.10)))

        self.new_cast_detected = bool(config.get("new_cast_detected", True))
        self.ability_became_ready = bool(config.get("ability_became_ready", True))
        self.proc_appeared = bool(config.get("proc_appeared", True))
        self.aoe_appeared = bool(config.get("aoe_appeared", True))
        self.buff_expired = bool(config.get("buff_expired", True))
        self.phase_changed = bool(config.get("phase_changed", True))

        self.min_interval_ms = int(config.get("min_interval_ms", config.get("llm_call_interval_ms", 500)))
        self.max_interval_ms = int(config.get("max_interval_ms", 3000))
        self.important_buffs = {
            str(name).lower()
            for name in config.get("important_buffs", ["enochian", "ley lines", "swiftcast"])
        }

        self._last_llm_call_timestamp: float | None = None
        self._last_reasons: list[str] = []

    def should_call_llm(self, prev_state: GameState, curr_state: GameState) -> tuple[bool, list[str]]:
        """Return `(should_call, reasons)` based on state deltas and interval limits."""
        reasons: list[str] = []

        hp_delta = abs(curr_state.player.hp_pct - prev_state.player.hp_pct)
        if hp_delta > self.hp_delta_threshold:
            reasons.append(f"player HP changed by {hp_delta:.2f} to {curr_state.player.hp_pct:.2f}")
            if curr_state.player.hp_pct < 0.20:
                reasons.append(f"player HP critical ({curr_state.player.hp_pct:.2f})")

        mp_delta = abs(curr_state.player.mp_pct - prev_state.player.mp_pct)
        if mp_delta > self.mp_delta_threshold:
            reasons.append(f"player MP changed by {mp_delta:.2f} to {curr_state.player.mp_pct:.2f}")

        if self.new_cast_detected:
            previous_cast = prev_state.target.casting if prev_state.target else None
            current_cast = curr_state.target.casting if curr_state.target else None
            if previous_cast is None and current_cast:
                reasons.append(f"target started casting {current_cast}")

        if self.ability_became_ready:
            for ability in self._abilities_became_ready(prev_state.player.abilities, curr_state.player.abilities):
                reasons.append(f"{ability.name} came off cooldown")

        if self.proc_appeared:
            for ability in self._procs_appeared(prev_state.player.abilities, curr_state.player.abilities):
                reasons.append(f"{ability.name} proc activated")

        if self.aoe_appeared:
            previous_len = len(prev_state.ground_aoes)
            current_len = len(curr_state.ground_aoes)
            if current_len > previous_len:
                reasons.append(f"ground AoE count increased to {current_len}")

            prev_threat = any(aoe.threatens_player for aoe in prev_state.ground_aoes)
            curr_threat = any(aoe.threatens_player for aoe in curr_state.ground_aoes)
            if curr_threat and not prev_threat:
                reasons.append("ground AoE appeared near player")

        if self.buff_expired:
            expired = self._important_buffs_expired(prev_state.player.buffs, curr_state.player.buffs)
            for buff_name in expired:
                reasons.append(f"important buff expired: {buff_name}")

        if self.phase_changed and prev_state.phase != curr_state.phase:
            reasons.append(f"phase changed from {prev_state.phase} to {curr_state.phase}")

        elapsed_ms = self._elapsed_since_last_call_ms(curr_state.timestamp)
        if self._last_llm_call_timestamp is not None and elapsed_ms >= self.max_interval_ms:
            reasons.append(f"max interval reached ({self.max_interval_ms / 1000.0:.1f}s)")

        if not reasons:
            self._last_reasons = []
            return False, []

        # Force trigger when max interval is reached, regardless of min interval gate.
        max_interval_reason = any(reason.startswith("max interval reached") for reason in reasons)
        if not max_interval_reason and elapsed_ms < self.min_interval_ms:
            self._last_reasons = []
            return False, []

        unique_reasons = list(dict.fromkeys(reasons))
        self._last_reasons = unique_reasons
        return True, unique_reasons

    def get_priority(self, reasons: list[str]) -> str:
        """Map trigger reasons to `critical`, `high`, or `normal` urgency."""
        joined = " | ".join(reasons).lower()

        if (
            "ground aoe appeared near player" in joined
            or "hp critical" in joined
            or "tank buster" in joined
        ):
            return "critical"

        if (
            "started casting" in joined
            or "came off cooldown" in joined
            or "proc activated" in joined
            or "phase changed" in joined
        ):
            return "high"

        return "normal"

    def mark_llm_call(self, timestamp: float | None = None) -> None:
        """Record when the most recent LLM call occurred."""
        if timestamp is None:
            self._last_llm_call_timestamp = time.time()
        else:
            self._last_llm_call_timestamp = float(timestamp)

    @property
    def last_reasons(self) -> list[str]:
        """Latest trigger reasons emitted by the detector."""
        return list(self._last_reasons)

    # Backward compatibility for current main loop.
    def has_meaningful_change(self, current: GameState, previous: GameState | None) -> bool:
        """Legacy bool-only API used by the existing scaffold loop."""
        if previous is None:
            elapsed_ms = self._elapsed_since_last_call_ms(current.timestamp)
            should = elapsed_ms >= self.min_interval_ms
            self._last_reasons = ["initial_state"] if should else []
            return should
        should, reasons = self.should_call_llm(previous, current)
        self._last_reasons = reasons
        return should

    def _elapsed_since_last_call_ms(self, current_timestamp: float) -> float:
        if self._last_llm_call_timestamp is None:
            return float("inf")
        return max(0.0, (float(current_timestamp) - self._last_llm_call_timestamp) * 1000.0)

    def _abilities_became_ready(
        self,
        prev_abilities: list[AbilityState],
        curr_abilities: list[AbilityState],
    ) -> list[AbilityState]:
        previous = {(ability.name, ability.hotbar_slot): ability for ability in prev_abilities}
        triggered: list[AbilityState] = []
        for ability in curr_abilities:
            key = (ability.name, ability.hotbar_slot)
            prev = previous.get(key)
            if prev is None:
                continue
            if (not prev.ready) and ability.ready:
                triggered.append(ability)
        return triggered

    def _procs_appeared(
        self,
        prev_abilities: list[AbilityState],
        curr_abilities: list[AbilityState],
    ) -> list[AbilityState]:
        previous = {(ability.name, ability.hotbar_slot): ability for ability in prev_abilities}
        triggered: list[AbilityState] = []
        for ability in curr_abilities:
            key = (ability.name, ability.hotbar_slot)
            prev = previous.get(key)
            if prev is None:
                continue
            if (not prev.is_proc) and ability.is_proc:
                triggered.append(ability)
        return triggered

    def _important_buffs_expired(self, prev_buffs: list[Buff], curr_buffs: list[Buff]) -> list[str]:
        prev_names = {buff.name.lower() for buff in prev_buffs}
        curr_names = {buff.name.lower() for buff in curr_buffs}
        expired = sorted((prev_names & self.important_buffs) - curr_names)
        return expired
