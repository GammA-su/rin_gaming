"""Prompt assembly for FF14 combat decisioning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.models.action import Action
from src.models.game_state import GameState
from src.strategy.timeline import FightTimeline


class PromptBuilder:
    """Build system/user prompts from job rules, fight data, and live state."""

    def __init__(self, job_config_path: str | Path | dict[str, Any], fight_config_path: str | Path | None = None) -> None:
        """Load job config and optional fight timeline config."""
        self.job_config = self._load_config(job_config_path)
        self.fight_config = self._load_config(fight_config_path) if fight_config_path else {}
        self.fight_timeline: FightTimeline | None = None
        if fight_config_path:
            try:
                self.fight_timeline = FightTimeline(fight_config_path)
            except Exception:
                self.fight_timeline = None
        self.available_actions = [
            "ability",
            "dodge",
            "move",
            "target",
            "wait",
        ]

    def build_system_prompt(self) -> str:
        """Build the persistent system prompt with role/rules/output contract."""
        job_name = str(self.job_config.get("job_name", "Unknown Job"))
        role = str(self.job_config.get("role", "unknown_role"))
        rotation_priority = str(self.job_config.get("rotation_priority", "")).strip()
        gcd_abilities = ", ".join(self.job_config.get("gcd_abilities", []))
        ogcd_abilities = ", ".join(self.job_config.get("ogcd_abilities", []))
        priority_rules = self.job_config.get("priority_rules", [])

        lines = [
            f"You are an FF14 combat advisor for {job_name}.",
            f"Role: {role}.",
            "",
            "Rotation priority:",
            rotation_priority if rotation_priority else "- (not configured)",
            "",
            "Priority override rules:",
        ]
        if isinstance(priority_rules, list) and priority_rules:
            for rule in priority_rules:
                condition = rule.get("condition", "unknown_condition")
                action = rule.get("action", "unknown_action")
                override = bool(rule.get("override", False))
                lines.append(f"- if {condition} -> {action} (override={override})")
        else:
            lines.append("- none")

        lines.extend(
            [
                "",
                f"Available GCD abilities: [{gcd_abilities}]",
                f"Available oGCD abilities: [{ogcd_abilities}]",
                f"Available actions: {', '.join(self.available_actions)}",
                "",
                "Respond only with JSON fields:",
                '{"action": "...", "ability_name": string|null, "direction": string|null, "target_index": number|null, "reason": string}',
            ]
        )

        timeline_block = self._build_timeline_block()
        if timeline_block:
            lines.extend(["", timeline_block])

        return "\n".join(lines).strip()

    def build_user_prompt(
        self,
        state: GameState,
        trigger_reasons: list[str],
        priority: str,
        recent_actions: list[Action],
    ) -> str:
        """Build detailed user message with trigger context and compact state."""
        reasons = trigger_reasons if trigger_reasons else ["no explicit trigger"]
        reasons_text = "; ".join(reasons)
        recent_summary = self._format_recent_actions(recent_actions[-3:])
        upcoming = self._format_upcoming_mechanics(state.fight_time_sec)
        party_line = self._format_party_status(state)
        emergency = self._party_emergency(state)

        prompt = (
            f"TRIGGER: {reasons_text}\n"
            f"PRIORITY: {priority}\n"
            f"PARTY: {party_line}\n"
            f"STATE_SUMMARY: {state.summary()}\n"
            f"STATE_JSON: {state.to_compact_json()}\n"
            f"RECENT: {recent_summary}\n"
            "REQUEST: What should I do next? Respond with JSON."
        )
        if emergency:
            prompt = prompt.replace("STATE_SUMMARY:", f"PARTY_EMERGENCY: {emergency}\nSTATE_SUMMARY:")
        if upcoming:
            emergency_line = f"PARTY_EMERGENCY: {emergency}\n" if emergency else ""
            prompt = (
                f"TRIGGER: {reasons_text}\n"
                f"PRIORITY: {priority}\n"
                f"UPCOMING: {upcoming}\n"
                f"PARTY: {party_line}\n"
                f"{emergency_line}"
                f"STATE_SUMMARY: {state.summary()}\n"
                f"STATE_JSON: {state.to_compact_json()}\n"
                f"RECENT: {recent_summary}\n"
                "REQUEST: What should I do next? Respond with JSON."
            )
        return prompt

    def build_prompt_minimal(self, state: GameState, trigger_reasons: list[str]) -> str:
        """Build a minimal prompt for critical-path immediate action decisions."""
        reasons = trigger_reasons if trigger_reasons else ["urgent update"]
        threat = reasons[0]
        ready_abilities = [ability.name for ability in state.player.abilities if ability.ready][:6]
        aoe_threat = any(aoe.threatens_player for aoe in state.ground_aoes)
        available = ", ".join(ready_abilities) if ready_abilities else "none"
        return (
            f"CRITICAL. {threat}. "
            f"AoE_threat={aoe_threat}. "
            f"HP={state.player.hp_pct:.2f}, MP={state.player.mp_pct:.2f}. "
            f"Ready abilities: [{available}]. "
            "Return immediate JSON action only."
        )

    # Backward-compatible helper used by current main loop.
    def build(self, game_state: GameState) -> str:
        """Build default high-priority user prompt for legacy callsites."""
        return self.build_user_prompt(
            state=game_state,
            trigger_reasons=[],
            priority="high",
            recent_actions=[],
        )

    def _build_timeline_block(self) -> str:
        fight_name = self.fight_config.get("fight_name")
        if not fight_name:
            return ""

        rows = [f"Fight timeline: {fight_name}"]
        timeline = self.fight_config.get("timeline", [])
        if isinstance(timeline, list) and timeline:
            for entry in timeline:
                if not isinstance(entry, dict):
                    continue
                sec = entry.get("time", "?")
                mechanic = entry.get("mechanic", entry.get("name", "unknown"))
                mtype = entry.get("type", "unknown")
                note = entry.get("note", entry.get("description", ""))
                rows.append(f"- t={sec}s {mechanic} ({mtype}) {note}".strip())
            return "\n".join(rows)

        phases = self.fight_config.get("phases", [])
        if not isinstance(phases, list) or not phases:
            return ""
        for phase in phases:
            if not isinstance(phase, dict):
                continue
            phase_num = phase.get("phase", "?")
            start_time = phase.get("start_time", "?")
            end_time = phase.get("end_time", "?")
            mechanics = phase.get("mechanics", [])
            if not isinstance(mechanics, list) or not mechanics:
                rows.append(f"- phase {phase_num}: {start_time}s to {end_time}s (no mechanics listed)")
                continue
            preview: list[str] = []
            for mechanic in sorted(
                [m for m in mechanics if isinstance(m, dict)],
                key=lambda item: float(item.get("time", 0.0)),
            )[:3]:
                preview.append(f"{mechanic.get('name', 'unknown')}@{mechanic.get('time', '?')}s")
            rows.append(
                f"- phase {phase_num}: {start_time}s to {end_time}s, key mechanics: {', '.join(preview)}"
            )
        return "\n".join(rows)

    def _format_upcoming_mechanics(self, fight_time_sec: float) -> str:
        if self.fight_timeline is None:
            return ""
        upcoming = self.fight_timeline.get_upcoming(fight_time_sec=fight_time_sec, lookahead_sec=15)
        if not upcoming:
            return "none in next 15s"
        lines: list[str] = []
        for mechanic in upcoming[:3]:
            delta = max(0.0, mechanic.time - float(fight_time_sec))
            desc = mechanic.description.strip() if mechanic.description else ""
            if desc:
                lines.append(
                    f"in {delta:.0f}s: {mechanic.name} ({mechanic.type}) - {desc}"
                )
            else:
                lines.append(f"in {delta:.0f}s: {mechanic.name} ({mechanic.type})")
        return " | ".join(lines)

    @staticmethod
    def _format_recent_actions(recent_actions: list[Action]) -> str:
        if not recent_actions:
            return "[]"
        encoded: list[dict[str, Any]] = []
        for action in recent_actions:
            encoded.append(
                {
                    "type": action.type.value,
                    "ability_name": action.ability_name,
                    "direction": action.direction,
                    "target_index": action.target_index,
                    "reason": action.reason,
                }
            )
        return json.dumps(encoded, ensure_ascii=True, separators=(",", ":"))

    @staticmethod
    def _party_emergency(state: GameState) -> str | None:
        if state.job_gauge is None or not isinstance(state.job_gauge.raw_values, dict):
            return None
        value = state.job_gauge.raw_values.get("party_emergency")
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @staticmethod
    def _format_party_status(state: GameState) -> str:
        if not state.party:
            return "none"

        counters = {"tank": 0, "healer": 0, "dps": 0}
        parts: list[str] = []
        for member in state.party:
            role = member.role
            counters[role] = counters.get(role, 0) + 1
            if role == "tank":
                prefix = "T"
            elif role == "healer":
                prefix = "H"
            else:
                prefix = "D"
            label = f"{prefix}{counters[role]}"
            if member.is_dead:
                parts.append(f"{label} DEAD")
            else:
                parts.append(f"{label} {int(round(member.hp_pct * 100))}%")
        return " ".join(parts)

    @staticmethod
    def _load_config(source: str | Path | dict[str, Any] | None) -> dict[str, Any]:
        if source is None:
            return {}
        if isinstance(source, dict):
            return dict(source)

        path = Path(source)
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return dict(data) if isinstance(data, dict) else {}
