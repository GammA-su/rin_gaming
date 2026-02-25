"""Healer-specific triage planning for group-content encounters."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.models.game_state import GameState, PartyMember
from src.strategy.job_loader import JobConfig


class HealingPlan(BaseModel):
    """Structured healer decision hint for the current frame."""

    model_config = ConfigDict(extra="forbid")

    urgency: Literal["critical", "high", "normal"]
    priority_targets: list[int] = Field(default_factory=list)
    recommended_ability: str | None = None
    can_dps: bool
    reason: str


class HealerTriage:
    """Evaluate party state and produce a healer action plan."""

    def __init__(self, job_config: JobConfig):
        """Healer-specific decision support."""
        self.job_config = job_config
        self.healer_filler = str(job_config.healer_filler or "glare_iii").strip().lower()

        self.ogcd_heals = self._select_heal_abilities(kind="ogcd")
        self.gcd_heals = self._select_heal_abilities(kind="gcd")
        self.pre_shield_abilities = self._select_pre_shield_abilities()

    def assess(self, state: GameState) -> HealingPlan:
        """Assess party urgency and recommend healing vs DPS action."""
        scored = self._score_party_members(state.party)
        priority_targets = [idx for idx, _score in scored]

        raidwide_incoming = self._raidwide_soon(state)
        critical = any(score >= 90 for _idx, score in scored)
        high = any(score >= 60 for _idx, score in scored) or raidwide_incoming

        if critical:
            urgency: Literal["critical", "high", "normal"] = "critical"
        elif high:
            urgency = "high"
        else:
            urgency = "normal"

        ready_abilities = {
            ability.name.strip().lower()
            for ability in state.player.abilities
            if ability.ready
        }

        if raidwide_incoming:
            for ability in self.pre_shield_abilities:
                if ability in ready_abilities:
                    shield_urgency: Literal["critical", "high", "normal"] = (
                        "critical" if urgency == "critical" else "high"
                    )
                    return HealingPlan(
                        urgency=shield_urgency,
                        priority_targets=priority_targets,
                        recommended_ability=ability,
                        can_dps=False,
                        reason="raidwide incoming soon, pre-shield recommended",
                    )

        for ability in self.ogcd_heals:
            if ability in ready_abilities and urgency in {"critical", "high"}:
                return HealingPlan(
                    urgency=urgency,
                    priority_targets=priority_targets,
                    recommended_ability=ability,
                    can_dps=False,
                    reason="urgent healing with oGCD availability",
                )

        for ability in self.gcd_heals:
            if ability in ready_abilities and urgency in {"critical", "high"}:
                return HealingPlan(
                    urgency=urgency,
                    priority_targets=priority_targets,
                    recommended_ability=ability,
                    can_dps=False,
                    reason="urgent healing with GCD heal",
                )

        if urgency == "normal":
            filler = self.healer_filler if self.healer_filler in ready_abilities else None
            return HealingPlan(
                urgency="normal",
                priority_targets=priority_targets,
                recommended_ability=filler,
                can_dps=True,
                reason="party stable, continue DPS",
            )

        return HealingPlan(
            urgency=urgency,
            priority_targets=priority_targets,
            recommended_ability=None,
            can_dps=False,
            reason="healing pressure present but no heal ability ready",
        )

    def _select_heal_abilities(self, kind: str) -> list[str]:
        assert kind in {"gcd", "ogcd"}
        ability_names = (
            [name.lower() for name in self.job_config.ogcd_abilities]
            if kind == "ogcd"
            else [name.lower() for name in self.job_config.gcd_abilities]
        )
        heal_keywords = (
            "cure",
            "medica",
            "benefic",
            "helios",
            "solace",
            "rapture",
            "tetra",
            "benediction",
            "regen",
            "shield",
            "liturgy",
            "assize",
            "adlo",
            "prognosis",
            "diagnosis",
            "heal",
        )
        results: list[str] = []
        for ability in ability_names:
            meta = self.job_config.abilities.get(ability, {})
            desc = str(meta.get("description", "")).lower()
            if any(token in ability for token in heal_keywords) or any(token in desc for token in heal_keywords):
                results.append(ability)
        return results

    def _select_pre_shield_abilities(self) -> list[str]:
        configured = self.job_config.model_dump(mode="python").get("pre_shield_abilities")
        if isinstance(configured, list):
            names = [str(name).strip().lower() for name in configured if str(name).strip()]
            return names
        defaults = ["temperance", "liturgy_of_the_bell", "divine_benison"]
        return [name for name in defaults if name in self.job_config.abilities]

    @staticmethod
    def _score_party_members(party: list[PartyMember]) -> list[tuple[int, int]]:
        scored: list[tuple[int, int]] = []
        for idx, member in enumerate(party):
            score = 0
            if member.is_dead:
                score += 100
            if member.hp_pct < 0.2:
                score += 90
            elif member.hp_pct < 0.35:
                score += 70
            elif member.hp_pct < 0.5:
                score += 60
            elif member.hp_pct < 0.7:
                score += 25

            if member.role == "tank":
                score += 10
            if any(buff.name.strip().lower() == "doom" for buff in member.debuffs):
                score += 80
            if score > 0:
                scored.append((idx, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    @staticmethod
    def _raidwide_soon(state: GameState) -> bool:
        if state.job_gauge is None or not isinstance(state.job_gauge.raw_values, dict):
            return False
        timeline = state.job_gauge.raw_values.get("timeline_upcoming")
        if not isinstance(timeline, list):
            return False
        for entry in timeline:
            if not isinstance(entry, dict):
                continue
            mechanic_type = str(entry.get("type", "")).strip().lower()
            if mechanic_type != "raidwide":
                continue
            in_sec = entry.get("in_sec", entry.get("time_to", None))
            if in_sec is None:
                return True
            try:
                if float(in_sec) <= 6.0:
                    return True
            except (TypeError, ValueError):
                return True
        return False
