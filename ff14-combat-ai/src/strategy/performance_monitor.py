"""Runtime performance tracking and adaptive behavior tuning."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from src.models.action import Action, ActionType
from src.models.game_state import GameState
from src.strategy.job_loader import JobConfig


class DPSMetrics(BaseModel):
    """Damage-oriented execution metrics."""

    model_config = ConfigDict(extra="forbid")

    gcd_uptime: float = Field(ge=0.0, le=1.0)
    ogcd_usage_on_cooldown_pct: float = Field(ge=0.0, le=1.0)
    dot_uptime: float = Field(ge=0.0, le=1.0)
    ability_usage: dict[str, int] = Field(default_factory=dict)
    ability_usage_vs_expected: dict[str, float] = Field(default_factory=dict)


class SurvivalMetrics(BaseModel):
    """Survival and mitigation quality metrics."""

    model_config = ConfigDict(extra="forbid")

    deaths: int = Field(ge=0)
    avoidable_aoe_hits: int = Field(ge=0)
    low_hp_events: int = Field(ge=0)
    low_hp_duration_sec: float = Field(ge=0.0)
    healer_gcd_heals_needed: int = Field(ge=0)


class ExecutionMetrics(BaseModel):
    """LLM/decision pipeline reliability metrics."""

    model_config = ConfigDict(extra="forbid")

    llm_response_rate: float = Field(ge=0.0, le=1.0)
    parse_error_rate: float = Field(ge=0.0, le=1.0)
    timeout_rate: float = Field(ge=0.0, le=1.0)
    rule_engine_override_rate: float = Field(ge=0.0, le=1.0)
    average_decision_latency_ms: float = Field(ge=0.0)
    llm_calls: int = Field(ge=0)
    decision_count: int = Field(ge=0)


class GCDMetrics(BaseModel):
    """Global cooldown timing quality metrics."""

    model_config = ConfigDict(extra="forbid")

    ideal_interval_sec: float = Field(gt=0.0)
    avg_interval_sec: float = Field(ge=0.0)
    intervals_tracked: int = Field(ge=0)
    clips: int = Field(ge=0)
    gaps: int = Field(ge=0)
    clip_rate: float = Field(ge=0.0, le=1.0)
    gap_rate: float = Field(ge=0.0, le=1.0)
    gcd_actions_per_min: float = Field(ge=0.0)


class PerformanceReport(BaseModel):
    """Top-level performance snapshot for control/adaptation loops."""

    model_config = ConfigDict(extra="forbid")

    job_name: str
    elapsed_fight_time_sec: float = Field(ge=0.0)
    dps: DPSMetrics
    survival: SurvivalMetrics
    execution: ExecutionMetrics
    gcd: GCDMetrics


@dataclass
class _DecisionClassification:
    llm_call: bool
    llm_valid: bool
    parse_error: bool
    timeout: bool
    rule_override: bool


class PerformanceMonitor:
    """Track combat execution quality and expose optimization suggestions."""

    def __init__(self, job_config: JobConfig):
        """Initialize with job-specific performance targets."""
        self.job_config = job_config
        self.job_name = job_config.job_name
        self.gcd_base = float(job_config.gcd_base)
        self.abilities = {name.lower(): meta for name, meta in job_config.abilities.items()}
        self.gcd_abilities = {name.lower() for name in job_config.gcd_abilities}
        self.ogcd_abilities = {name.lower() for name in job_config.ogcd_abilities}
        self.important_debuffs = {name.lower() for name in job_config.important_debuffs}
        self.dot_ability = str(job_config.dot_ability or "").strip().lower()
        self.role = job_config.role
        self.opener = [name.lower() for name in job_config.opener]

        self.targets = {
            "gcd_uptime": 0.95,
            "ogcd_usage": 0.85,
            "dot_uptime": 0.95,
        }

        self.start_timestamp: float | None = None
        self.last_timestamp: float | None = None
        self.total_observed_time = 0.0
        self.target_present_time = 0.0
        self.dot_active_time = 0.0

        self.total_decisions = 0
        self.ability_usage: Counter[str] = Counter()
        self.gcd_press_count = 0
        self.ogcd_press_count = 0
        self.gcd_intervals: list[float] = []
        self.last_gcd_timestamp: float | None = None
        self.gcd_clips = 0
        self.gcd_gaps = 0

        self.last_ability_use_ts: dict[str, float] = {}
        self.ogcd_reuse_count = 0
        self.ogcd_reuse_on_time = 0
        self.ogcd_drift_by_ability: dict[str, list[float]] = defaultdict(list)

        self.deaths = 0
        self.avoidable_aoe_hits = 0
        self.low_hp_events = 0
        self.low_hp_duration = 0.0
        self._low_hp_active = False
        self.healer_gcd_heals_needed = 0

        self.llm_calls = 0
        self.llm_valid = 0
        self.parse_errors = 0
        self.timeouts = 0
        self.rule_overrides = 0
        self.decision_latencies_ms: list[float] = []
        self.polyglot_overcap_events = 0

        self._gcd_heal_abilities = self._build_gcd_heal_ability_set()

    def update(self, state: GameState, action: Action, prev_state: GameState):
        """Update all performance counters after each executed action."""
        timestamp = float(state.timestamp)
        self.total_decisions += 1

        if self.start_timestamp is None:
            self.start_timestamp = float(prev_state.timestamp)
        if self.last_timestamp is None:
            self.last_timestamp = float(prev_state.timestamp)

        dt = max(0.0, timestamp - float(self.last_timestamp))
        self.total_observed_time += dt
        self.last_timestamp = timestamp

        if prev_state.target is not None:
            self.target_present_time += dt
            if self._target_has_dot(prev_state):
                self.dot_active_time += dt

        was_low = self._low_hp_active
        now_low = state.player.hp_pct < 0.2
        if now_low and not was_low:
            self.low_hp_events += 1
            self._low_hp_active = True
        elif not now_low and was_low:
            self._low_hp_active = False
        if was_low:
            self.low_hp_duration += dt

        if prev_state.player.hp_pct > 0.0 and state.player.hp_pct <= 0.0:
            self.deaths += 1
            self._low_hp_active = False

        hp_drop = max(0.0, prev_state.player.hp_pct - state.player.hp_pct)
        prev_aoe_threat = any(aoe.threatens_player for aoe in prev_state.ground_aoes)
        if prev_aoe_threat and hp_drop >= 0.05 and action.type not in {ActionType.DODGE, ActionType.MOVE}:
            self.avoidable_aoe_hits += 1

        classification = self._classify_decision(action)
        if classification.rule_override:
            self.rule_overrides += 1
        if classification.llm_call:
            self.llm_calls += 1
            if classification.llm_valid:
                self.llm_valid += 1
        if classification.parse_error:
            self.parse_errors += 1
        if classification.timeout:
            self.timeouts += 1

        latency = self._extract_decision_latency_ms(state)
        if latency is not None:
            self.decision_latencies_ms.append(latency)

        if action.type == ActionType.ABILITY and action.ability_name:
            ability_name = action.ability_name.strip().lower()
            self.ability_usage[ability_name] += 1
            ability_kind = self._ability_kind(ability_name)

            if ability_kind == "gcd":
                self._track_gcd(timestamp)
                if self.role == "healer" and ability_name in self._gcd_heal_abilities:
                    self.healer_gcd_heals_needed += 1
            elif ability_kind == "ogcd":
                self._track_ogcd(ability_name, timestamp)

        if state.job_gauge and isinstance(state.job_gauge.raw_values, dict):
            polyglot = state.job_gauge.raw_values.get("polyglot_stacks")
            if isinstance(polyglot, (int, float)) and polyglot >= 2:
                self.polyglot_overcap_events += 1

    def get_report(self) -> PerformanceReport:
        """Generate current performance summary."""
        elapsed = self._elapsed_time()
        gcd_uptime = 0.0
        if elapsed > 0:
            gcd_uptime = min(1.0, (self.gcd_press_count * self.gcd_base) / elapsed)

        ogcd_usage = 1.0 if self.ogcd_reuse_count == 0 else self.ogcd_reuse_on_time / self.ogcd_reuse_count

        if self.target_present_time <= 0:
            dot_uptime = 1.0
        else:
            dot_uptime = min(1.0, self.dot_active_time / self.target_present_time)

        intervals = len(self.gcd_intervals)
        avg_interval = mean(self.gcd_intervals) if self.gcd_intervals else 0.0
        clip_rate = 0.0 if intervals == 0 else self.gcd_clips / intervals
        gap_rate = 0.0 if intervals == 0 else self.gcd_gaps / intervals
        gcd_apm = 0.0 if elapsed <= 0 else self.gcd_press_count / (elapsed / 60.0)

        llm_rate = 1.0 if self.llm_calls == 0 else self.llm_valid / self.llm_calls
        parse_rate = 0.0 if self.llm_calls == 0 else self.parse_errors / self.llm_calls
        timeout_rate = 0.0 if self.llm_calls == 0 else self.timeouts / self.llm_calls
        rule_rate = 0.0 if self.total_decisions == 0 else self.rule_overrides / self.total_decisions
        avg_latency = mean(self.decision_latencies_ms) if self.decision_latencies_ms else 0.0

        return PerformanceReport(
            job_name=self.job_name,
            elapsed_fight_time_sec=elapsed,
            dps=DPSMetrics(
                gcd_uptime=gcd_uptime,
                ogcd_usage_on_cooldown_pct=ogcd_usage,
                dot_uptime=dot_uptime,
                ability_usage=dict(self.ability_usage),
                ability_usage_vs_expected=self._ability_usage_vs_expected(),
            ),
            survival=SurvivalMetrics(
                deaths=self.deaths,
                avoidable_aoe_hits=self.avoidable_aoe_hits,
                low_hp_events=self.low_hp_events,
                low_hp_duration_sec=self.low_hp_duration,
                healer_gcd_heals_needed=self.healer_gcd_heals_needed,
            ),
            execution=ExecutionMetrics(
                llm_response_rate=llm_rate,
                parse_error_rate=parse_rate,
                timeout_rate=timeout_rate,
                rule_engine_override_rate=rule_rate,
                average_decision_latency_ms=avg_latency,
                llm_calls=self.llm_calls,
                decision_count=self.total_decisions,
            ),
            gcd=GCDMetrics(
                ideal_interval_sec=self.gcd_base,
                avg_interval_sec=avg_interval,
                intervals_tracked=intervals,
                clips=self.gcd_clips,
                gaps=self.gcd_gaps,
                clip_rate=clip_rate,
                gap_rate=gap_rate,
                gcd_actions_per_min=gcd_apm,
            ),
        )

    def get_suggestions(self) -> list[str]:
        """Generate prioritized coaching suggestions from current metrics."""
        report = self.get_report()
        suggestions: list[str] = []

        if report.dps.gcd_uptime < self.targets["gcd_uptime"]:
            suggestions.append(
                f"GCD uptime is {report.dps.gcd_uptime * 100:.1f}% - too many gaps during movement. Use more instants."
            )
        if report.dps.ogcd_usage_on_cooldown_pct < self.targets["ogcd_usage"]:
            suggestions.append(
                f"oGCD usage is {report.dps.ogcd_usage_on_cooldown_pct * 100:.1f}% - weave oGCDs closer to cooldown."
            )
        if report.dps.dot_uptime < self.targets["dot_uptime"]:
            suggestions.append(
                f"DoT uptime is {report.dps.dot_uptime * 100:.1f}% - refresh target DoT earlier."
            )

        if self.polyglot_overcap_events > 0:
            suggestions.append("Polyglot appears to overcap - use Xenoglossy/Foul more aggressively.")

        if report.survival.avoidable_aoe_hits > 0:
            suggestions.append(
                f"Taking avoidable damage {report.survival.avoidable_aoe_hits}x - dodge earlier."
            )
        if report.survival.low_hp_events > 0:
            suggestions.append(
                f"HP dipped below 20% {report.survival.low_hp_events} times "
                f"({report.survival.low_hp_duration_sec:.1f}s total)."
            )
        if report.survival.deaths > 0:
            suggestions.append(f"Deaths recorded: {report.survival.deaths} - prioritize mitigation and movement.")

        if report.execution.timeout_rate > 0.10:
            suggestions.append(
                f"LLM timeout rate is {report.execution.timeout_rate * 100:.1f}% - switch to shorter prompts."
            )
        if report.execution.parse_error_rate > 0.05:
            suggestions.append(
                f"Parse error rate is {report.execution.parse_error_rate * 100:.1f}% - enforce grammar-constrained output."
            )

        worst_ogcd = self._worst_ogcd_drift()
        if worst_ogcd is not None:
            name, drift = worst_ogcd
            suggestions.append(f"oGCD drift: {name} used {drift:.1f}s late on average.")

        if report.gcd.clips > 0:
            suggestions.append(
                f"GCD clips detected ({report.gcd.clips}); add a small delay before next GCD input."
            )

        return suggestions

    def _elapsed_time(self) -> float:
        if self.start_timestamp is None or self.last_timestamp is None:
            return max(self.total_observed_time, 0.0)
        return max(self.total_observed_time, self.last_timestamp - self.start_timestamp)

    def _ability_kind(self, ability_name: str) -> str:
        if ability_name in self.gcd_abilities:
            return "gcd"
        if ability_name in self.ogcd_abilities:
            return "ogcd"
        meta = self.abilities.get(ability_name, {})
        return str(meta.get("type", "")).strip().lower()

    def _track_gcd(self, timestamp: float) -> None:
        if self.last_gcd_timestamp is not None:
            interval = max(0.0, timestamp - self.last_gcd_timestamp)
            if interval > 0.0:
                self.gcd_intervals.append(interval)
                if interval < 2.3:
                    self.gcd_clips += 1
                elif interval > 2.7:
                    self.gcd_gaps += 1
        self.last_gcd_timestamp = timestamp
        self.gcd_press_count += 1

    def _track_ogcd(self, ability_name: str, timestamp: float) -> None:
        self.ogcd_press_count += 1
        previous = self.last_ability_use_ts.get(ability_name)
        if previous is not None:
            self.ogcd_reuse_count += 1
            recast = self._ability_recast(ability_name)
            drift = max(0.0, (timestamp - previous) - recast)
            self.ogcd_drift_by_ability[ability_name].append(drift)
            if drift <= 2.0:
                self.ogcd_reuse_on_time += 1
        self.last_ability_use_ts[ability_name] = timestamp

    def _ability_recast(self, ability_name: str) -> float:
        meta = self.abilities.get(ability_name, {})
        recast = meta.get("recast")
        try:
            value = float(recast)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
        return 30.0

    def _classify_decision(self, action: Action) -> _DecisionClassification:
        reason = action.reason.strip().lower()
        is_parse_error = "parse_error" in reason
        is_timeout = "llm_timeout" in reason or "timeout" in reason

        is_rule = (
            reason.startswith("job_rule:")
            or reason.startswith("survival_")
            or reason.startswith("ground_aoe")
            or reason.startswith("interrupt:")
            or reason.startswith("fallback_")
            or reason.startswith("rule")
        )

        if is_parse_error or is_timeout:
            return _DecisionClassification(
                llm_call=True,
                llm_valid=False,
                parse_error=is_parse_error,
                timeout=is_timeout,
                rule_override=is_rule,
            )

        llm_like_reason = "llm" in reason
        llm_call = llm_like_reason or not is_rule
        llm_valid = llm_call and not reason.startswith("invalid_action")
        return _DecisionClassification(
            llm_call=llm_call,
            llm_valid=llm_valid,
            parse_error=False,
            timeout=False,
            rule_override=is_rule,
        )

    @staticmethod
    def _extract_decision_latency_ms(state: GameState) -> float | None:
        if state.job_gauge is None or not isinstance(state.job_gauge.raw_values, dict):
            return None
        payload = state.job_gauge.raw_values
        for key in ("decision_latency_ms", "llm_latency_ms", "latency_ms"):
            value = payload.get(key)
            if isinstance(value, (int, float)) and value >= 0:
                return float(value)
        return None

    def _target_has_dot(self, state: GameState) -> bool:
        if state.target is None:
            return False
        target_debuffs = [buff.name.strip().lower() for buff in state.target.debuffs]
        if not target_debuffs:
            return False
        if self.important_debuffs and any(name in self.important_debuffs for name in target_debuffs):
            return True
        if self.dot_ability:
            return any(self.dot_ability in name or name in self.dot_ability for name in target_debuffs)
        return False

    def _ability_usage_vs_expected(self) -> dict[str, float]:
        if not self.opener:
            return {}
        expected = Counter(self.opener)
        expected_total = len(self.opener)
        actual_total = sum(self.ability_usage.values())
        if expected_total == 0 or actual_total == 0:
            return {}

        delta: dict[str, float] = {}
        for ability in sorted(set(expected) | set(self.ability_usage)):
            expected_ratio = expected[ability] / expected_total
            actual_ratio = self.ability_usage[ability] / actual_total
            delta[ability] = actual_ratio - expected_ratio
        return delta

    def _worst_ogcd_drift(self) -> tuple[str, float] | None:
        candidates: list[tuple[str, float]] = []
        for ability, drifts in self.ogcd_drift_by_ability.items():
            if drifts:
                candidates.append((ability, mean(drifts)))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[1], reverse=True)
        worst = candidates[0]
        if worst[1] <= 2.0:
            return None
        return worst

    def _build_gcd_heal_ability_set(self) -> set[str]:
        heal_words = ("cure", "medica", "benefic", "helios", "adlo", "physick", "diagnosis", "prognosis")
        results: set[str] = set()
        for ability_name in self.gcd_abilities:
            meta = self.abilities.get(ability_name, {})
            desc = str(meta.get("description", "")).lower()
            if any(word in ability_name for word in heal_words) or any(word in desc for word in heal_words):
                results.add(ability_name)
        return results


class AdaptiveSystem:
    """Apply online tuning based on current performance report."""

    def __init__(self, monitor: PerformanceMonitor, config: dict):
        """Uses performance data to tune behavior in real-time."""
        self.monitor = monitor
        self.config = config

    def adapt(self):
        """Perform adaptive parameter updates based on current report."""
        report = self.monitor.get_report()
        changes: list[str] = []

        llm_cfg = self.config.setdefault("llm", {})
        strategy_cfg = self.config.setdefault("strategy", {})
        executor_cfg = self.config.setdefault("executor", {})

        if report.dps.gcd_uptime < 0.90:
            current_tokens = int(llm_cfg.get("max_tokens", 150))
            llm_cfg["max_tokens"] = max(50, int(current_tokens * 0.8))
            strategy_cfg["urgency_bias"] = "high"
            changes.append("reduced llm max_tokens; increased urgency")

        if report.survival.avoidable_aoe_hits >= 2:
            threshold = float(strategy_cfg.get("aoe_dodge_threshold_sec", 1.5))
            strategy_cfg["aoe_dodge_threshold_sec"] = max(0.5, threshold - 0.2)
            changes.append("lowered AoE dodge threshold")

        if report.execution.timeout_rate > 0.15:
            current_tokens = int(llm_cfg.get("max_tokens", 150))
            llm_cfg["max_tokens"] = max(50, int(current_tokens * 0.85))
            strategy_cfg["prompt_mode"] = "short"
            changes.append("enabled shorter prompts due to timeout rate")

        if report.execution.parse_error_rate > 0.05:
            llm_cfg["use_grammar"] = True
            changes.append("enabled grammar mode due to parse errors")

        if report.gcd.clips >= 3 and report.gcd.clip_rate > 0.15:
            executor_cfg["gcd_delay_ms"] = int(executor_cfg.get("gcd_delay_ms", 0)) + 50
            changes.append("added 50ms gcd delay to reduce clipping")

        if report.execution.rule_engine_override_rate > 0.60 and report.execution.decision_count >= 20:
            thresholds = strategy_cfg.setdefault("state_change_thresholds", {})
            hp_delta = float(thresholds.get("hp_delta", 0.05))
            mp_delta = float(thresholds.get("mp_delta", 0.10))
            thresholds["hp_delta"] = max(0.01, hp_delta * 0.9)
            thresholds["mp_delta"] = max(0.02, mp_delta * 0.9)
            interval_ms = int(strategy_cfg.get("llm_call_interval_ms", 500))
            strategy_cfg["llm_call_interval_ms"] = max(100, interval_ms - 50)
            changes.append("retuned state-change thresholds to reduce rule-only flow")

        return changes

    def should_adjust_difficulty(self) -> str:
        """Classify prompt complexity recommendation."""
        report = self.monitor.get_report()
        if (
            report.execution.timeout_rate > 0.15
            or report.execution.parse_error_rate > 0.10
            or report.execution.llm_response_rate < 0.80
        ):
            return "simplify"
        if (
            report.execution.llm_response_rate > 0.97
            and report.execution.average_decision_latency_ms < 400
            and report.execution.timeout_rate < 0.03
            and report.execution.parse_error_rate < 0.02
        ):
            return "increase"
        return "maintain"
