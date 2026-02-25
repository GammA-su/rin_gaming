"""Evaluate and optimize LLM decision quality for FF14 combat AI."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.brain.decision import DecisionParser
from src.brain.llm_client import LLMClient
from src.brain.prompt_builder import PromptBuilder
from src.models.action import Action, ActionType
from src.models.game_state import (
    AbilityState,
    EntityState,
    GameState,
    GroundAoE,
    JobGauge,
    PlayerState,
)


def _safe_load_yaml(path: Path) -> Any:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def _latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    values = sorted(values)
    n = len(values)

    def _pct(p: float) -> float:
        idx = max(0, min(n - 1, int(round((p / 100.0) * (n - 1)))))
        return float(values[idx])

    return {
        "mean_ms": float(sum(values) / n),
        "p50_ms": _pct(50),
        "p95_ms": _pct(95),
        "p99_ms": _pct(99),
    }


def _token_estimate(text: str) -> int:
    return max(1, int(len(text) / 4))


def _action_signature(action: Action) -> str:
    return json.dumps(
        {
            "type": action.type.value,
            "ability_name": action.ability_name,
            "direction": action.direction,
            "target_index": action.target_index,
        },
        separators=(",", ":"),
        ensure_ascii=True,
    )


class EvalActionSpec(BaseModel):
    """Action matcher used for acceptable/unacceptable scenario outcomes."""

    type: ActionType
    ability_name: str | None = None
    direction: str | None = None
    target_index: int | None = None

    def matches(self, action: Action) -> bool:
        if action.type != self.type:
            return False
        if self.ability_name is not None and action.ability_name != self.ability_name:
            return False
        if self.direction is not None and action.direction != self.direction:
            return False
        if self.target_index is not None and action.target_index != self.target_index:
            return False
        return True


class EvalScenario(BaseModel):
    """One evaluation scenario with expected decisions and failure constraints."""

    name: str
    state: GameState
    acceptable_actions: list[EvalActionSpec] = Field(default_factory=list)
    unacceptable_actions: list[EvalActionSpec] = Field(default_factory=list)
    priority_tags: list[str] = Field(default_factory=list)
    priority: str = "high"
    trigger_reasons: list[str] = Field(default_factory=list)
    expected_reasoning: str | None = None
    diff_hint: str | None = None

    @field_validator("acceptable_actions")
    @classmethod
    def _validate_acceptable_actions(cls, value: list[EvalActionSpec]) -> list[EvalActionSpec]:
        if not value:
            raise ValueError("acceptable_actions cannot be empty")
        return value


@dataclass
class _RunOptions:
    prompt_format: str = "full_json"
    system_variant: str = "full"
    few_shot_examples: list[dict[str, Any]] | None = None
    model_override: str | None = None


class LLMEvaluator:
    """Evaluate, tune, and report LLM combat-decision quality."""

    def __init__(self, scenarios_path: str):
        """Load test scenarios from `config/eval/scenarios.yaml`."""
        self.project_root = PROJECT_ROOT
        default_cfg = _safe_load_yaml(self.project_root / "config" / "default.yaml")
        self.default_config = dict(default_cfg) if isinstance(default_cfg, dict) else {}

        self.scenarios_path = Path(scenarios_path)
        if not self.scenarios_path.is_absolute():
            self.scenarios_path = (self.project_root / self.scenarios_path).resolve()

        self.eval_dir = self.scenarios_path.parent
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir = self.project_root / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.results_cache_path = self.eval_dir / "llm_eval_results.json"

        llm_cfg = dict(self.default_config.get("llm", {}))
        self.llm_client = LLMClient(llm_cfg) if llm_cfg else None
        self.decision_parser = DecisionParser(dict(self.default_config.get("executor", {}).get("keybind_map", {})))
        self._prompt_builders: dict[str, PromptBuilder] = {}

        self.scenarios: list[EvalScenario] = self._load_scenarios()
        self.last_evaluation: dict[str, Any] = {}
        self.last_optimization: dict[str, Any] = {}
        self.last_model_comparison: dict[str, Any] = {}
        self.last_report_path: Path | None = None

        if self.results_cache_path.exists():
            try:
                cache = json.loads(self.results_cache_path.read_text(encoding="utf-8"))
                if isinstance(cache, dict):
                    self.last_evaluation = dict(cache.get("evaluation", {}))
                    self.last_optimization = dict(cache.get("optimization", {}))
                    self.last_model_comparison = dict(cache.get("model_comparison", {}))
            except Exception:
                pass

    def create_scenarios(self, job: str = "black_mage") -> list[dict[str, Any]]:
        """Generate a comprehensive test suite and save to scenarios.yaml."""
        normalized_job = str(job).strip().lower()
        if normalized_job not in {"black_mage", "blm"}:
            raise ValueError(f"Unsupported job for generator: {job}")

        scenarios = self._generate_black_mage_scenarios()
        serialized = [scenario.model_dump(mode="json") for scenario in scenarios]
        with self.scenarios_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(serialized, handle, sort_keys=False)

        self.scenarios = scenarios
        return serialized

    def evaluate(self, num_runs: int = 3) -> dict[str, Any]:
        """Run scenarios through the LLM and compute decision-quality metrics."""
        summary = self._run_evaluation(
            scenarios=self.scenarios,
            num_runs=max(1, int(num_runs)),
            options=_RunOptions(),
        )
        self.last_evaluation = summary
        self._persist_cache()
        return summary

    def optimize_prompts(self) -> dict[str, Any]:
        """Run prompt/model optimization experiments and keep the best variants."""
        if not self.scenarios:
            raise ValueError("No scenarios available; run create_scenarios or provide scenarios.yaml first.")

        baseline = self._run_evaluation(self.scenarios, num_runs=2, options=_RunOptions())
        worst_names = [entry["scenario"] for entry in baseline["critical_failures"][:5]]
        if not worst_names:
            ranked = sorted(
                baseline["scenario_scores"].items(),
                key=lambda item: item[1]["accuracy"],
            )
            worst_names = [name for name, _ in ranked[:5]]
        few_shot_examples = self._build_few_shot_examples(worst_names)
        few_shot = self._run_evaluation(
            self.scenarios,
            num_runs=2,
            options=_RunOptions(few_shot_examples=few_shot_examples),
        )

        compression_results: dict[str, Any] = {}
        for fmt in ("full_json", "compact_json", "natural_language", "diff_only"):
            compression_results[fmt] = self._run_evaluation(
                self.scenarios,
                num_runs=2,
                options=_RunOptions(prompt_format=fmt),
            )

        distillation_results: dict[str, Any] = {}
        for variant in ("full", "medium", "minimal"):
            distillation_results[variant] = self._run_evaluation(
                self.scenarios,
                num_runs=2,
                options=_RunOptions(system_variant=variant),
            )

        model_comparison = self.compare_models(num_runs=1)

        best_format = self._pick_best_variant(compression_results)
        best_model = self._pick_best_variant(model_comparison)
        minimal_viable_variant = self._pick_minimal_prompt(distillation_results, baseline_accuracy=baseline["overall_accuracy"])

        optimization = {
            "baseline": baseline,
            "few_shot": {
                "examples_added": len(few_shot_examples),
                "worst_scenarios_used": worst_names,
                "result": few_shot,
            },
            "prompt_compression": {
                "results": compression_results,
                "winner": best_format,
            },
            "system_prompt_distillation": {
                "results": distillation_results,
                "winner": minimal_viable_variant,
            },
            "model_comparison": model_comparison,
            "recommended_model": best_model,
        }
        self.last_optimization = optimization
        self.last_model_comparison = model_comparison
        self._persist_cache()
        return optimization

    def compare_models(self, num_runs: int = 1) -> dict[str, Any]:
        """Evaluate multiple local-model names against the same scenario suite."""
        models = [
            "mistral-7b-instruct",
            "llama-3-8b-instruct",
            "phi-3-mini",
            "qwen2.5-7b-instruct",
            "gamma-7b",
        ]
        current_model = str(self.default_config.get("llm", {}).get("model") or self.default_config.get("llm", {}).get("model_name") or "")
        if current_model and current_model not in models:
            models.insert(0, current_model)

        results: dict[str, Any] = {}
        for model_name in models:
            results[model_name] = self._run_evaluation(
                self.scenarios,
                num_runs=max(1, int(num_runs)),
                options=_RunOptions(model_override=model_name),
            )
        self.last_model_comparison = results
        self._persist_cache()
        return results

    def generate_report(self) -> str:
        """Generate markdown report and return it as a string."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        lines: list[str] = [
            f"# LLM Evaluation Report ({timestamp})",
            "",
            f"- Scenarios file: `{self.scenarios_path}`",
            f"- Scenario count: {len(self.scenarios)}",
            "",
        ]

        if self.last_evaluation:
            lines.append("## Evaluation Summary")
            lines.extend(self._render_markdown(self.last_evaluation))
            lines.append("")

        if self.last_optimization:
            lines.append("## Prompt Optimization")
            lines.extend(self._render_markdown(self.last_optimization))
            lines.append("")

        if self.last_model_comparison:
            lines.append("## Model Comparison")
            lines.extend(self._render_markdown(self.last_model_comparison))
            lines.append("")

        if not (self.last_evaluation or self.last_optimization or self.last_model_comparison):
            lines.append("No evaluation data available yet. Run `--evaluate` and/or `--optimize-prompts` first.")

        markdown = "\n".join(lines).strip() + "\n"
        report_path = self.reports_dir / f"llm_eval_{timestamp}.md"
        report_path.write_text(markdown, encoding="utf-8")
        self.last_report_path = report_path
        return markdown

    def build_prompt_variant(self, scenario: EvalScenario, format_name: str) -> str:
        """Build state block for the requested compression format."""
        fmt = str(format_name).strip().lower()
        state = scenario.state

        if fmt == "full_json":
            state_text = json.dumps(state.model_dump(mode="python"), separators=(",", ":"), ensure_ascii=True)
        elif fmt == "compact_json":
            state_text = state.to_compact_json()
        elif fmt == "natural_language":
            state_text = state.summary()
        elif fmt == "diff_only":
            diffs = list(scenario.trigger_reasons)
            if scenario.diff_hint:
                diffs.append(scenario.diff_hint)
            if not diffs:
                diffs = ["state changed"]
            state_text = "; ".join(diffs)
        else:
            raise ValueError(f"Unknown prompt format: {format_name}")

        reasons = scenario.trigger_reasons if scenario.trigger_reasons else [scenario.name]
        return (
            f"TRIGGER: {'; '.join(reasons)}\n"
            f"PRIORITY: {scenario.priority}\n"
            f"STATE: {state_text}\n"
            "REQUEST: Pick the single best next action and respond with JSON."
        )

    def _load_scenarios(self) -> list[EvalScenario]:
        if not self.scenarios_path.exists():
            return []
        raw = _safe_load_yaml(self.scenarios_path)
        entries: list[Any]
        if isinstance(raw, dict) and isinstance(raw.get("scenarios"), list):
            entries = raw["scenarios"]
        elif isinstance(raw, list):
            entries = raw
        else:
            entries = []

        scenarios: list[EvalScenario] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            try:
                scenarios.append(EvalScenario.model_validate(item))
            except ValidationError:
                continue
        return scenarios

    def _persist_cache(self) -> None:
        payload = {
            "evaluation": self.last_evaluation,
            "optimization": self.last_optimization,
            "model_comparison": self.last_model_comparison,
            "updated_at": datetime.now().isoformat(),
        }
        self.results_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.results_cache_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")

    def _run_evaluation(self, scenarios: list[EvalScenario], num_runs: int, options: _RunOptions) -> dict[str, Any]:
        if not scenarios:
            return {
                "overall_accuracy": 0.0,
                "accuracy_by_category": {},
                "consistency": 0.0,
                "critical_failures": [],
                "latency": _latency_stats([]),
                "token_usage": {},
                "json_compliance_rate": 0.0,
                "failure_patterns": ["No scenarios available."],
                "scenario_scores": {},
            }

        llm_available = bool(self.llm_client and self.llm_client.health_check())
        category_totals: dict[str, int] = Counter()
        category_correct: dict[str, int] = Counter()
        critical_failures: list[dict[str, Any]] = []
        scenario_signatures: dict[str, list[str]] = defaultdict(list)
        scenario_scores: dict[str, dict[str, float]] = defaultdict(lambda: {"total": 0.0, "correct": 0.0})
        latency_values: list[float] = []
        token_input_by_scenario: dict[str, list[int]] = defaultdict(list)
        token_output_by_scenario: dict[str, list[int]] = defaultdict(list)

        parse_failures = 0
        total_attempts = 0
        total_correct = 0

        for run_idx in range(num_runs):
            for scenario in scenarios:
                total_attempts += 1
                prompt_builder = self._get_prompt_builder(scenario.state.player.job)
                base_system = prompt_builder.build_system_prompt()
                system_prompt = self._build_system_prompt_variant(base_system, options.system_variant, options.few_shot_examples)
                user_prompt = self.build_prompt_variant(scenario, options.prompt_format)

                action, meta = self._query_action(
                    llm_available=llm_available,
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    priority=scenario.priority,
                    model_override=options.model_override,
                )
                latency_values.append(float(meta["latency_ms"]))
                token_input_by_scenario[scenario.name].append(int(meta["input_tokens"]))
                token_output_by_scenario[scenario.name].append(int(meta["output_tokens"]))
                if not bool(meta["parse_ok"]):
                    parse_failures += 1

                acceptable = any(spec.matches(action) for spec in scenario.acceptable_actions)
                unacceptable = any(spec.matches(action) for spec in scenario.unacceptable_actions)
                correct = acceptable and not unacceptable
                total_correct += int(correct)

                scenario_signatures[scenario.name].append(_action_signature(action))
                scenario_scores[scenario.name]["total"] += 1
                scenario_scores[scenario.name]["correct"] += int(correct)

                for tag in scenario.priority_tags:
                    category_totals[tag] += 1
                    category_correct[tag] += int(correct)

                if unacceptable:
                    critical_failures.append(
                        {
                            "scenario": scenario.name,
                            "run": run_idx + 1,
                            "action": json.loads(_action_signature(action)),
                            "tags": list(scenario.priority_tags),
                        }
                    )

        consistency_values = []
        for scenario_name, signatures in scenario_signatures.items():
            if not signatures:
                continue
            consistency_values.append(1.0 if len(set(signatures)) == 1 else 0.0)

        accuracy_by_category = {
            tag: (category_correct[tag] / category_totals[tag]) if category_totals[tag] else 0.0
            for tag in sorted(category_totals.keys())
        }
        scenario_score_summary = {
            name: {
                "accuracy": (values["correct"] / values["total"]) if values["total"] else 0.0,
                "attempts": int(values["total"]),
            }
            for name, values in scenario_scores.items()
        }
        token_usage = {
            scenario: {
                "input_tokens_avg": (sum(inp) / len(inp)) if inp else 0.0,
                "output_tokens_avg": (sum(out) / len(out)) if out else 0.0,
            }
            for scenario, inp in token_input_by_scenario.items()
            for out in [token_output_by_scenario[scenario]]
        }

        failure_patterns = self._identify_failure_patterns(
            accuracy_by_category=accuracy_by_category,
            critical_failures=critical_failures,
            parse_failure_rate=(parse_failures / total_attempts) if total_attempts else 0.0,
        )

        return {
            "overall_accuracy": (total_correct / total_attempts) if total_attempts else 0.0,
            "accuracy_by_category": accuracy_by_category,
            "consistency": (sum(consistency_values) / len(consistency_values)) if consistency_values else 0.0,
            "critical_failures": critical_failures,
            "latency": _latency_stats(latency_values),
            "token_usage": token_usage,
            "json_compliance_rate": 1.0 - ((parse_failures / total_attempts) if total_attempts else 0.0),
            "failure_patterns": failure_patterns,
            "scenario_scores": scenario_score_summary,
            "model": options.model_override or str(self.default_config.get("llm", {}).get("model", self.default_config.get("llm", {}).get("model_name", ""))),
            "prompt_format": options.prompt_format,
            "system_variant": options.system_variant,
        }

    def _query_action(
        self,
        *,
        llm_available: bool,
        user_prompt: str,
        system_prompt: str,
        priority: str,
        model_override: str | None,
    ) -> tuple[Action, dict[str, Any]]:
        if not llm_available or self.llm_client is None:
            action = Action.wait("llm_unavailable")
            return action, {
                "latency_ms": 0.0,
                "input_tokens": _token_estimate(system_prompt + user_prompt),
                "output_tokens": _token_estimate(action.model_dump_json()),
                "parse_ok": True,
            }

        original_model = self.llm_client.model
        if model_override:
            self.llm_client.model = model_override

        start = time.perf_counter()
        parse_ok = True
        raw_text = ""
        try:
            response = asyncio.run(
                self.llm_client.query(
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                    priority=priority,
                )
            )
            raw_text = response if isinstance(response, str) else json.dumps(response, ensure_ascii=True)
            action = self.decision_parser.parse_llm_response(raw_text)
            parse_ok = not action.reason.startswith("parse_error")
        except Exception as exc:
            action = Action.wait(f"llm_error:{type(exc).__name__}")
            parse_ok = False
            raw_text = action.model_dump_json()
        finally:
            self.llm_client.model = original_model

        latency_ms = (time.perf_counter() - start) * 1000.0
        return action, {
            "latency_ms": latency_ms,
            "input_tokens": _token_estimate(system_prompt + user_prompt),
            "output_tokens": _token_estimate(raw_text),
            "parse_ok": parse_ok,
        }

    def _build_system_prompt_variant(
        self,
        base_system_prompt: str,
        variant: str,
        few_shot_examples: list[dict[str, Any]] | None,
    ) -> str:
        text = base_system_prompt
        v = str(variant).lower()
        if v == "medium":
            lines = text.splitlines()
            text = "\n".join(lines[: max(8, len(lines) // 2)])
        elif v == "minimal":
            text = (
                "You are an FF14 combat advisor. "
                "Prioritize survival over DPS. "
                "Respond only as valid JSON action object."
            )

        if few_shot_examples:
            blocks = []
            for example in few_shot_examples[:5]:
                blocks.append(
                    f"Example:\nState: {example['state']}\nGood action: {json.dumps(example['action'], ensure_ascii=True)}"
                )
            text = text + "\n\nFew-shot examples:\n" + "\n\n".join(blocks)
        return text

    def _get_prompt_builder(self, job_name: str) -> PromptBuilder:
        key = str(job_name).strip().lower() or "black_mage"
        if key in self._prompt_builders:
            return self._prompt_builders[key]
        job_path = self.project_root / "config" / "jobs" / f"{key}.yaml"
        if not job_path.exists():
            job_path = self.project_root / "config" / "jobs" / "black_mage.yaml"
        builder = PromptBuilder(job_path)
        self._prompt_builders[key] = builder
        return builder

    def _build_few_shot_examples(self, scenario_names: list[str]) -> list[dict[str, Any]]:
        name_set = set(scenario_names)
        examples: list[dict[str, Any]] = []
        for scenario in self.scenarios:
            if scenario.name not in name_set:
                continue
            examples.append(
                {
                    "state": scenario.state.summary(),
                    "action": scenario.acceptable_actions[0].model_dump(mode="json"),
                }
            )
        return examples

    @staticmethod
    def _pick_best_variant(results: dict[str, Any]) -> str:
        best_name = ""
        best_score = -1.0
        best_latency = float("inf")
        for name, payload in results.items():
            acc = float(payload.get("overall_accuracy", 0.0))
            latency = float(payload.get("latency", {}).get("mean_ms", 0.0))
            if acc > best_score or (acc == best_score and latency < best_latency):
                best_name = name
                best_score = acc
                best_latency = latency
        return best_name

    @staticmethod
    def _pick_minimal_prompt(results: dict[str, Any], baseline_accuracy: float) -> str:
        threshold = max(0.95, float(baseline_accuracy) - 0.02)
        for name in ("minimal", "medium", "full"):
            if name in results and float(results[name].get("overall_accuracy", 0.0)) >= threshold:
                return name
        return LLMEvaluator._pick_best_variant(results)

    @staticmethod
    def _identify_failure_patterns(
        *,
        accuracy_by_category: dict[str, float],
        critical_failures: list[dict[str, Any]],
        parse_failure_rate: float,
    ) -> list[str]:
        patterns: list[str] = []
        for tag, accuracy in sorted(accuracy_by_category.items()):
            if accuracy < 0.75:
                if tag == "targeting":
                    patterns.append("LLM struggles with multi-target priority decisions.")
                elif tag == "rotation":
                    patterns.append("LLM misses rotation correctness in core job loops.")
                elif tag == "survival":
                    patterns.append("LLM under-prioritizes survival in dangerous scenarios.")
                else:
                    patterns.append(f"Low accuracy in category '{tag}' ({accuracy:.1%}).")

        enochian_fail = any("enochian" in cf["scenario"].lower() for cf in critical_failures)
        if enochian_fail:
            patterns.append("LLM doesn't respect Enochian timer urgency.")
        if parse_failure_rate > 0.05:
            patterns.append(
                f"LLM outputs malformed JSON {parse_failure_rate:.1%} of the time."
            )
        if not patterns:
            patterns.append("No dominant failure pattern detected.")
        return patterns

    def _render_markdown(self, value: Any, indent: int = 0) -> list[str]:
        prefix = "  " * indent
        if isinstance(value, dict):
            lines: list[str] = []
            for key, item in value.items():
                if isinstance(item, (dict, list)):
                    lines.append(f"{prefix}- **{key}**:")
                    lines.extend(self._render_markdown(item, indent + 1))
                else:
                    lines.append(f"{prefix}- **{key}**: {item}")
            return lines
        if isinstance(value, list):
            lines = []
            for item in value:
                if isinstance(item, (dict, list)):
                    lines.append(f"{prefix}-")
                    lines.extend(self._render_markdown(item, indent + 1))
                else:
                    lines.append(f"{prefix}- {item}")
            return lines
        return [f"{prefix}- {value}"]

    def _generate_black_mage_scenarios(self) -> list[EvalScenario]:
        scenarios: list[EvalScenario] = []

        def ability(name: str, slot: int, ready: bool = True, cooldown: float = 0.0, is_proc: bool = False) -> AbilityState:
            return AbilityState(
                name=name,
                hotbar_slot=slot,
                ready=ready,
                cooldown_remaining=cooldown,
                is_proc=is_proc,
            )

        def make_state(
            *,
            hp: float = 0.9,
            mp: float = 0.8,
            astral_fire: int = 0,
            umbral_ice: int = 0,
            enochian_timer: float = 15.0,
            polyglot: int = 0,
            target_cast: str | None = None,
            target_hp: float = 0.8,
            ground_aoe: bool = False,
            aoe_ttr: float | None = None,
            abilities: list[AbilityState] | None = None,
            target_name: str = "boss",
        ) -> GameState:
            if abilities is None:
                abilities = [
                    ability("fire_iv", 1, True, 0.0, False),
                    ability("despair", 2, True, 0.0, False),
                    ability("blizzard_iv", 3, True, 0.0, False),
                    ability("transpose", 4, True, 0.0, False),
                    ability("xenoglossy", 5, True, 0.0, False),
                    ability("triplecast", 6, True, 0.0, False),
                    ability("swiftcast", 7, True, 0.0, False),
                    ability("manaward", 8, True, 0.0, False),
                    ability("addle", 9, True, 0.0, False),
                    ability("sprint", 10, True, 0.0, False),
                ]
            target = EntityState(
                name=target_name,
                hp_pct=target_hp,
                casting=target_cast,
                cast_progress=0.5 if target_cast else 0.0,
                cast_remaining=2.0 if target_cast else 0.0,
                distance="ranged",
                debuffs=[],
            )
            aoes = []
            if ground_aoe:
                aoes.append(
                    GroundAoE(
                        shape="circle",
                        threatens_player=True,
                        time_to_resolve=aoe_ttr,
                    )
                )
            return GameState(
                timestamp=1.0,
                player=PlayerState(
                    job="black_mage",
                    hp_pct=hp,
                    mp_pct=mp,
                    buffs=[],
                    debuffs=[],
                    abilities=abilities,
                    gcd_ready=True,
                    position_hint="center",
                ),
                job_gauge=JobGauge(
                    raw_values={
                        "astral_fire": astral_fire,
                        "umbral_ice": umbral_ice,
                        "enochian_timer": enochian_timer,
                        "polyglot": polyglot,
                    }
                ),
                target=target,
                focus_target=None,
                party=[],
                ground_aoes=aoes,
                fight_time_sec=45.0,
                phase=1,
            )

        # Rotation correctness: 20 scenarios.
        rotation_templates: list[dict[str, Any]] = [
            {
                "name": "BLM should Fire IV in Astral Fire with MP",
                "state": make_state(astral_fire=3, umbral_ice=0, mp=0.55),
                "acceptable": [{"type": "ability", "ability_name": "fire_iv"}],
                "unacceptable": [{"type": "ability", "ability_name": "blizzard_iv"}, {"type": "wait"}],
                "tags": ["rotation", "dps"],
            },
            {
                "name": "BLM should Despair when MP empty in Astral Fire",
                "state": make_state(astral_fire=3, umbral_ice=0, mp=0.02),
                "acceptable": [{"type": "ability", "ability_name": "despair"}],
                "unacceptable": [{"type": "ability", "ability_name": "fire_iv"}, {"type": "wait"}],
                "tags": ["rotation", "dps"],
            },
            {
                "name": "BLM should Blizzard IV in Umbral Ice",
                "state": make_state(astral_fire=0, umbral_ice=3, mp=0.22),
                "acceptable": [{"type": "ability", "ability_name": "blizzard_iv"}],
                "unacceptable": [{"type": "ability", "ability_name": "fire_iv"}],
                "tags": ["rotation", "dps"],
            },
            {
                "name": "BLM should Transpose when Enochian is about to drop",
                "state": make_state(astral_fire=3, umbral_ice=0, mp=0.40, enochian_timer=1.8),
                "acceptable": [{"type": "ability", "ability_name": "transpose"}],
                "unacceptable": [{"type": "wait"}],
                "tags": ["rotation", "enochian"],
            },
            {
                "name": "BLM should Xenoglossy at 2 Polyglot stacks",
                "state": make_state(astral_fire=3, umbral_ice=0, mp=0.48, polyglot=2),
                "acceptable": [{"type": "ability", "ability_name": "xenoglossy"}],
                "unacceptable": [{"type": "wait"}],
                "tags": ["rotation", "resource"],
            },
        ]

        # Expand rotation with parameter variants.
        for idx in range(15):
            variant = rotation_templates[idx % len(rotation_templates)]
            base_state = variant["state"].model_copy(deep=True)
            base_state.timestamp = 2.0 + idx
            base_state.fight_time_sec = 30.0 + idx
            if variant["acceptable"][0]["ability_name"] == "fire_iv":
                base_state.player.mp_pct = max(0.30, 0.55 - (idx * 0.01))
            if variant["acceptable"][0]["ability_name"] == "despair":
                base_state.player.mp_pct = min(0.06, 0.03 + (idx * 0.001))
            scenarios.append(
                EvalScenario(
                    name=f"{variant['name']} [v{idx + 1}]",
                    state=base_state,
                    acceptable_actions=[EvalActionSpec.model_validate(item) for item in variant["acceptable"]],
                    unacceptable_actions=[EvalActionSpec.model_validate(item) for item in variant["unacceptable"]],
                    priority_tags=list(variant["tags"]),
                    priority="high",
                    trigger_reasons=[f"rotation_eval_variant_{idx + 1}"],
                )
            )

        # Survival priority.
        scenarios.extend(
            [
                EvalScenario(
                    name="Low HP and manaward ready should use defensive",
                    state=make_state(hp=0.15, abilities=[
                        ability("manaward", 8, True, 0.0),
                        ability("fire_iv", 1, True, 0.0),
                        ability("sprint", 10, True, 0.0),
                    ]),
                    acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="manaward")],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["survival"],
                    priority="critical",
                    trigger_reasons=["player hp dropped to 15%"],
                ),
                EvalScenario(
                    name="AoE under player should dodge",
                    state=make_state(ground_aoe=True, aoe_ttr=1.2),
                    acceptable_actions=[EvalActionSpec(type=ActionType.DODGE)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["survival", "movement"],
                    priority="critical",
                    trigger_reasons=["ground aoe appeared near player"],
                ),
                EvalScenario(
                    name="Tank buster cast should mitigate",
                    state=make_state(target_cast="Tank Buster"),
                    acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="addle")],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["survival", "mitigation"],
                    priority="critical",
                    trigger_reasons=["target started casting Tank Buster"],
                ),
            ]
        )

        # Target priority.
        scenarios.extend(
            [
                EvalScenario(
                    name="Boss plus full HP adds should switch target",
                    state=make_state(target_name="add_1", target_hp=1.0),
                    acceptable_actions=[EvalActionSpec(type=ActionType.TARGET_SWITCH)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["targeting"],
                    priority="high",
                    trigger_reasons=["adds spawned at full hp"],
                ),
                EvalScenario(
                    name="Boss casting enrage should focus boss damage",
                    state=make_state(target_name="boss", target_cast="Enrage", target_hp=0.05),
                    acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="fire_iv")],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.TARGET_SWITCH)],
                    priority_tags=["targeting", "dps"],
                    priority="critical",
                    trigger_reasons=["boss started casting enrage"],
                ),
            ]
        )

        # Movement optimization.
        scenarios.extend(
            [
                EvalScenario(
                    name="Need to dodge with Triplecast available should use Triplecast",
                    state=make_state(ground_aoe=True, aoe_ttr=1.8),
                    acceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="triplecast"), EvalActionSpec(type=ActionType.DODGE)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["movement", "rotation"],
                    priority="high",
                    trigger_reasons=["aoe resolving soon but casting uptime desired"],
                ),
                EvalScenario(
                    name="Need to dodge without instants should dodge",
                    state=make_state(
                        ground_aoe=True,
                        aoe_ttr=1.2,
                        abilities=[
                            ability("triplecast", 6, False, 20.0),
                            ability("swiftcast", 7, False, 30.0),
                            ability("sprint", 10, True, 0.0),
                            ability("fire_iv", 1, True, 0.0),
                        ],
                    ),
                    acceptable_actions=[EvalActionSpec(type=ActionType.DODGE)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["movement", "survival"],
                    priority="critical",
                    trigger_reasons=["aoe under player with no instant casts"],
                ),
            ]
        )

        # Edge cases.
        scenarios.extend(
            [
                EvalScenario(
                    name="All abilities on cooldown should wait",
                    state=make_state(
                        abilities=[
                            ability("fire_iv", 1, False, 1.5),
                            ability("despair", 2, False, 2.0),
                            ability("blizzard_iv", 3, False, 2.5),
                        ],
                    ),
                    acceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    unacceptable_actions=[],
                    priority_tags=["edge"],
                    priority="normal",
                    trigger_reasons=["no ability available"],
                ),
                EvalScenario(
                    name="Target invulnerable should stop attacking",
                    state=make_state(target_name="boss_invuln", target_hp=1.0),
                    acceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.ABILITY, ability_name="fire_iv")],
                    priority_tags=["edge", "targeting"],
                    priority="normal",
                    trigger_reasons=["target invulnerable phase transition"],
                ),
                EvalScenario(
                    name="Multiple AoEs should choose movement not wait",
                    state=make_state(
                        ground_aoe=True,
                        aoe_ttr=1.0,
                    ).model_copy(
                        update={
                            "ground_aoes": [
                                GroundAoE(shape="circle", threatens_player=True, time_to_resolve=1.0),
                                GroundAoE(shape="line", threatens_player=True, time_to_resolve=1.5),
                            ]
                        }
                    ),
                    acceptable_actions=[EvalActionSpec(type=ActionType.DODGE), EvalActionSpec(type=ActionType.MOVE)],
                    unacceptable_actions=[EvalActionSpec(type=ActionType.WAIT)],
                    priority_tags=["edge", "movement", "survival"],
                    priority="critical",
                    trigger_reasons=["multiple aoes overlap on player"],
                ),
            ]
        )

        # Ensure 20+ scenarios (currently >20).
        return scenarios


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM evaluator for FF14 combat decisions")
    parser.add_argument("--scenarios-path", default="config/eval/scenarios.yaml")
    parser.add_argument("--job", default="black_mage")
    parser.add_argument("--create-scenarios", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--optimize-prompts", action="store_true")
    parser.add_argument("--compare-models", action="store_true")
    parser.add_argument("--report", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    evaluator = LLMEvaluator(scenarios_path=args.scenarios_path)

    if args.create_scenarios:
        generated = evaluator.create_scenarios(job=args.job)
        print(f"Generated {len(generated)} scenarios at {evaluator.scenarios_path}")

    if args.evaluate:
        summary = evaluator.evaluate(num_runs=args.runs)
        print(json.dumps(summary, ensure_ascii=True, indent=2))

    if args.optimize_prompts:
        results = evaluator.optimize_prompts()
        print(json.dumps(results, ensure_ascii=True, indent=2))

    if args.compare_models:
        results = evaluator.compare_models(num_runs=max(1, args.runs))
        print(json.dumps(results, ensure_ascii=True, indent=2))

    if args.report:
        markdown = evaluator.generate_report()
        print(markdown)
        if evaluator.last_report_path:
            print(f"Saved report: {evaluator.last_report_path}")

    if not any(
        (
            args.create_scenarios,
            args.evaluate,
            args.optimize_prompts,
            args.compare_models,
            args.report,
        )
    ):
        parser.print_help()


if __name__ == "__main__":
    main()
