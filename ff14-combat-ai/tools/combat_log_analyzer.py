"""Post-fight analysis tool for recorded state/action sessions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.action import Action, ActionType
from src.models.game_state import GameState
from src.strategy.job_loader import JobConfig, JobLoader
from src.strategy.performance_monitor import PerformanceMonitor


@dataclass(frozen=True)
class SessionRecord:
    """One recorded state/action pair at a timestamp."""

    timestamp: float
    state: GameState
    action: Action


class CombatLogAnalyzer:
    """Analyze recorded encounters and produce coaching reports."""

    def __init__(self, session_path: str, job_config_path: str | None = None):
        self.session_path = Path(session_path)
        if job_config_path:
            payload = self._safe_load_yaml(Path(job_config_path))
            self.job_config = JobConfig.model_validate(payload) if payload else self._default_job_config()
        else:
            self.job_config = self._guess_job_config()
        self.records = self._load_records()
        self.monitor = PerformanceMonitor(self.job_config)
        self._mistakes: list[str] = []

    def analyze(self) -> dict[str, Any]:
        """Run session analysis and return structured results."""
        if not self.records:
            return {
                "record_count": 0,
                "mistakes": [],
                "performance_report": {},
                "suggestions": ["No records found in session input."],
                "rotation_alignment": {"matched_steps": 0, "compared_steps": 0},
                "dps_estimate": {"gcd_actions_per_min": 0.0, "score": 0.0},
                "improvement_prompt_hints": [],
            }

        self._mistakes = []
        prev = self.records[0].state
        for index, record in enumerate(self.records, start=1):
            self.monitor.update(record.state, record.action, prev)
            if index > 1:
                self._mistakes.extend(self._detect_mistakes(record, prev))
            prev = record.state

        report = self.monitor.get_report()
        suggestions = self.monitor.get_suggestions()
        rotation = self._rotation_alignment()
        dps_estimate = {
            "gcd_actions_per_min": report.gcd.gcd_actions_per_min,
            "score": min(100.0, report.dps.gcd_uptime * 100.0),
        }
        prompt_hints = self._build_prompt_hints(suggestions, self._mistakes)

        return {
            "record_count": len(self.records),
            "fight_duration_sec": report.elapsed_fight_time_sec,
            "mistakes": self._mistakes,
            "performance_report": report.model_dump(mode="json"),
            "suggestions": suggestions,
            "rotation_alignment": rotation,
            "dps_estimate": dps_estimate,
            "improvement_prompt_hints": prompt_hints,
        }

    def generate_report(self, output_path: str | None = None, web: bool = False) -> Path:
        """Write markdown report and optional HTML dashboard."""
        results = self.analyze()
        markdown = self._build_markdown(results)

        if output_path is None:
            reports_dir = PROJECT_ROOT / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            output = reports_dir / "combat_analysis.md"
        else:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)

        output.write_text(markdown, encoding="utf-8")

        if web:
            html_path = output.with_suffix(".html")
            html = self._build_html_dashboard(markdown)
            html_path.write_text(html, encoding="utf-8")
        return output

    def _load_records(self) -> list[SessionRecord]:
        payloads = self._load_session_payloads()
        records: list[SessionRecord] = []

        for item in payloads:
            if not isinstance(item, dict):
                continue
            record = self._coerce_record(item)
            if record is not None:
                records.append(record)

        records.sort(key=lambda item: item.timestamp)
        return records

    def _load_session_payloads(self) -> list[Any]:
        source = self.session_path
        if source.is_dir():
            for candidate in ("session.jsonl", "session.json", "combat_log.jsonl", "combat_log.json", "session.yaml"):
                path = source / candidate
                if path.exists():
                    return self._read_payload_file(path)
            payloads: list[Any] = []
            for path in sorted(source.glob("*.jsonl")):
                payloads.extend(self._read_payload_file(path))
            return payloads
        return self._read_payload_file(source)

    def _read_payload_file(self, path: Path) -> list[Any]:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            rows: list[Any] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                text = line.strip()
                if not text:
                    continue
                try:
                    rows.append(json.loads(text))
                except json.JSONDecodeError:
                    continue
            return rows

        if suffix in {".yaml", ".yml"}:
            loaded = self._safe_load_yaml(path)
        else:
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                loaded = {}

        if isinstance(loaded, list):
            return loaded
        if isinstance(loaded, dict):
            if isinstance(loaded.get("records"), list):
                return list(loaded["records"])
            return [loaded]
        return []

    def _coerce_record(self, payload: dict[str, Any]) -> SessionRecord | None:
        state_raw = payload.get("state", payload.get("game_state", payload.get("snapshot")))
        if not isinstance(state_raw, dict):
            return None
        try:
            state = GameState.model_validate(state_raw)
        except Exception:
            return None

        action_raw = payload.get("action", payload.get("decision"))
        if isinstance(action_raw, str):
            try:
                action_raw = json.loads(action_raw)
            except Exception:
                action_raw = {"type": "wait", "reason": action_raw}
        if not isinstance(action_raw, dict):
            action_raw = {"type": "wait", "reason": "missing_action"}

        try:
            action = Action.model_validate(action_raw)
        except Exception:
            action = Action.wait("invalid_action_payload")

        timestamp = payload.get("timestamp", state.timestamp)
        try:
            ts = float(timestamp)
        except (TypeError, ValueError):
            ts = float(state.timestamp)

        return SessionRecord(timestamp=ts, state=state, action=action)

    def _detect_mistakes(self, record: SessionRecord, prev_state: GameState) -> list[str]:
        mistakes: list[str] = []
        state = record.state
        action = record.action
        ts = record.timestamp

        if action.type == ActionType.WAIT and state.player.gcd_ready:
            ready_gcd = [ability.name for ability in state.player.abilities if ability.ready and self._is_gcd(ability.name)]
            if ready_gcd:
                mistakes.append(f"At {ts:.1f}s, waited while GCD abilities were ready ({', '.join(ready_gcd[:3])}).")

        if action.type == ActionType.ABILITY and action.ability_name:
            chosen = action.ability_name.strip().lower()
            ability_map = {ability.name.strip().lower(): ability for ability in state.player.abilities}
            if chosen in ability_map and not ability_map[chosen].ready:
                mistakes.append(f"At {ts:.1f}s, used {chosen} while on cooldown.")

            if self.job_config.abbreviation and self.job_config.abbreviation.upper() == "BLM":
                fire_iv_ready = ability_map.get("fire_iv")
                if chosen == "fire_i" and fire_iv_ready is not None and fire_iv_ready.ready:
                    mistakes.append(f"At {ts:.1f}s, cast Fire I when Fire IV was available.")

        aoe_threat = any(aoe.threatens_player for aoe in prev_state.ground_aoes)
        hp_drop = max(0.0, prev_state.player.hp_pct - state.player.hp_pct)
        if aoe_threat and hp_drop >= 0.05 and action.type not in {ActionType.DODGE, ActionType.MOVE}:
            mistakes.append(f"At {ts:.1f}s, took avoidable damage during active AoE threat.")

        return mistakes

    def _rotation_alignment(self) -> dict[str, int]:
        opener = [name.strip().lower() for name in self.job_config.opener]
        if not opener:
            return {"matched_steps": 0, "compared_steps": 0}

        used = [
            record.action.ability_name.strip().lower()
            for record in self.records
            if record.action.type == ActionType.ABILITY and record.action.ability_name
        ]
        compared = min(len(opener), len(used))
        matched = 0
        for idx in range(compared):
            if opener[idx] == used[idx]:
                matched += 1
        return {"matched_steps": matched, "compared_steps": compared}

    @staticmethod
    def _build_prompt_hints(suggestions: list[str], mistakes: list[str]) -> list[str]:
        hints: list[str] = []
        for item in suggestions[:5]:
            hints.append(f"Prioritize: {item}")
        for item in mistakes[:5]:
            hints.append(f"Avoid repeating: {item}")
        return hints

    def _build_markdown(self, results: dict[str, Any]) -> str:
        lines = [
            "# Combat Log Analysis",
            "",
            f"- Records analyzed: {results.get('record_count', 0)}",
            f"- Fight duration: {results.get('fight_duration_sec', 0.0):.1f}s",
            "",
            "## Timeline",
        ]

        for record in self.records[:500]:
            action = record.action
            lines.append(
                f"- t={record.timestamp:.1f}s: {action.type.value} "
                f"{action.ability_name or action.direction or ''} ({action.reason})".rstrip()
            )

        lines.extend(["", "## Mistakes"])
        mistakes = results.get("mistakes", [])
        if mistakes:
            lines.extend(f"- {item}" for item in mistakes)
        else:
            lines.append("- No obvious mistakes detected.")

        lines.extend(["", "## Performance"])
        report = results.get("performance_report", {})
        lines.append("```json")
        lines.append(json.dumps(report, ensure_ascii=True, indent=2))
        lines.append("```")

        lines.extend(["", "## Rotation Alignment"])
        rotation = results.get("rotation_alignment", {})
        lines.append(
            f"- Opener match: {rotation.get('matched_steps', 0)}/{rotation.get('compared_steps', 0)} steps"
        )

        lines.extend(["", "## DPS Estimate"])
        dps = results.get("dps_estimate", {})
        lines.append(f"- GCD actions/min: {dps.get('gcd_actions_per_min', 0.0):.2f}")
        lines.append(f"- Estimated performance score: {dps.get('score', 0.0):.1f}/100")

        lines.extend(["", "## Suggestions"])
        for item in results.get("suggestions", []):
            lines.append(f"- {item}")

        lines.extend(["", "## Prompt Improvements"])
        for item in results.get("improvement_prompt_hints", []):
            lines.append(f"- {item}")

        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_html_dashboard(markdown: str) -> str:
        escaped = (
            markdown.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        return (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Combat Analysis</title>"
            "<style>body{font-family:monospace;background:#111;color:#ddd;padding:24px;}pre{white-space:pre-wrap;}</style>"
            "</head><body><h1>Combat Analysis Dashboard</h1><pre>"
            + escaped
            + "</pre></body></html>"
        )

    def _guess_job_config(self) -> JobConfig:
        loader = JobLoader()
        session_job = self._discover_job_name_from_payload()
        if session_job:
            try:
                return loader.load(session_job)
            except Exception:
                pass
        jobs = loader.list_jobs()
        if jobs:
            return loader.load(jobs[0])
        return self._default_job_config()

    def _discover_job_name_from_payload(self) -> str | None:
        payloads = self._load_session_payloads()
        for item in payloads:
            if not isinstance(item, dict):
                continue
            state_raw = item.get("state")
            if not isinstance(state_raw, dict):
                continue
            player = state_raw.get("player")
            if isinstance(player, dict):
                job = player.get("job")
                if isinstance(job, str) and job.strip():
                    return job.strip()
        return None

    @staticmethod
    def _is_gcd_name(name: str, abilities: dict[str, dict[str, Any]]) -> bool:
        meta = abilities.get(name.strip().lower(), {})
        return str(meta.get("type", "")).lower() == "gcd"

    def _is_gcd(self, name: str) -> bool:
        return self._is_gcd_name(name, self.monitor.abilities)

    @staticmethod
    def _safe_load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        return dict(loaded) if isinstance(loaded, dict) else {}

    @staticmethod
    def _default_job_config() -> JobConfig:
        return JobConfig.model_validate(
            {
                "job_name": "Unknown",
                "abbreviation": "UNK",
                "role": "caster_dps",
                "gcd_base": 2.5,
                "rotation_text": "Fallback job config.",
                "abilities": {"basic_attack": {"type": "gcd", "recast": 2.5}},
                "gcd_abilities": ["basic_attack"],
                "ogcd_abilities": [],
                "opener": ["basic_attack"],
            }
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze FF14 combat logs and generate coaching report")
    parser.add_argument("--session", required=True, help="Path to session file (json/jsonl/yaml) or directory")
    parser.add_argument("--job-config", default=None, help="Optional job config yaml path")
    parser.add_argument("--output", default=None, help="Output markdown path")
    parser.add_argument("--web", action="store_true", help="Also emit an HTML dashboard")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    analyzer = CombatLogAnalyzer(session_path=args.session, job_config_path=args.job_config)
    report_path = analyzer.generate_report(output_path=args.output, web=args.web)
    print(f"Wrote report: {report_path}")
    if args.web:
        print(f"Wrote dashboard: {report_path.with_suffix('.html')}")


if __name__ == "__main__":
    main()
