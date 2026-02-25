"""CLI timeline editor for FF14 fight mechanic planning."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.strategy.timeline import MECHANIC_TYPES


@dataclass
class ValidationResult:
    """Validation output for timeline integrity checks."""

    errors: list[str]
    warnings: list[str]


class TimelineEditor:
    """Create, import, validate, and save phased fight timeline YAML files."""

    def __init__(self, timeline_path: str | Path):
        self.timeline_path = Path(timeline_path)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.timeline_path.exists():
            return {
                "fight_name": "New Fight",
                "abbreviation": "NEW",
                "boss_name": "Unknown",
                "total_duration_approx": 600,
                "enrage_time": 610,
                "notes": [],
                "phases": [],
            }
        with self.timeline_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        return dict(loaded) if isinstance(loaded, dict) else {"phases": []}

    def save(self, output_path: str | Path | None = None) -> Path:
        target = Path(output_path) if output_path else self.timeline_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.data, handle, sort_keys=False, allow_unicode=False)
        return target

    def sort_mechanics(self) -> None:
        phases = self.data.get("phases")
        if not isinstance(phases, list):
            return
        phases.sort(key=lambda p: (float(p.get("start_time", 0.0)), int(p.get("phase", 0))))
        for phase in phases:
            mechanics = phase.get("mechanics")
            if isinstance(mechanics, list):
                mechanics.sort(key=lambda m: float(m.get("time", 0.0)))

    def validate(self) -> ValidationResult:
        errors: list[str] = []
        warnings: list[str] = []
        phases = self.data.get("phases")
        if not isinstance(phases, list):
            return ValidationResult(errors=["timeline missing 'phases' list"], warnings=[])

        seen_phases: set[int] = set()
        for phase in phases:
            if not isinstance(phase, dict):
                errors.append("phase entry must be a mapping")
                continue
            phase_num = int(phase.get("phase", 0))
            if phase_num < 1:
                errors.append(f"invalid phase number: {phase_num}")
                continue
            if phase_num in seen_phases:
                warnings.append(f"duplicate phase number {phase_num}")
            seen_phases.add(phase_num)

            start = float(phase.get("start_time", 0.0))
            end_raw = phase.get("end_time")
            end = float(end_raw) if end_raw is not None else None
            if end is not None and end < start:
                errors.append(f"phase {phase_num}: end_time {end} < start_time {start}")

            mechanics = phase.get("mechanics", [])
            if not isinstance(mechanics, list):
                errors.append(f"phase {phase_num}: mechanics must be a list")
                continue

            for idx, mechanic in enumerate(mechanics):
                if not isinstance(mechanic, dict):
                    errors.append(f"phase {phase_num} mechanic[{idx}] must be a mapping")
                    continue
                mech_name = str(mechanic.get("name", "<unnamed>"))
                mech_type = str(mechanic.get("type", "")).strip().lower()
                mech_time = float(mechanic.get("time", -1.0))

                if mech_type not in MECHANIC_TYPES:
                    errors.append(
                        f"phase {phase_num} mechanic '{mech_name}': unknown type '{mech_type}'"
                    )
                if mech_time < 0:
                    errors.append(f"phase {phase_num} mechanic '{mech_name}': negative time")
                if mech_time < start:
                    warnings.append(
                        f"phase {phase_num} mechanic '{mech_name}': time {mech_time} before phase start {start}"
                    )
                if end is not None and mech_time > end:
                    warnings.append(
                        f"phase {phase_num} mechanic '{mech_name}': time {mech_time} after phase end {end}"
                    )

        overlap_warnings = self.check_overlaps()
        warnings.extend(overlap_warnings)
        return ValidationResult(errors=errors, warnings=warnings)

    def check_overlaps(self, min_delta_sec: float = 0.0) -> list[str]:
        warnings: list[str] = []
        phases = self.data.get("phases", [])
        if not isinstance(phases, list):
            return warnings

        for phase in phases:
            if not isinstance(phase, dict):
                continue
            phase_num = int(phase.get("phase", 0))
            mechanics = phase.get("mechanics", [])
            if not isinstance(mechanics, list):
                continue
            sorted_mechs = sorted(
                [m for m in mechanics if isinstance(m, dict)],
                key=lambda m: float(m.get("time", 0.0)),
            )
            for first, second in zip(sorted_mechs, sorted_mechs[1:]):
                t1 = float(first.get("time", 0.0))
                t2 = float(second.get("time", 0.0))
                if (t2 - t1) <= min_delta_sec:
                    warnings.append(
                        f"phase {phase_num}: overlapping mechanics around t={t1:.1f}s "
                        f"('{first.get('name', 'unknown')}' and '{second.get('name', 'unknown')}')"
                    )
        return warnings

    def add_mechanic(
        self,
        *,
        phase: int,
        time_sec: float,
        name: str,
        mechanic_type: str,
        description: str,
        dodge_direction: str | None = None,
        pre_position_time: float = 3.0,
        mitigation_needed: bool = False,
        healing_needed: bool = False,
    ) -> None:
        phase_obj = self._ensure_phase(phase)
        phase_obj.setdefault("mechanics", [])
        phase_obj["mechanics"].append(
            {
                "time": float(time_sec),
                "name": str(name).strip(),
                "type": str(mechanic_type).strip().lower(),
                "description": str(description).strip(),
                "dodge_direction": str(dodge_direction).strip() if dodge_direction else None,
                "pre_position_time": float(pre_position_time),
                "mitigation_needed": bool(mitigation_needed),
                "healing_needed": bool(healing_needed),
            }
        )
        self.sort_mechanics()

    def import_act_timeline(
        self,
        act_path: str | Path,
        *,
        phase: int = 1,
        default_type: str = "misc",
    ) -> int:
        """Import simple ACT/cactbot-like timeline lines into a phase."""
        path = Path(act_path)
        if not path.exists():
            raise FileNotFoundError(path)
        count = 0
        phase_obj = self._ensure_phase(phase)
        phase_obj.setdefault("mechanics", [])

        line_re = re.compile(r'^\s*(\d+(?:\.\d+)?)\s+"([^"]+)"')
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            match = line_re.match(line)
            if not match:
                continue
            mech_time = float(match.group(1))
            mech_name = match.group(2).strip()
            phase_obj["mechanics"].append(
                {
                    "time": mech_time,
                    "name": mech_name,
                    "type": default_type if default_type in MECHANIC_TYPES else "misc",
                    "description": "Imported from ACT timeline line",
                    "pre_position_time": 3.0,
                    "mitigation_needed": False,
                    "healing_needed": False,
                }
            )
            count += 1

        self.sort_mechanics()
        return count

    def interactive(self) -> None:
        """Minimal terminal-guided editor for adding mechanics."""
        print("Interactive timeline editor. Press Enter with empty name to finish.")
        while True:
            name = input("Mechanic name: ").strip()
            if not name:
                break
            phase = int(input("Phase number [1]: ").strip() or "1")
            time_sec = float(input("Time from pull (seconds): ").strip())
            mtype = input(f"Type {sorted(MECHANIC_TYPES)} [misc]: ").strip().lower() or "misc"
            description = input("Description: ").strip()
            dodge_direction = input("Dodge direction (optional): ").strip() or None
            pre_pos = float(input("Pre-position seconds [3]: ").strip() or "3")
            mitigation = (input("Mitigation needed? [y/N]: ").strip().lower() == "y")
            healing = (input("Healing needed? [y/N]: ").strip().lower() == "y")
            self.add_mechanic(
                phase=phase,
                time_sec=time_sec,
                name=name,
                mechanic_type=mtype,
                description=description,
                dodge_direction=dodge_direction,
                pre_position_time=pre_pos,
                mitigation_needed=mitigation,
                healing_needed=healing,
            )
            print(f"Added: t={time_sec:.1f}s {name} ({mtype})")

    def _ensure_phase(self, phase_num: int) -> dict[str, Any]:
        self.data.setdefault("phases", [])
        phases = self.data["phases"]
        if not isinstance(phases, list):
            self.data["phases"] = []
            phases = self.data["phases"]

        for phase in phases:
            if isinstance(phase, dict) and int(phase.get("phase", 0)) == int(phase_num):
                return phase

        start_time = 0.0
        for phase in phases:
            if isinstance(phase, dict):
                end_time = phase.get("end_time")
                if end_time is not None:
                    start_time = max(start_time, float(end_time))

        created = {
            "phase": int(phase_num),
            "start_time": start_time,
            "end_time": None,
            "mechanics": [],
        }
        phases.append(created)
        return created


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FF14 fight timeline editor")
    parser.add_argument("--timeline", required=True, help="Timeline YAML path to edit")
    parser.add_argument("--output", default=None, help="Optional output path")
    parser.add_argument("--interactive", action="store_true", help="Open interactive prompt mode")
    parser.add_argument("--sort", action="store_true", help="Sort phases/mechanics by time")
    parser.add_argument("--validate", action="store_true", help="Validate timeline format/types")
    parser.add_argument("--check-overlaps", action="store_true", help="Check overlapping mechanics")
    parser.add_argument("--overlap-window", type=float, default=0.0, help="Overlap threshold in seconds")
    parser.add_argument("--import-act", default=None, help="Import ACT timeline file")
    parser.add_argument("--import-phase", type=int, default=1, help="Phase for imported ACT entries")
    parser.add_argument("--import-type", default="misc", help="Mechanic type for imported ACT entries")
    parser.add_argument("--add", action="store_true", help="Add a mechanic from CLI args")
    parser.add_argument("--phase", type=int, default=1, help="Phase number for --add")
    parser.add_argument("--time", type=float, default=None, help="Mechanic time for --add")
    parser.add_argument("--name", default=None, help="Mechanic name for --add")
    parser.add_argument("--type", dest="mechanic_type", default="misc", help="Mechanic type for --add")
    parser.add_argument("--description", default="", help="Mechanic description for --add")
    parser.add_argument("--dodge-direction", default=None, help="Optional suggested dodge direction")
    parser.add_argument("--pre-position-time", type=float, default=3.0, help="Seconds before mechanic to pre-position")
    parser.add_argument("--mitigation-needed", action="store_true", help="Mark mechanic as mitigation-heavy")
    parser.add_argument("--healing-needed", action="store_true", help="Mark mechanic as healing-heavy")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    editor = TimelineEditor(args.timeline)
    dirty = False

    if args.import_act:
        imported = editor.import_act_timeline(
            args.import_act,
            phase=args.import_phase,
            default_type=args.import_type,
        )
        print(f"Imported {imported} ACT timeline entries into phase {args.import_phase}.")
        dirty = True

    if args.add:
        if args.time is None or not args.name:
            parser.error("--add requires --time and --name")
        editor.add_mechanic(
            phase=args.phase,
            time_sec=args.time,
            name=args.name,
            mechanic_type=args.mechanic_type,
            description=args.description,
            dodge_direction=args.dodge_direction,
            pre_position_time=args.pre_position_time,
            mitigation_needed=args.mitigation_needed,
            healing_needed=args.healing_needed,
        )
        print(
            f"Added mechanic: phase={args.phase} t={args.time:.1f}s "
            f"{args.name} ({args.mechanic_type})"
        )
        dirty = True

    if args.interactive:
        editor.interactive()
        dirty = True

    if args.sort:
        editor.sort_mechanics()
        print("Sorted phases/mechanics by time.")
        dirty = True

    if args.check_overlaps:
        overlaps = editor.check_overlaps(min_delta_sec=args.overlap_window)
        if overlaps:
            print("Overlap warnings:")
            for warning in overlaps:
                print(f"- {warning}")
        else:
            print("No overlapping mechanics found.")

    if args.validate:
        result = editor.validate()
        if result.errors:
            print("Validation errors:")
            for err in result.errors:
                print(f"- {err}")
        if result.warnings:
            print("Validation warnings:")
            for warning in result.warnings:
                print(f"- {warning}")
        if not result.errors and not result.warnings:
            print("Timeline validation passed.")

    if dirty:
        target = editor.save(args.output)
        print(f"Saved timeline: {target}")


if __name__ == "__main__":
    main()
