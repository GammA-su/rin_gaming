"""Replay/analyze utility for CombatRecorder sessions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.recorder import CombatReplayer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay and analyze FF14 Combat AI recordings")
    parser.add_argument("recording_path", help="Path to recording session directory")
    parser.add_argument("--analyze", action="store_true", help="Run post-fight analysis")
    parser.add_argument(
        "--export-training-data",
        action="store_true",
        help="Export replay artifacts for YOLO/LLM/benchmark datasets",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    replayer = CombatReplayer(args.recording_path)

    if args.analyze:
        analysis = replayer.analyze()
        print(json.dumps(analysis.model_dump(mode="json"), ensure_ascii=True, indent=2))
        return

    if args.export_training_data:
        replayer.export_training_data()
        print(f"Exported training data under: {Path(args.recording_path) / 'exports'}")
        return

    replayer.replay(speed=args.speed)


if __name__ == "__main__":
    main()
