"""Run the Real-to-Sim trajectory alignment audit across downloaded ABC-130K episodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "abc"))

from abc_rl.trajectory_alignment import run_alignment_verification


def main() -> None:
    report = run_alignment_verification(
        cache_root=PROJECT_ROOT / "data" / "abc_cache",
        output_json=PROJECT_ROOT / "outputs" / "alignment_report.json",
    )
    print("=== Real-to-Sim Trajectory Alignment Summary ===")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
