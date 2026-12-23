"""CLI script to run the deterministic 240 Hz PyBullet SLAM & Navigation benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lidar_slam_nav.benchmark import run_full_benchmark


def main() -> None:
    results, _, _, _, _ = run_full_benchmark(seed=42, output_dir=ROOT / "outputs")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
