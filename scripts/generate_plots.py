"""CLI script to run the deterministic benchmark and generate all 3 PNG plots."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lidar_slam_nav.benchmark import run_full_benchmark
from lidar_slam_nav.plotting import generate_all_plots


def main() -> None:
    results, slam_trace, pp_trace, astar_res, dijk_res = run_full_benchmark(
        seed=42, output_dir=ROOT / "outputs"
    )
    paths = generate_all_plots(
        results, slam_trace, pp_trace, astar_res, dijk_res, output_dir=ROOT / "outputs"
    )
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
