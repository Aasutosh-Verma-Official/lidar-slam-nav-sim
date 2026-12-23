"""CLI script to render the 1280x720 split-screen SLAM & Navigation demo video."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lidar_slam_nav.video import render_split_screen_video


def main() -> None:
    out = render_split_screen_video(
        output_path=ROOT / "outputs" / "lidar_slam_nav_demo.mp4",
        seed=42,
        fps=20,
        record_every_n_steps=2,
    )
    print(f"Rendered video: {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
