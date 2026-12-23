# 2D LiDAR SLAM, Occupancy Mapping & Autonomous Navigation Suite (`lidar-slam-nav-sim`)

A complete, self-contained 2D mobile-robot perception and navigation simulator built from scratch in Python and PyBullet (240 Hz). The project models a differential-drive robot carrying a noisy 360-degree 2D LiDAR inside a 10 m by 8 m multi-room warehouse arena with a patrolling dynamic obstacle, and benchmarks probabilistic mapping, scan-to-map SLAM, global costmap planning, and local obstacle avoidance end to end.

## Demo Video (720p Split-Screen)

The rendered split-screen video (`outputs/lidar_slam_nav_demo.mp4`, 1280x720, H.264) shows the 3D PyBullet physics world on the left and the live 2D Bayesian occupancy grid, LiDAR beams, drifting wheel odometry trail, scan-matched SLAM trajectory, A* global path, and DWA local rollouts on the right.

- [Watch or download the 720p split-screen demo video](outputs/lidar_slam_nav_demo.mp4)

---

## Why This Project Exists (PEEL Overview)

### 1. Localization: Scan-to-Map 2D LiDAR SLAM vs. Wheel Odometry
- **Point:** Pure wheel odometry drifts quickly over a multi-room loop, whereas fusing wheel encoders with 2D LiDAR scan-to-map matching keeps localization error within a single 5 cm map cell.
- **Evidence:** Across a deterministic 28.09 m, 9-waypoint loop (seed 42, 240 Hz PyBullet, 180 LiDAR beams with 1.5 cm Gaussian range noise and 2% dropout/outlier rays), raw wheel odometry drifted to **47.34 cm** 2D ATE RMSE (**113.86 cm** final position drift, **10.24 deg** heading RMSE). Scan-to-map LiDAR SLAM held 2D ATE RMSE to **3.64 cm** (**3.47 cm** final drift, **0.53 deg** heading RMSE), reducing position RMSE by **92.31%** and heading RMSE by **94.82%**.
- **Explain:** Small left/right wheel calibration differences (-0.4% and +0.5%) and floor slip accumulate unbounded heading error in dead reckoning, which turns into large position errors after several turns. Matching each incoming LiDAR scan against a smooth Gaussian likelihood field of the occupancy grid using coarse-to-fine correlative search followed by inlier-weighted Gauss-Newton refinement continuously locks the robot pose back onto static walls and pillars.
- **Link:** Accurate localization is what makes both the reconstructed map and downstream path planning usable in real time.

![2D LiDAR SLAM Trajectory, Occupancy Grid Map, and Error Curves](outputs/slam_trajectory_and_map.png)

### 2. Probabilistic Mapping: Bayesian Log-Odds Occupancy Grid
- **Point:** A Bayesian log-odds inverse sensor model with Bresenham ray casting builds a sharp, accurate indoor map while automatically clearing transient hits from moving obstacles and noisy dropout rays.
- **Evidence:** Evaluated against the exact analytical static arena geometry at 0.05 m cell resolution, the reconstructed map reached **95.15% occupancy accuracy**, **99.79% wall precision**, **94.43% wall recall**, **97.04% wall F1**, and **99.43% explored interior area** (32,201 explored cells).
- **Explain:** Updating cells in log-odds form turns Bayes rule into simple addition along each traced ray (subtracting log-odds along free cells and adding log-odds at hit endpoints). Because free-space rays overwrite transient hits once the patrolling cart moves away, the static map stays clean without needing a separate dynamic-object detector.
- **Link:** Converting the occupied cells into an inflated Euclidean distance-transform costmap (0.34 m lethal buffer plus a 0.66 m soft cost band) provides a safe planning surface for global pathfinding.

### 3. Global Planning & Local Avoidance: A* vs. Dijkstra and DWA vs. Pure-Pursuit
- **Point:** Pairing an admissible Euclidean A* global planner with a live-LiDAR Dynamic Window Approach (DWA) local controller cuts search cost nearly in half and avoids both static corners and moving obstacles with zero collisions.
- **Evidence:** Across 5 cross-arena planning queries on the reconstructed costmap, **A*** expanded **7,738.2** nodes on average (**42.26 ms**, **9.738 m** path) versus **16,688.2** nodes for **Dijkstra** (**62.89 ms**, **9.691 m** path), cutting expanded nodes by **53.63%** (**1.49x** faster). In end-to-end navigation with the patrolling corridor cart, **SLAM + A* + DWA** completed **9/9** waypoints in **44.75 s** with **0 collisions** (minimum surface clearance **3.79 cm**, mean clearance **41.10 cm**), whereas **Wheel Odometry + A* + Pure-Pursuit** stalled after **3/9** waypoints with **13 collision events**.
- **Explain:** A* uses the straight-line Euclidean distance heuristic to focus expansion toward the goal instead of flooding every room equally like Dijkstra. Locally, DWA samples feasible linear and angular velocities inside the robot's acceleration window, rolls out short circular arcs, and rejects any arc that comes too close to live 2D LiDAR points, including the moving warehouse cart.
- **Link:** Together, SLAM, Bayesian mapping, A*, and DWA form the complete perception-planning-control stack used on real indoor autonomous mobile robots.

![A* vs Dijkstra Inflated Costmap Search and DWA Dynamic Obstacle Avoidance](outputs/planner_and_dwa_avoidance.png)

---

## Verified Quantitative Benchmark Summary

All numbers below come directly from `outputs/benchmark_results.json` (seed `42`, `240 Hz` PyBullet physics, `20 Hz` control loop).

### Localization (28.09 m Multi-Room Loop)
| Method | 2D ATE RMSE (cm) | Max Pos Error (cm) | Final Drift (cm) | Heading RMSE (deg) |
|---|---:|---:|---:|---:|
| **2D LiDAR SLAM** | **3.64** | **7.01** | **3.47** | **0.53** |
| **Wheel Odometry (Dead Reckoning)** | 47.34 | 113.86 | 113.86 | 10.24 |
| **Reduction** | **-92.31%** | **-93.84%** | **-96.95%** | **-94.82%** |

### Bayesian Occupancy Mapping (0.05 m Resolution)
| Metric | Value |
|---|---:|
| Occupancy Accuracy | **95.15%** |
| Wall Precision | **99.79%** |
| Wall Recall | **94.43%** |
| Wall F1 Score | **97.04%** |
| Explored Interior Area | **99.43%** (32,201 cells) |

### Global Path Planning (5 Multi-Room Queries on Reconstructed Costmap)
| Planner | Mean Nodes Expanded | Mean Planning Time (ms) | Mean Path Length (m) |
|---|---:|---:|---:|
| **A* (Euclidean Heuristic)** | **7,738.2** | **42.26** | 9.738 |
| **Dijkstra** | 16,688.2 | 62.89 | 9.691 |
| **Improvement** | **-53.63% nodes** | **1.49x speedup** | Equivalent optimal path |

### End-to-End Autonomous Navigation (With Moving Corridor Obstacle)
| Stack | Waypoints Reached | Collisions | Min Clearance (cm) | Mean Clearance (cm) | Mission Time (s) |
|---|---:|---:|---:|---:|---:|
| **SLAM + A* + DWA** | **9 / 9** | **0** | **3.79** | **41.10** | **44.75** |
| **Odometry + A* + Pure-Pursuit** | 3 / 9 | 13 | -4.01 | 30.29 | 23.65 |

![4-Panel Quantitative Benchmark Summary](outputs/slam_nav_benchmark_summary.png)

---

## Repository Structure

```text
lidar-slam-nav-sim/
├── LICENSE
├── README.md
├── pyproject.toml
├── docs/
│   └── CONCEPTS_AND_MATH.md
├── scripts/
│   ├── run_benchmark.py
│   ├── generate_plots.py
│   └── render_demo_video.py
├── src/lidar_slam_nav/
│   ├── urdf/robot_urdf.py     # Procedural differential-drive robot URDF
│   ├── scene.py               # 240 Hz PyBullet multi-room arena, dynamic cart, noisy LiDAR & odometry
│   ├── mapping.py             # Bayesian log-odds occupancy grid, EDT costmap, GT evaluation
│   ├── slam.py                # Coarse-to-fine correlative + Gauss-Newton 2D scan-to-map SLAM
│   ├── planner.py             # 8-connected A* and Dijkstra planners + line-of-sight smoothing
│   ├── controller.py          # Vectorized DWA local planner and Pure-Pursuit baseline
│   ├── benchmark.py           # Deterministic seeded full-suite benchmark
│   ├── plotting.py            # Publication-quality Matplotlib figures
│   └── video.py               # 1280x720 split-screen H.264 demo renderer
├── tests/
│   └── test_slam_nav.py       # Pytest unit and integration test suite
└── outputs/
    ├── benchmark_results.json
    ├── slam_trajectory_and_map.png
    ├── planner_and_dwa_avoidance.png
    ├── slam_nav_benchmark_summary.png
    └── lidar_slam_nav_demo.mp4
```

---

## Quick Start

```bash
# Install dependencies in your Python 3.10+ environment
pip install -e ".[dev]"

# Run unit and integration tests
pytest -v

# Reproduce the full benchmark (writes outputs/benchmark_results.json)
python scripts/run_benchmark.py

# Regenerate all 3 benchmark plots
python scripts/generate_plots.py

# Render the 1280x720 split-screen demo video (requires ffmpeg on PATH)
python scripts/render_demo_video.py
```

---

## Technical Documentation & Licence

- Full mathematical derivations, STAR engineering story, and term-by-term glossary: [docs/CONCEPTS_AND_MATH.md](docs/CONCEPTS_AND_MATH.md)
- Released under the [MIT License](LICENSE) — Copyright (c) 2026 Aasutosh Verma.
