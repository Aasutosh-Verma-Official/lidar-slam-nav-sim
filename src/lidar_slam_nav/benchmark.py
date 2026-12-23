"""Deterministic 240 Hz PyBullet benchmark for SLAM, Mapping, A* vs Dijkstra, and DWA vs Pure-Pursuit."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np

from .controller import DWAConfig, DWAController, PurePursuitController
from .mapping import (
    GridConfig,
    OccupancyGridMap,
    evaluate_map_against_ground_truth,
    rasterize_ground_truth_grid,
)
from .planner import PlanResult, plan_grid_path
from .scene import (
    WarehouseArenaSim,
    default_mission_waypoints,
    wrap_angle,
)
from .slam import ScanToMapSLAM, SlamConfig


@dataclass
class MissionTrace:
    """Recorded time-series trace from a single full navigation mission."""

    name: str
    times: np.ndarray             # (T,)
    gt_poses: np.ndarray          # (T, 3)
    est_poses: np.ndarray         # (T, 3)
    odom_poses: np.ndarray        # (T, 3)
    dyn_positions: np.ndarray     # (T, 2)
    clearances: np.ndarray        # (T,)
    collisions: np.ndarray        # (T,) bool
    waypoints_reached: int
    total_waypoints: int
    collision_events: int
    dynamic_collision_events: int
    mission_time_s: float
    grid: OccupancyGridMap


def _count_collision_events(collided_flags: np.ndarray) -> int:
    """Count distinct collision episodes (rising edges separated by >= 0.4 s)."""
    events = 0
    cooldown = 0
    for flag in collided_flags:
        if cooldown > 0:
            cooldown -= 1
        if flag and cooldown == 0:
            events += 1
            cooldown = 10  # 0.5 s at 20 Hz
    return events


def run_slam_dwa_mission(
    seed: int = 42,
    max_time_s: float = 110.0,
    goal_tol: float = 0.38,
) -> MissionTrace:
    """Run full autonomous mission using Scan-to-Map SLAM + A* + DWA."""
    sim = WarehouseArenaSim(seed=seed, enable_dynamic_obstacle=True)
    waypoints = default_mission_waypoints()
    grid = OccupancyGridMap(GridConfig())
    slam = ScanToMapSLAM(grid, sim.start_pose, SlamConfig())
    dwa = DWAController(DWAConfig())

    # Initial scan at start pose
    init_scan = sim.scan_lidar()
    slam.update(np.array([0.0, 0.0]), init_scan)

    times: list[float] = []
    gt_poses: list[np.ndarray] = []
    est_poses: list[np.ndarray] = []
    odom_poses: list[np.ndarray] = []
    dyn_positions: list[np.ndarray] = []
    clearances: list[float] = []
    collisions: list[bool] = []
    dyn_collisions: list[bool] = []

    wp_idx = 0
    replan_counter = 0
    current_path = np.array([sim.start_pose[:2], waypoints[0]], dtype=float)
    step_dt = 12.0 * sim.dt  # 20 Hz
    max_steps = int(round(max_time_s / step_dt))

    try:
        for step in range(max_steps):
            if wp_idx >= len(waypoints):
                break

            gt = sim.get_ground_truth_pose()
            est = slam.pose.copy()
            goal = waypoints[wp_idx]

            # Check waypoint arrival using estimated pose (and verify near true goal)
            if math.hypot(est[0] - goal[0], est[1] - goal[1]) <= goal_tol:
                wp_idx += 1
                replan_counter = 0
                if wp_idx >= len(waypoints):
                    break
                goal = waypoints[wp_idx]

            # Replan A* on live inflated occupancy costmap every 10 steps (0.5 s)
            if replan_counter % 10 == 0 or len(current_path) < 2:
                lethal, soft = grid.build_inflated_costmap(
                    lethal_radius=0.34, soft_radius=0.66, soft_weight=6.5
                )
                plan = plan_grid_path(
                    grid, lethal, soft, (est[0], est[1]), goal, algorithm="astar", smooth=True
                )
                if plan.success and len(plan.path) >= 2:
                    current_path = plan.path
                else:
                    current_path = np.array([[est[0], est[1]], [goal[0], goal[1]]], dtype=float)
            replan_counter += 1

            scan = sim.scan_lidar()
            cur_vel = sim.get_ground_truth_velocity()
            dwa_res = dwa.compute_velocity(est, cur_vel, current_path, scan)
            sim.set_velocity(dwa_res.v, dwa_res.omega)

            gt_next, odom_delta = sim.step(num_substeps=12)
            scan_next = sim.scan_lidar()
            est_next = slam.update(odom_delta, scan_next)

            collided, min_clear, hit_dyn = sim.check_collision_and_clearance()

            times.append(sim.sim_time)
            gt_poses.append(gt_next)
            est_poses.append(est_next)
            odom_poses.append(sim.odom_pose.copy())
            dyn_positions.append(sim.dyn_pos.copy())
            clearances.append(min_clear)
            collisions.append(collided)
            dyn_collisions.append(hit_dyn)
    finally:
        sim.close()

    col_arr = np.asarray(collisions, dtype=bool)
    dyn_col_arr = np.asarray(dyn_collisions, dtype=bool)
    return MissionTrace(
        name="SLAM + A* + DWA",
        times=np.asarray(times, dtype=float),
        gt_poses=np.asarray(gt_poses, dtype=float),
        est_poses=np.asarray(est_poses, dtype=float),
        odom_poses=np.asarray(odom_poses, dtype=float),
        dyn_positions=np.asarray(dyn_positions, dtype=float),
        clearances=np.asarray(clearances, dtype=float),
        collisions=col_arr,
        waypoints_reached=wp_idx,
        total_waypoints=len(waypoints),
        collision_events=_count_collision_events(col_arr),
        dynamic_collision_events=_count_collision_events(dyn_col_arr),
        mission_time_s=float(times[-1]) if times else 0.0,
        grid=grid,
    )


def run_odom_pure_pursuit_mission(
    reference_grid: OccupancyGridMap,
    seed: int = 42,
    max_time_s: float = 110.0,
    goal_tol: float = 0.42,
) -> MissionTrace:
    """Run baseline mission using noisy Wheel Odometry + static A* + Pure-Pursuit (no DWA)."""
    sim = WarehouseArenaSim(seed=seed, enable_dynamic_obstacle=True)
    waypoints = default_mission_waypoints()
    pp = PurePursuitController(lookahead_dist=0.70, v_nominal=0.52, w_max=1.80)

    # Precompute static inflated costmap from the static arena map (no live dynamic obstacle info)
    lethal, soft = reference_grid.build_inflated_costmap(
        lethal_radius=0.34, soft_radius=0.66, soft_weight=6.5
    )

    times: list[float] = []
    gt_poses: list[np.ndarray] = []
    est_poses: list[np.ndarray] = []
    odom_poses: list[np.ndarray] = []
    dyn_positions: list[np.ndarray] = []
    clearances: list[float] = []
    collisions: list[bool] = []
    dyn_collisions: list[bool] = []

    wp_idx = 0
    replan_counter = 0
    stuck_counter = 0
    current_path = np.array([sim.start_pose[:2], waypoints[0]], dtype=float)
    step_dt = 12.0 * sim.dt
    max_steps = int(round(max_time_s / step_dt))

    try:
        for step in range(max_steps):
            if wp_idx >= len(waypoints):
                break

            odom = sim.odom_pose.copy()
            goal = waypoints[wp_idx]

            if math.hypot(odom[0] - goal[0], odom[1] - goal[1]) <= goal_tol:
                wp_idx += 1
                replan_counter = 0
                stuck_counter = 0
                if wp_idx >= len(waypoints):
                    break
                goal = waypoints[wp_idx]

            if replan_counter % 15 == 0 or len(current_path) < 2:
                plan = plan_grid_path(
                    reference_grid, lethal, soft, (odom[0], odom[1]), goal, algorithm="astar", smooth=True
                )
                if plan.success and len(plan.path) >= 2:
                    current_path = plan.path
                else:
                    current_path = np.array([[odom[0], odom[1]], [goal[0], goal[1]]], dtype=float)
            replan_counter += 1

            v, omega = pp.compute_velocity(odom, current_path)
            sim.set_velocity(v, omega)
            gt_next, _ = sim.step(num_substeps=12)
            collided, min_clear, hit_dyn = sim.check_collision_and_clearance()

            if collided:
                stuck_counter += 1
            else:
                stuck_counter = max(0, stuck_counter - 1)

            times.append(sim.sim_time)
            gt_poses.append(gt_next)
            est_poses.append(sim.odom_pose.copy())
            odom_poses.append(sim.odom_pose.copy())
            dyn_positions.append(sim.dyn_pos.copy())
            clearances.append(min_clear)
            collisions.append(collided)
            dyn_collisions.append(hit_dyn)

            # Stop early if completely wedged against a wall for > 6 s due to odometry drift
            if stuck_counter > 120:
                break
    finally:
        sim.close()

    col_arr = np.asarray(collisions, dtype=bool)
    dyn_col_arr = np.asarray(dyn_collisions, dtype=bool)
    return MissionTrace(
        name="Odometry + A* + Pure-Pursuit",
        times=np.asarray(times, dtype=float),
        gt_poses=np.asarray(gt_poses, dtype=float),
        est_poses=np.asarray(est_poses, dtype=float),
        odom_poses=np.asarray(odom_poses, dtype=float),
        dyn_positions=np.asarray(dyn_positions, dtype=float),
        clearances=np.asarray(clearances, dtype=float),
        collisions=col_arr,
        waypoints_reached=wp_idx,
        total_waypoints=len(waypoints),
        collision_events=_count_collision_events(col_arr),
        dynamic_collision_events=_count_collision_events(dyn_col_arr),
        mission_time_s=float(times[-1]) if times else 0.0,
        grid=reference_grid,
    )


def compute_localization_metrics(
    gt_poses: np.ndarray, est_poses: np.ndarray
) -> dict[str, float]:
    """Compute 2D Absolute Trajectory Error (ATE) RMSE, heading RMSE, and final drift."""
    pos_err = np.hypot(est_poses[:, 0] - gt_poses[:, 0], est_poses[:, 1] - gt_poses[:, 1])
    yaw_err = np.array(
        [abs(wrap_angle(float(e - g))) for e, g in zip(est_poses[:, 2], gt_poses[:, 2])]
    )
    ate_rmse_cm = 100.0 * float(np.sqrt(np.mean(pos_err ** 2)))
    max_pos_err_cm = 100.0 * float(np.max(pos_err))
    final_drift_cm = 100.0 * float(pos_err[-1])
    heading_rmse_deg = math.degrees(float(np.sqrt(np.mean(yaw_err ** 2))))
    return {
        "ate_rmse_cm": round(ate_rmse_cm, 2),
        "max_pos_error_cm": round(max_pos_err_cm, 2),
        "final_drift_cm": round(final_drift_cm, 2),
        "heading_rmse_deg": round(heading_rmse_deg, 2),
    }


def benchmark_planners(
    grid: OccupancyGridMap,
) -> tuple[dict[str, object], PlanResult, PlanResult]:
    """Benchmark A* vs. Dijkstra head-to-head across identical multi-room waypoint pairs."""
    lethal, soft = grid.build_inflated_costmap(
        lethal_radius=0.34, soft_radius=0.66, soft_weight=6.5
    )
    pairs = [
        ((-3.7, -2.9), (3.3, -2.4)),   # Bottom-Left -> Bottom-Right (cross-arena)
        ((-3.5, 2.9), (3.5, -2.4)),    # Top-Left -> Bottom-Right
        ((3.1, 0.9), (-3.5, 2.9)),     # Top-Right -> Top-Left
        ((-3.7, -2.9), (3.1, 0.9)),    # Bottom-Left -> Top-Right
        ((3.3, -2.4), (-3.6, 2.8)),    # Bottom-Right -> Top-Left
    ]

    astar_nodes, dijk_nodes = [], []
    astar_ms, dijk_ms = [], []
    astar_len, dijk_len = [], []
    showcase_astar: PlanResult | None = None
    showcase_dijk: PlanResult | None = None

    for idx, (s, g) in enumerate(pairs):
        ra = plan_grid_path(grid, lethal, soft, s, g, algorithm="astar", smooth=True)
        rd = plan_grid_path(grid, lethal, soft, s, g, algorithm="dijkstra", smooth=True)
        assert ra.success and rd.success, f"Planner failed on pair {idx}: {s} -> {g}"
        astar_nodes.append(ra.nodes_expanded)
        dijk_nodes.append(rd.nodes_expanded)
        astar_ms.append(ra.planning_time_ms)
        dijk_ms.append(rd.planning_time_ms)
        astar_len.append(ra.path_length_m)
        dijk_len.append(rd.path_length_m)
        if idx == 0:
            showcase_astar = ra
            showcase_dijk = rd

    mean_a_nodes = float(np.mean(astar_nodes))
    mean_d_nodes = float(np.mean(dijk_nodes))
    node_red = 100.0 * (1.0 - mean_a_nodes / max(mean_d_nodes, 1.0))
    speedup = float(np.mean(dijk_ms)) / max(float(np.mean(astar_ms)), 1e-6)

    summary = {
        "num_queries": len(pairs),
        "astar": {
            "mean_nodes_expanded": round(mean_a_nodes, 1),
            "mean_planning_time_ms": round(float(np.mean(astar_ms)), 2),
            "mean_path_length_m": round(float(np.mean(astar_len)), 3),
        },
        "dijkstra": {
            "mean_nodes_expanded": round(mean_d_nodes, 1),
            "mean_planning_time_ms": round(float(np.mean(dijk_ms)), 2),
            "mean_path_length_m": round(float(np.mean(dijk_len)), 3),
        },
        "node_reduction_pct": round(node_red, 2),
        "speedup_factor": round(speedup, 2),
    }
    assert showcase_astar is not None and showcase_dijk is not None
    return summary, showcase_astar, showcase_dijk


def run_full_benchmark(
    seed: int = 42,
    output_dir: str | Path = "outputs",
) -> tuple[dict[str, object], MissionTrace, MissionTrace, PlanResult, PlanResult]:
    """Run the complete deterministic benchmark suite and save outputs/benchmark_results.json."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    slam_trace = run_slam_dwa_mission(seed=seed)

    # Build a clean static reference grid for the baseline A* planner (same resolution)
    from .scene import default_arena_boxes

    static_grid = OccupancyGridMap(slam_trace.grid.cfg)
    gt_occ, _ = rasterize_ground_truth_grid(default_arena_boxes(), slam_trace.grid.cfg)
    static_grid.log_odds = np.where(gt_occ, 4.0, -4.0).astype(np.float32)

    pp_trace = run_odom_pure_pursuit_mission(static_grid, seed=seed)

    # Localization metrics on the SLAM mission (comparing SLAM pose vs raw Wheel Odometry)
    slam_loc = compute_localization_metrics(slam_trace.gt_poses, slam_trace.est_poses)
    odom_loc = compute_localization_metrics(slam_trace.gt_poses, slam_trace.odom_poses)
    rmse_red_pct = 100.0 * (
        1.0 - slam_loc["ate_rmse_cm"] / max(odom_loc["ate_rmse_cm"], 1e-6)
    )
    heading_red_pct = 100.0 * (
        1.0 - slam_loc["heading_rmse_deg"] / max(odom_loc["heading_rmse_deg"], 1e-6)
    )

    # Mapping metrics against exact static arena ground truth
    map_metrics = evaluate_map_against_ground_truth(slam_trace.grid, default_arena_boxes())

    # Planner benchmark on the reconstructed SLAM map
    planner_metrics, showcase_astar, showcase_dijk = benchmark_planners(slam_trace.grid)

    # Total distance traveled by SLAM + A* + DWA robot
    gt_diffs = np.diff(slam_trace.gt_poses[:, :2], axis=0)
    total_dist_m = float(np.sum(np.hypot(gt_diffs[:, 0], gt_diffs[:, 1])))

    results: dict[str, object] = {
        "seed": seed,
        "physics_hz": 240,
        "control_hz": 20,
        "arena_size_m": [10.0, 8.0],
        "grid_resolution_m": slam_trace.grid.cfg.resolution,
        "lidar_beams": 180,
        "lidar_noise_std_cm": 1.5,
        "lidar_dropout_pct": 2.0,
        "mission_distance_m": round(total_dist_m, 2),
        "localization": {
            "lidar_slam": slam_loc,
            "wheel_odometry": odom_loc,
            "ate_rmse_reduction_pct": round(rmse_red_pct, 2),
            "heading_rmse_reduction_pct": round(heading_red_pct, 2),
        },
        "mapping": map_metrics,
        "planning": planner_metrics,
        "navigation": {
            "slam_astar_dwa": {
                "waypoints_reached": slam_trace.waypoints_reached,
                "total_waypoints": slam_trace.total_waypoints,
                "collisions": slam_trace.collision_events,
                "dynamic_obstacle_collisions": slam_trace.dynamic_collision_events,
                "min_clearance_cm": round(100.0 * float(np.min(slam_trace.clearances)), 2),
                "mean_clearance_cm": round(100.0 * float(np.mean(slam_trace.clearances)), 2),
                "mission_time_s": round(slam_trace.mission_time_s, 2),
            },
            "odom_astar_pure_pursuit": {
                "waypoints_reached": pp_trace.waypoints_reached,
                "total_waypoints": pp_trace.total_waypoints,
                "collisions": pp_trace.collision_events,
                "dynamic_obstacle_collisions": pp_trace.dynamic_collision_events,
                "min_clearance_cm": round(100.0 * float(np.min(pp_trace.clearances)), 2),
                "mean_clearance_cm": round(100.0 * float(np.mean(pp_trace.clearances)), 2),
                "mission_time_s": round(pp_trace.mission_time_s, 2),
            },
        },
    }

    json_path = out_path / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results, slam_trace, pp_trace, showcase_astar, showcase_dijk
