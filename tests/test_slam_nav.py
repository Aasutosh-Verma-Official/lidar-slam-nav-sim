"""Unit and integration tests for lidar-slam-nav-sim."""

from __future__ import annotations

import math
import numpy as np
import pytest

from lidar_slam_nav.controller import DWAConfig, DWAController, PurePursuitController
from lidar_slam_nav.mapping import (
    GridConfig,
    OccupancyGridMap,
    bresenham_line,
    evaluate_map_against_ground_truth,
    rasterize_ground_truth_grid,
)
from lidar_slam_nav.planner import plan_grid_path
from lidar_slam_nav.scene import LidarScan, WarehouseArenaSim, default_arena_boxes
from lidar_slam_nav.slam import ScanToMapSLAM, SlamConfig
from lidar_slam_nav.urdf.robot_urdf import build_diff_drive_urdf


def test_bresenham_line_endpoints_and_continuity() -> None:
    xs, ys = bresenham_line(2, 3, 10, 7)
    assert xs[0] == 2 and ys[0] == 3
    assert xs[-1] == 10 and ys[-1] == 7
    # 8-connected continuity
    assert np.all(np.abs(np.diff(xs)) <= 1)
    assert np.all(np.abs(np.diff(ys)) <= 1)


def test_bayesian_log_odds_updates_free_and_occupied() -> None:
    grid = OccupancyGridMap(GridConfig(x_min=-2.0, x_max=2.0, y_min=-2.0, y_max=2.0, resolution=0.1))
    pose = np.array([0.0, 0.0, 0.0])
    angles = np.array([0.0])
    ranges = np.array([1.0])
    valid = np.array([True])

    for _ in range(3):
        grid.update_scan(pose, angles, ranges, valid)

    ix_free, iy_free = grid.world_to_grid(0.5, 0.0)
    ix_occ, iy_occ = grid.world_to_grid(1.0, 0.0)
    assert grid.free_mask()[iy_free, ix_free]
    assert grid.occupied_mask()[iy_occ, ix_occ]
    assert grid.probability_grid()[iy_occ, ix_occ] > 0.75
    assert grid.probability_grid()[iy_free, ix_free] < 0.25


def test_inflated_costmap_clearance_and_soft_decay() -> None:
    grid = OccupancyGridMap(GridConfig(x_min=-2.0, x_max=2.0, y_min=-2.0, y_max=2.0, resolution=0.05))
    ix0, iy0 = grid.world_to_grid(0.0, 0.0)
    grid.log_odds[iy0, ix0] = 3.0  # single occupied cell at origin

    lethal, soft = grid.build_inflated_costmap(lethal_radius=0.30, soft_radius=0.60, soft_weight=5.0)
    ix_in, iy_in = grid.world_to_grid(0.20, 0.0)
    ix_mid, iy_mid = grid.world_to_grid(0.45, 0.0)
    ix_far, iy_far = grid.world_to_grid(1.00, 0.0)

    assert lethal[iy_in, ix_in]
    assert not lethal[iy_mid, ix_mid] and soft[iy_mid, ix_mid] > 0.0
    assert not lethal[iy_far, ix_far] and soft[iy_far, ix_far] == 0.0


def test_scan_to_map_slam_recovers_shifted_and_rotated_pose() -> None:
    # Build a synthetic rectangular room map
    cfg = GridConfig(x_min=-4.0, x_max=4.0, y_min=-4.0, y_max=4.0, resolution=0.05)
    grid = OccupancyGridMap(cfg)
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)

    def synth_room_scan(pose: np.ndarray) -> LidarScan:
        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        ranges = np.empty_like(angles)
        for i, a in enumerate(angles):
            wa = ryaw + float(a)
            ca, sa = math.cos(wa), math.sin(wa)
            ts = []
            if abs(ca) > 1e-6:
                for wx in (-2.5, 2.5):
                    t = (wx - rx) / ca
                    if t > 0.1:
                        ts.append(t)
            if abs(sa) > 1e-6:
                for wy in (-2.0, 2.0):
                    t = (wy - ry) / sa
                    if t > 0.1:
                        ts.append(t)
            ranges[i] = min(ts) if ts else 6.0
        return LidarScan(angles=angles, ranges=ranges, valid=ranges < 5.9, raw_ranges=ranges.copy())

    true_init = np.array([0.0, 0.0, 0.0])
    slam = ScanToMapSLAM(grid, (0.0, 0.0, 0.0), SlamConfig())
    # Integrate reference scan 3 times to build strong walls
    ref_scan = synth_room_scan(true_init)
    for _ in range(3):
        grid.update_scan(true_init, ref_scan.angles, ref_scan.ranges, ref_scan.valid)
    slam._initialized = True

    true_pose = np.array([0.35, -0.25, 0.18])
    noisy_pred = true_pose + np.array([-0.10, 0.09, -0.06])
    test_scan = synth_room_scan(true_pose)

    recovered = slam.match_scan(noisy_pred, test_scan)
    pos_err = math.hypot(recovered[0] - true_pose[0], recovered[1] - true_pose[1])
    yaw_err = abs(recovered[2] - true_pose[2])
    assert pos_err < 0.055, f"Expected < 5.5 cm (~1 grid cell) position error, got {pos_err*100:.2f} cm"
    assert yaw_err < 0.025, f"Expected < 1.4 deg yaw error, got {math.degrees(yaw_err):.2f} deg"


def test_astar_vs_dijkstra_optimality_and_node_reduction() -> None:
    cfg = GridConfig()
    grid = OccupancyGridMap(cfg)
    gt_occ, _ = rasterize_ground_truth_grid(default_arena_boxes(), cfg)
    grid.log_odds = np.where(gt_occ, 4.0, -4.0).astype(np.float32)
    lethal, soft = grid.build_inflated_costmap(lethal_radius=0.34, soft_radius=0.66, soft_weight=6.5)

    ra = plan_grid_path(grid, lethal, soft, (-3.7, -2.9), (3.3, -2.4), algorithm="astar", smooth=True)
    rd = plan_grid_path(grid, lethal, soft, (-3.7, -2.9), (3.3, -2.4), algorithm="dijkstra", smooth=True)

    assert ra.success and rd.success
    assert ra.nodes_expanded < rd.nodes_expanded
    # Both produce near-identical optimal path lengths
    assert abs(ra.path_length_m - rd.path_length_m) < 0.35


def test_dwa_velocity_bounds_and_obstacle_rejection() -> None:
    cfg = DWAConfig()
    dwa = DWAController(cfg)
    pose = np.array([0.0, 0.0, 0.0])
    path = np.array([[0.0, 0.0], [2.0, 0.0]])

    # Place a wall directly 0.36 m ahead in the forward cone
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    ranges = np.full_like(angles, 5.0)
    front_cone = np.abs(angles) < 0.45
    ranges[front_cone] = 0.36
    scan = LidarScan(angles=angles, ranges=ranges, valid=ranges < 4.9, raw_ranges=ranges.copy())

    res = dwa.compute_velocity(pose, (0.3, 0.0), path, scan)
    assert cfg.v_min <= res.v <= cfg.v_max
    assert -cfg.w_max <= res.omega <= cfg.w_max
    # DWA must turn away or slow down rather than driving straight into the 0.36 m wall
    assert abs(res.omega) > 0.2 or res.v < 0.15


def test_pure_pursuit_basic_steering() -> None:
    pp = PurePursuitController()
    v, w = pp.compute_velocity(np.array([0.0, 0.0, 0.0]), np.array([[0.0, 0.0], [1.0, 0.8]]))
    assert v > 0.0
    assert w > 0.0  # target is to the left -> positive yaw rate


def test_urdf_xml_and_pybullet_lidar_smoke() -> None:
    xml = build_diff_drive_urdf()
    assert "<robot name=" in xml and "left_wheel_joint" in xml and "right_wheel_joint" in xml

    sim = WarehouseArenaSim(seed=7, enable_dynamic_obstacle=True)
    try:
        scan = sim.scan_lidar()
        assert len(scan.ranges) == 180
        assert np.any(scan.valid)
        sim.set_velocity(0.4, 0.2)
        gt, odom_delta = sim.step(num_substeps=12)
        assert gt.shape == (3,) and odom_delta.shape == (2,)
        collided, clearance, _ = sim.check_collision_and_clearance()
        assert not collided
        assert clearance > 0.1
    finally:
        sim.close()


def test_ground_truth_map_evaluator_perfect_grid() -> None:
    cfg = GridConfig()
    grid = OccupancyGridMap(cfg)
    boxes = default_arena_boxes()
    gt_occ, _ = rasterize_ground_truth_grid(boxes, cfg)
    grid.log_odds = np.where(gt_occ, 4.0, -4.0).astype(np.float32)
    metrics = evaluate_map_against_ground_truth(grid, boxes)
    assert metrics["occupancy_accuracy_pct"] == 100.0
    assert metrics["wall_f1_pct"] == 100.0
