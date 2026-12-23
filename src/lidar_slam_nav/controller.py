"""Local trajectory control: Dynamic Window Approach (DWA) & Pure-Pursuit baseline."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .scene import LidarScan, wrap_angle


@dataclass(frozen=True)
class DWAConfig:
    """Kinematic limits, rollout horizon, and scoring weights for DWA."""

    v_min: float = 0.0
    v_max: float = 0.72
    w_max: float = 2.10
    a_v_max: float = 2.20
    a_w_max: float = 6.00
    dt_control: float = 0.05
    horizon_s: float = 0.85
    sim_dt: float = 0.085
    n_v_samples: int = 8
    n_w_samples: int = 19
    robot_radius: float = 0.21
    safety_margin: float = 0.055    # hard rejection below 0.265 m center-to-point
    clearance_cap: float = 0.75
    lookahead_dist: float = 0.90
    w_heading: float = 1.90
    w_progress: float = 3.10
    w_clearance: float = 1.65
    w_velocity: float = 1.15


@dataclass
class DWAResult:
    """Selected velocity command and candidate rollouts for visualization."""

    v: float
    omega: float
    best_traj: np.ndarray            # (T, 2) world coordinates
    candidate_trajs: list[np.ndarray]  # subset of feasible rollouts for HUD
    min_lidar_clearance: float
    used_recovery: bool


def select_lookahead_point(
    pose: np.ndarray, path: np.ndarray, lookahead_dist: float
) -> np.ndarray:
    """Find the lookahead target point along the global path ahead of the robot."""
    if len(path) == 0:
        return pose[:2].copy()
    if len(path) == 1:
        return path[0].copy()

    dists = np.hypot(path[:, 0] - pose[0], path[:, 1] - pose[1])
    nearest_idx = int(np.argmin(dists))

    for i in range(nearest_idx, len(path)):
        if dists[i] >= lookahead_dist:
            return path[i].copy()
    return path[-1].copy()


def lidar_to_world_points(pose: np.ndarray, scan: LidarScan) -> np.ndarray:
    """Convert valid LiDAR scan hits to 2D world coordinates (M, 2)."""
    valid = scan.valid & (scan.ranges > 0.16)
    if not np.any(valid):
        return np.zeros((0, 2), dtype=float)
    ang = pose[2] + scan.angles[valid]
    rng = scan.ranges[valid]
    return np.column_stack([pose[0] + rng * np.cos(ang), pose[1] + rng * np.sin(ang)])


class DWAController:
    """Vectorized Dynamic Window Approach local planner with live LiDAR obstacle avoidance."""

    def __init__(self, cfg: DWAConfig | None = None) -> None:
        self.cfg = cfg or DWAConfig()
        self.n_steps = max(2, int(round(self.cfg.horizon_s / self.cfg.sim_dt)))

    def compute_velocity(
        self,
        pose: np.ndarray,
        current_vel: tuple[float, float],
        global_path: np.ndarray,
        scan: LidarScan,
    ) -> DWAResult:
        """Compute safe, goal-directed (v, omega) within the dynamic window."""
        c = self.cfg
        v_cur, w_cur = float(current_vel[0]), float(current_vel[1])
        target = select_lookahead_point(pose, global_path, c.lookahead_dist)
        obs_pts = lidar_to_world_points(pose, scan)

        # Compute immediate surface clearance from live LiDAR
        if len(obs_pts) > 0:
            cur_d = np.hypot(obs_pts[:, 0] - pose[0], obs_pts[:, 1] - pose[1])
            min_cur_clear = float(np.min(cur_d)) - c.robot_radius
        else:
            min_cur_clear = 5.0

        # If target is behind robot by > 75 deg, rotate in place first
        angle_to_target = math.atan2(target[1] - pose[1], target[0] - pose[0])
        heading_err = wrap_angle(angle_to_target - pose[2])

        # Dynamic window bounds (evaluated over a 0.20 s actuation window for agile turns)
        dv = c.a_v_max * max(c.dt_control, 0.20)
        dw = c.a_w_max * max(c.dt_control, 0.22)
        v_lo = max(c.v_min, v_cur - dv)
        v_hi = min(c.v_max, v_cur + dv)
        w_lo = max(-c.w_max, w_cur - dw)
        w_hi = min(c.w_max, w_cur + dw)

        # Include v=0.0 so the robot can always stop/rotate in place if blocked
        vs = np.unique(np.concatenate(([0.0], np.linspace(v_lo, v_hi, c.n_v_samples))))
        ws = np.linspace(w_lo, w_hi, c.n_w_samples)
        vv, ww = np.meshgrid(vs, ws, indexing="ij")
        cand_v = vv.ravel()  # (K,)
        cand_w = ww.ravel()  # (K,)
        n_cand = len(cand_v)

        # Rollout circular-arc trajectories: shape (K, T)
        t_steps = (np.arange(1, self.n_steps + 1, dtype=float) * c.sim_dt)[None, :]  # (1, T)
        yaws = pose[2] + cand_w[:, None] * t_steps  # (K, T)

        # Exact arc integration (handles w ~ 0 cleanly)
        small_w = np.abs(cand_w) < 1e-4
        safe_w = np.where(small_w, 1.0, cand_w)[:, None]
        radius = cand_v[:, None] / safe_w
        dx_arc = radius * (np.sin(yaws) - math.sin(pose[2]))
        dy_arc = radius * (math.cos(pose[2]) - np.cos(yaws))
        dx_lin = (cand_v[:, None] * math.cos(pose[2])) * t_steps
        dy_lin = (cand_v[:, None] * math.sin(pose[2])) * t_steps

        traj_x = pose[0] + np.where(small_w[:, None], dx_lin, dx_arc)  # (K, T)
        traj_y = pose[1] + np.where(small_w[:, None], dy_lin, dy_arc)  # (K, T)

        # Distance to closest live LiDAR obstacle along each rollout
        hard_radius = c.robot_radius + c.safety_margin
        if len(obs_pts) > 0:
            # Filter nearby obstacles within max possible travel + clearance cap
            near_mask = (
                np.hypot(obs_pts[:, 0] - pose[0], obs_pts[:, 1] - pose[1])
                <= (c.v_max * c.horizon_s + c.clearance_cap + 0.35)
            )
            near_obs = obs_pts[near_mask]
        else:
            near_obs = np.zeros((0, 2), dtype=float)

        if len(near_obs) > 0:
            # Subsample dense obstacle points slightly if > 120 for speed
            if len(near_obs) > 120:
                near_obs = near_obs[::2]
            # (K, T, 1) - (1, 1, M) -> min over (T, M)
            dx_o = traj_x[:, :, None] - near_obs[None, None, :, 0]
            dy_o = traj_y[:, :, None] - near_obs[None, None, :, 1]
            dist_o = np.hypot(dx_o, dy_o)
            min_dist_center = np.min(dist_o, axis=(1, 2))  # (K,)
            end_dist_center = np.min(dist_o[:, -1, :], axis=1)  # (K,)
            cur_dist_center = float(np.min(np.hypot(near_obs[:, 0] - pose[0], near_obs[:, 1] - pose[1])))
        else:
            min_dist_center = np.full(n_cand, 3.0, dtype=float)
            end_dist_center = np.full(n_cand, 3.0, dtype=float)
            cur_dist_center = 3.0

        # Feasible candidates: clear of hard_radius, pure rotation (v == 0),
        # or (if currently inside safety band) moving strictly away from the obstacle
        pulling_away = (
            (cur_dist_center <= hard_radius)
            & (min_dist_center >= cur_dist_center - 0.004)
            & (end_dist_center > cur_dist_center + 0.025)
        )
        feasible = (min_dist_center > hard_radius) | (cand_v < 1e-3) | pulling_away

        # Score feasible candidates
        end_x = traj_x[:, -1]
        end_y = traj_y[:, -1]
        end_yaw = yaws[:, -1]

        dist_now = math.hypot(target[0] - pose[0], target[1] - pose[1])
        dist_end = np.hypot(target[0] - end_x, target[1] - end_y)
        progress = (dist_now - dist_end) / max(c.v_max * c.horizon_s, 1e-3)

        goal_ang_end = np.arctan2(target[1] - end_y, target[0] - end_x)
        ang_diff = np.abs(np.arctan2(np.sin(goal_ang_end - end_yaw), np.cos(goal_ang_end - end_yaw)))
        heading_score = (math.pi - ang_diff) / math.pi

        surface_clear = np.clip(min_dist_center - c.robot_radius, 0.0, c.clearance_cap)
        clearance_score = surface_clear / c.clearance_cap
        vel_score = cand_v / max(c.v_max, 1e-3)

        # Strongly discourage stalling at (v=0, w~0) when robot can turn or advance
        zero_pen = np.where((cand_v < 1e-3) & (np.abs(cand_w) < 0.25), -2.5, 0.0)
        # If target is significantly off-axis, reward turning toward target
        if abs(heading_err) > 0.95:
            turn_align = np.where(np.sign(cand_w) == np.sign(heading_err), 0.85, -0.65)
        else:
            turn_align = 0.0

        total_score = (
            c.w_heading * heading_score
            + c.w_progress * progress
            + c.w_clearance * clearance_score
            + c.w_velocity * vel_score
            + zero_pen
            + turn_align
        )
        total_score = np.where(feasible, total_score, -1e9)

        best_idx = int(np.argmax(total_score))
        used_recovery = False

        if total_score[best_idx] < -1e8:
            # Recovery: rotate in place toward the more open side
            used_recovery = True
            best_v = 0.0
            best_w = 0.9 if heading_err >= 0.0 else -0.9
            best_traj = np.tile(pose[:2], (self.n_steps, 1))
        else:
            best_v = float(cand_v[best_idx])
            best_w = float(cand_w[best_idx])
            best_traj = np.column_stack([traj_x[best_idx], traj_y[best_idx]])

        # Keep up to 14 evenly spaced feasible candidate trajectories for visualization
        feas_idx = np.flatnonzero(feasible & (cand_v > 0.05))
        cand_vis: list[np.ndarray] = []
        if len(feas_idx) > 0:
            pick = feas_idx[np.linspace(0, len(feas_idx) - 1, min(14, len(feas_idx)), dtype=int)]
            for idx in pick:
                cand_vis.append(np.column_stack([traj_x[idx], traj_y[idx]]))

        return DWAResult(
            v=best_v,
            omega=best_w,
            best_traj=best_traj,
            candidate_trajs=cand_vis,
            min_lidar_clearance=min_cur_clear,
            used_recovery=used_recovery,
        )


class PurePursuitController:
    """Classical Pure-Pursuit path tracker (no live dynamic obstacle avoidance)."""

    def __init__(
        self,
        lookahead_dist: float = 0.70,
        v_nominal: float = 0.54,
        w_max: float = 1.85,
    ) -> None:
        self.lookahead_dist = lookahead_dist
        self.v_nominal = v_nominal
        self.w_max = w_max

    def compute_velocity(
        self, pose: np.ndarray, global_path: np.ndarray
    ) -> tuple[float, float]:
        """Compute (v, omega) tracking the lookahead point on the global path."""
        target = select_lookahead_point(pose, global_path, self.lookahead_dist)
        dx = float(target[0] - pose[0])
        dy = float(target[1] - pose[1])
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return 0.0, 0.0

        angle_to_target = math.atan2(dy, dx)
        alpha = wrap_angle(angle_to_target - float(pose[2]))

        if abs(alpha) > 1.15:
            return 0.08, float(np.clip(1.6 * alpha, -self.w_max, self.w_max))

        curvature = 2.0 * math.sin(alpha) / max(dist, 0.25)
        v = self.v_nominal * max(0.35, math.cos(0.75 * alpha))
        omega = float(np.clip(v * curvature, -self.w_max, self.w_max))
        return float(v), omega
