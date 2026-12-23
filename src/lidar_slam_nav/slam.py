"""From-scratch 2D LiDAR Scan-to-Map SLAM (correlative search + Gauss-Newton refinement)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .mapping import OccupancyGridMap
from .scene import LidarScan, wrap_angle


@dataclass(frozen=True)
class SlamConfig:
    """Tuning parameters for 2D scan-to-map LiDAR SLAM."""

    # Coarse correlative grid search around odometry prediction
    coarse_xy_range: float = 0.16
    coarse_xy_step: float = 0.04
    coarse_yaw_range: float = 0.10
    coarse_yaw_step: float = 0.025
    # Fine correlative grid search around coarse optimum
    fine_xy_range: float = 0.04
    fine_xy_step: float = 0.01
    fine_yaw_range: float = 0.024
    fine_yaw_step: float = 0.006
    # Gauss-Newton sub-cell refinement iterations
    gn_iterations: int = 5
    # Mild odometry prior penalties to regularize featureless segments
    prior_xy_weight: float = 0.20
    prior_yaw_weight: float = 0.35
    # Key-frame thresholds for map integration
    keyframe_dist: float = 0.12
    keyframe_yaw: float = 0.12
    # Subsample factor for scan matching speed (1 = use all valid beams)
    beam_stride: int = 1


class ScanToMapSLAM:
    """Real-time 2D LiDAR scan-to-map SLAM fusing noisy wheel odometry and occupancy mapping."""

    def __init__(
        self,
        grid: OccupancyGridMap,
        init_pose: tuple[float, float, float],
        cfg: SlamConfig | None = None,
    ) -> None:
        self.grid = grid
        self.cfg = cfg or SlamConfig()
        self.pose = np.array(init_pose, dtype=float)
        self._last_kf_pose = self.pose.copy()
        self._initialized = False
        self.keyframe_count = 0

        # Precompute search offset grids
        self._coarse_dx = np.arange(
            -self.cfg.coarse_xy_range,
            self.cfg.coarse_xy_range + 1e-9,
            self.cfg.coarse_xy_step,
        )
        self._coarse_dy = self._coarse_dx.copy()
        self._coarse_dyaw = np.arange(
            -self.cfg.coarse_yaw_range,
            self.cfg.coarse_yaw_range + 1e-9,
            self.cfg.coarse_yaw_step,
        )

        self._fine_dx = np.arange(
            -self.cfg.fine_xy_range,
            self.cfg.fine_xy_range + 1e-9,
            self.cfg.fine_xy_step,
        )
        self._fine_dy = self._fine_dx.copy()
        self._fine_dyaw = np.arange(
            -self.cfg.fine_yaw_range,
            self.cfg.fine_yaw_range + 1e-9,
            self.cfg.fine_yaw_step,
        )

    def predict(self, odom_delta: np.ndarray) -> np.ndarray:
        """Apply differential-drive odometry increment [ds, dtheta] to current SLAM pose."""
        ds, dtheta = float(odom_delta[0]), float(odom_delta[1])
        mid_yaw = self.pose[2] + 0.5 * dtheta
        pred = np.array(
            [
                self.pose[0] + ds * math.cos(mid_yaw),
                self.pose[1] + ds * math.sin(mid_yaw),
                wrap_angle(self.pose[2] + dtheta),
            ],
            dtype=float,
        )
        return pred

    def _correlative_search(
        self,
        lfield: np.ndarray,
        center_pose: np.ndarray,
        prior_pose: np.ndarray,
        pts_local: np.ndarray,
        dx_arr: np.ndarray,
        dy_arr: np.ndarray,
        dyaw_arr: np.ndarray,
    ) -> np.ndarray:
        """Vectorized 3D correlative scan-to-map search over (dx, dy, dyaw)."""
        h, w = lfield.shape
        x_min = self.grid.cfg.x_min
        y_min = self.grid.cfg.y_min
        inv_res = 1.0 / self.grid.cfg.resolution

        px_loc = pts_local[:, 0]
        py_loc = pts_local[:, 1]
        n_pts = float(len(px_loc))

        best_score = -1e18
        best_pose = center_pose.copy()

        # Precompute xy grid offsets
        gx_off, gy_off = np.meshgrid(dx_arr, dy_arr, indexing="ij")
        gx_flat = gx_off.ravel()  # (M,)
        gy_flat = gy_off.ravel()  # (M,)

        cand_x = center_pose[0] + gx_flat  # (M,)
        cand_y = center_pose[1] + gy_flat  # (M,)

        # Prior penalty for xy candidates
        xy_pen = self.cfg.prior_xy_weight * (
            (cand_x - prior_pose[0]) ** 2 + (cand_y - prior_pose[1]) ** 2
        )

        for dyaw in dyaw_arr:
            yaw = wrap_angle(center_pose[2] + float(dyaw))
            cy = math.cos(yaw)
            sy = math.sin(yaw)

            # Rotated scan points: (N,)
            rx = cy * px_loc - sy * py_loc
            ry = sy * px_loc + cy * py_loc

            # Candidate endpoints: (M, N)
            wx = cand_x[:, None] + rx[None, :]
            wy = cand_y[:, None] + ry[None, :]

            ix = np.floor((wx - x_min) * inv_res).astype(np.int32)
            iy = np.floor((wy - y_min) * inv_res).astype(np.int32)

            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            ix_c = np.clip(ix, 0, w - 1)
            iy_c = np.clip(iy, 0, h - 1)

            vals = np.where(valid, lfield[iy_c, ix_c], 0.0)
            yaw_diff = wrap_angle(yaw - prior_pose[2])
            scores = (np.sum(vals, axis=1) / n_pts) - xy_pen - self.cfg.prior_yaw_weight * (yaw_diff ** 2)

            idx = int(np.argmax(scores))
            if float(scores[idx]) > best_score:
                best_score = float(scores[idx])
                best_pose = np.array([cand_x[idx], cand_y[idx], yaw], dtype=float)

        return best_pose

    def _bilinear_val_and_grad(
        self, lfield: np.ndarray, wx: np.ndarray, wy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bilinearly interpolate likelihood field and spatial gradients (dM/dx, dM/dy)."""
        h, w = lfield.shape
        inv_res = 1.0 / self.grid.cfg.resolution
        fx = (wx - self.grid.cfg.x_min) * inv_res - 0.5
        fy = (wy - self.grid.cfg.y_min) * inv_res - 0.5

        x0 = np.floor(fx).astype(np.int32)
        y0 = np.floor(fy).astype(np.int32)
        tx = fx - x0
        ty = fy - y0

        valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
        x0c = np.clip(x0, 0, w - 2)
        y0c = np.clip(y0, 0, h - 2)

        m00 = lfield[y0c, x0c]
        m10 = lfield[y0c, x0c + 1]
        m01 = lfield[y0c + 1, x0c]
        m11 = lfield[y0c + 1, x0c + 1]

        val = (
            (1.0 - tx) * (1.0 - ty) * m00
            + tx * (1.0 - ty) * m10
            + (1.0 - tx) * ty * m01
            + tx * ty * m11
        )
        dmdx = ((1.0 - ty) * (m10 - m00) + ty * (m11 - m01)) * inv_res
        dmdy = ((1.0 - tx) * (m01 - m00) + tx * (m11 - m10)) * inv_res

        val = np.where(valid, val, 0.0)
        dmdx = np.where(valid, dmdx, 0.0)
        dmdy = np.where(valid, dmdy, 0.0)
        return val, dmdx, dmdy

    def _gauss_newton_refine(
        self,
        lfield: np.ndarray,
        init_pose: np.ndarray,
        prior_pose: np.ndarray,
        pts_local: np.ndarray,
    ) -> np.ndarray:
        """Sub-cell Gauss-Newton refinement minimizing sum (1 - M(T(p)))^2 + prior."""
        pose = init_pose.copy()
        px = pts_local[:, 0]
        py = pts_local[:, 1]
        n_pts = max(float(len(px)), 1.0)
        # Prior Hessian diagonal scaled to match per-point residual sum
        lam_xy = 2.0 * self.cfg.prior_xy_weight * n_pts
        lam_yaw = 2.0 * self.cfg.prior_yaw_weight * n_pts

        for _ in range(self.cfg.gn_iterations):
            cy = math.cos(pose[2])
            sy = math.sin(pose[2])
            wx = pose[0] + cy * px - sy * py
            wy = pose[1] + sy * px + cy * py

            val, dmdx, dmdy = self._bilinear_val_and_grad(lfield, wx, wy)
            # Inlier mask: ignore unmapped walls, dynamic-cart hits, and outlier rays
            inlier = val > 0.12
            if int(np.sum(inlier)) < 8:
                break
            r = (1.0 - val)[inlier]
            dmdx_i = dmdx[inlier]
            dmdy_i = dmdy[inlier]
            px_i = px[inlier]
            py_i = py[inlier]
            dwx_dyaw = -sy * px_i - cy * py_i
            dwy_dyaw = cy * px_i - sy * py_i
            dmdyaw = dmdx_i * dwx_dyaw + dmdy_i * dwy_dyaw

            # J^T J and -J^T r
            J = np.column_stack([-dmdx_i, -dmdy_i, -dmdyaw])
            H = J.T @ J
            b = -J.T @ r

            # Add regularized odometry prior + Levenberg-Marquardt damping
            H[0, 0] += lam_xy + 1e-2
            H[1, 1] += lam_xy + 1e-2
            H[2, 2] += lam_yaw + 1e-2
            b[0] -= lam_xy * (pose[0] - prior_pose[0])
            b[1] -= lam_xy * (pose[1] - prior_pose[1])
            b[2] -= lam_yaw * wrap_angle(pose[2] - prior_pose[2])

            try:
                delta = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break

            # Clamp step for numerical stability
            delta[0] = float(np.clip(delta[0], -0.025, 0.025))
            delta[1] = float(np.clip(delta[1], -0.025, 0.025))
            delta[2] = float(np.clip(delta[2], -0.02, 0.02))

            pose[0] += delta[0]
            pose[1] += delta[1]
            pose[2] = wrap_angle(pose[2] + delta[2])
            if np.linalg.norm(delta) < 1e-4:
                break

        return pose

    def match_scan(self, pred_pose: np.ndarray, scan: LidarScan) -> np.ndarray:
        """Estimate pose by matching a LiDAR scan against the current occupancy grid."""
        valid_idx = np.flatnonzero(scan.valid)[:: self.cfg.beam_stride]
        if len(valid_idx) < 10:
            return pred_pose.copy()

        ang = scan.angles[valid_idx]
        rng = scan.ranges[valid_idx]
        pts_local = np.column_stack([rng * np.cos(ang), rng * np.sin(ang)])

        lfield_coarse = self.grid.likelihood_field(sigma_cells=2.20)
        if float(np.max(lfield_coarse)) < 0.05:
            return pred_pose.copy()
        lfield_fine = self.grid.likelihood_field(sigma_cells=1.00)

        coarse_pose = self._correlative_search(
            lfield_coarse,
            pred_pose,
            pred_pose,
            pts_local,
            self._coarse_dx,
            self._coarse_dy,
            self._coarse_dyaw,
        )
        fine_pose = self._correlative_search(
            lfield_fine,
            coarse_pose,
            pred_pose,
            pts_local,
            self._fine_dx,
            self._fine_dy,
            self._fine_dyaw,
        )
        refined = self._gauss_newton_refine(lfield_fine, fine_pose, pred_pose, pts_local)
        return refined

    def update(self, odom_delta: np.ndarray, scan: LidarScan) -> np.ndarray:
        """Run one SLAM step: odometry prediction -> scan-to-map matching -> keyframe mapping."""
        if not self._initialized:
            self.grid.update_scan(self.pose, scan.angles, scan.ranges, scan.valid)
            self._last_kf_pose = self.pose.copy()
            self._initialized = True
            self.keyframe_count = 1
            return self.pose.copy()

        pred = self.predict(odom_delta)
        est = self.match_scan(pred, scan)
        self.pose = est

        dist_moved = math.hypot(
            self.pose[0] - self._last_kf_pose[0],
            self.pose[1] - self._last_kf_pose[1],
        )
        yaw_moved = abs(wrap_angle(self.pose[2] - self._last_kf_pose[2]))
        if dist_moved >= self.cfg.keyframe_dist or yaw_moved >= self.cfg.keyframe_yaw:
            self.grid.update_scan(self.pose, scan.angles, scan.ranges, scan.valid)
            self._last_kf_pose = self.pose.copy()
            self.keyframe_count += 1

        return self.pose.copy()
