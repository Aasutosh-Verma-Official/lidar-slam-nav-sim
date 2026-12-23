"""240 Hz PyBullet multi-room warehouse arena, robot, dynamic obstacle, and noisy sensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import pybullet as p

from .urdf.robot_urdf import RobotGeometry, write_robot_urdf


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned static box obstacle in world coordinates."""

    cx: float
    cy: float
    sx: float
    sy: float
    height: float = 0.85
    rgba: tuple[float, float, float, float] = (0.76, 0.79, 0.83, 1.0)


@dataclass(frozen=True)
class LidarConfig:
    """360-degree 2D LiDAR sensor configuration."""

    num_beams: int = 180
    max_range: float = 6.5
    min_range: float = 0.14
    range_noise_std: float = 0.015  # 1.5 cm Gaussian noise
    dropout_prob: float = 0.02      # 2% dropout/outlier rays
    ray_height: float = 0.24


@dataclass(frozen=True)
class OdomNoiseConfig:
    """Wheel odometry slip, calibration bias, and Gaussian encoder noise."""

    left_scale_bias: float = 0.996    # -0.4% left wheel radius calibration error
    right_scale_bias: float = 1.005   # +0.5% right wheel radius calibration error
    linear_noise_std: float = 0.012   # relative std on linear step
    angular_noise_std: float = 0.020  # relative std on angular step
    drift_yaw_per_meter: float = 0.007  # systematic slip yaw bias (rad/m)


@dataclass
class LidarScan:
    """Single 2D LiDAR scan in robot body frame."""

    angles: np.ndarray      # (N,) radians in [-pi, pi)
    ranges: np.ndarray      # (N,) meters
    valid: np.ndarray       # (N,) bool mask where range < max_range - 0.05
    raw_ranges: np.ndarray  # (N,) noise-free ground-truth ranges


def default_arena_boxes() -> list[BoxObstacle]:
    """Return the static 10 m x 8 m multi-room warehouse/office arena layout."""
    wall_c = (0.74, 0.77, 0.82, 1.0)
    part_c = (0.62, 0.67, 0.74, 1.0)
    pillar_c = (0.36, 0.48, 0.60, 1.0)
    t = 0.18
    return [
        # Perimeter walls: x in [-5, 5], y in [-4, 4]
        BoxObstacle(0.0, 4.0, 10.18, t, 0.95, wall_c),
        BoxObstacle(0.0, -4.0, 10.18, t, 0.95, wall_c),
        BoxObstacle(-5.0, 0.0, t, 8.18, 0.95, wall_c),
        BoxObstacle(5.0, 0.0, t, 8.18, 0.95, wall_c),
        # Left vertical partition at x = -1.3 (doorway y in [-1.1, 0.9])
        BoxObstacle(-1.3, -2.55, t, 2.90, 0.88, part_c),
        BoxObstacle(-1.3, 2.45, t, 3.10, 0.88, part_c),
        # Right vertical partition at x = 1.9 (doorway y in [-0.7, 1.3])
        BoxObstacle(1.9, -2.35, t, 3.30, 0.88, part_c),
        BoxObstacle(1.9, 2.65, t, 2.70, 0.88, part_c),
        # Horizontal shelf/divider in left room at y = 0.15, x in [-5.0, -2.9]
        BoxObstacle(-3.95, 0.15, 2.10, t, 0.82, part_c),
        # Horizontal shelf/divider in right room at y = -0.25, x in [3.4, 5.0]
        BoxObstacle(4.20, -0.25, 1.60, t, 0.82, part_c),
        # Geometric feature pillars/crates (aid scan matching & create varied rooms)
        BoxObstacle(-3.2, -2.1, 0.48, 0.48, 0.78, pillar_c),
        BoxObstacle(-3.3, 2.2, 0.48, 0.48, 0.78, pillar_c),
        BoxObstacle(0.3, 2.3, 0.50, 0.50, 0.78, pillar_c),
        BoxObstacle(0.3, -2.3, 0.50, 0.50, 0.78, pillar_c),
        BoxObstacle(3.5, 2.2, 0.48, 0.48, 0.78, pillar_c),
    ]


def default_mission_waypoints() -> list[tuple[float, float]]:
    """Multi-room loop mission visiting all four rooms and crossing the central corridor twice."""
    return [
        (-2.1, -0.5),   # WP1: approach left doorway
        (0.3, 0.15),    # WP2: central corridor (dynamic obstacle zone)
        (3.1, 0.9),     # WP3: top-right room
        (3.3, -2.4),    # WP4: bottom-right room
        (0.3, -0.45),   # WP5: return through central corridor
        (-2.2, 1.6),    # WP6: top-left room entry
        (-3.1, 3.15),   # WP7: top-left room far corner
        (-2.1, -0.8),   # WP8: return through left room passage
        (-3.9, -2.9),   # WP9: close loop near start
    ]


def wrap_angle(theta: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


class WarehouseArenaSim:
    """240 Hz PyBullet simulation of the differential-drive robot in a multi-room arena."""

    def __init__(
        self,
        seed: int = 42,
        dt: float = 1.0 / 240.0,
        start_pose: tuple[float, float, float] = (-4.0, -3.0, 0.30),
        lidar_cfg: LidarConfig | None = None,
        odom_cfg: OdomNoiseConfig | None = None,
        geom: RobotGeometry | None = None,
        enable_dynamic_obstacle: bool = True,
    ) -> None:
        self.seed = seed
        self.dt = dt
        self.start_pose = start_pose
        self.lidar_cfg = lidar_cfg or LidarConfig()
        self.odom_cfg = odom_cfg or OdomNoiseConfig()
        self.geom = geom or RobotGeometry()
        self.enable_dynamic_obstacle = enable_dynamic_obstacle
        self.rng = np.random.default_rng(seed)

        self.static_boxes = default_arena_boxes()
        self.client_id = p.connect(p.DIRECT)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client_id)
        p.setTimeStep(self.dt, physicsClientId=self.client_id)
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.dt,
            numSolverIterations=50,
            physicsClientId=self.client_id,
        )

        self._urdf_path: Path | None = None
        self.static_body_ids: list[int] = []
        self.dyn_body_id: int | None = None
        self.dyn_half_extents = (0.21, 0.21, 0.28)
        self.dyn_pos = np.array([0.30, 0.85], dtype=float)

        self._build_floor()
        self._build_static_arena()
        if self.enable_dynamic_obstacle:
            self._build_dynamic_obstacle()
        self._build_robot()

        self.sim_time: float = 0.0
        self.odom_pose = np.array(start_pose, dtype=float)
        self._prev_wheel_angles = self._read_wheel_angles()
        self.cmd_v: float = 0.0
        self.cmd_w: float = 0.0

        # Precompute LiDAR beam angles
        self.beam_angles = np.linspace(
            -math.pi, math.pi, self.lidar_cfg.num_beams, endpoint=False
        )
        self._cos_beams = np.cos(self.beam_angles)
        self._sin_beams = np.sin(self.beam_angles)

    def _build_floor(self) -> None:
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[6.5, 5.5, 0.05], physicsClientId=self.client_id
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[6.5, 5.5, 0.05],
            rgbaColor=[0.91, 0.92, 0.94, 1.0],
            physicsClientId=self.client_id,
        )
        floor_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[0.0, 0.0, -0.05],
            physicsClientId=self.client_id,
        )
        p.changeDynamics(
            floor_id,
            -1,
            lateralFriction=1.1,
            spinningFriction=0.02,
            rollingFriction=0.005,
            physicsClientId=self.client_id,
        )

    def _build_static_arena(self) -> None:
        for box in self.static_boxes:
            half = [0.5 * box.sx, 0.5 * box.sy, 0.5 * box.height]
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=half, physicsClientId=self.client_id
            )
            vis = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=half,
                rgbaColor=list(box.rgba),
                physicsClientId=self.client_id,
            )
            bid = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis,
                basePosition=[box.cx, box.cy, 0.5 * box.height],
                physicsClientId=self.client_id,
            )
            self.static_body_ids.append(bid)

    def _build_dynamic_obstacle(self) -> None:
        hx, hy, hz = self.dyn_half_extents
        col = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[hx, hy, hz], physicsClientId=self.client_id
        )
        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[hx, hy, hz],
            rgbaColor=[0.94, 0.42, 0.12, 1.0],
            physicsClientId=self.client_id,
        )
        self.dyn_body_id = p.createMultiBody(
            baseMass=0.0,  # kinematic moving cart (exact prescribed patrol path)
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=[float(self.dyn_pos[0]), float(self.dyn_pos[1]), hz],
            physicsClientId=self.client_id,
        )

    def _build_robot(self) -> None:
        self._urdf_path = write_robot_urdf(geom=self.geom)
        x0, y0, yaw0 = self.start_pose
        chassis_z = self.geom.wheel_radius + 0.036
        quat = p.getQuaternionFromEuler([0.0, 0.0, yaw0])
        self.robot_id = p.loadURDF(
            str(self._urdf_path),
            basePosition=[x0, y0, chassis_z],
            baseOrientation=quat,
            physicsClientId=self.client_id,
        )

        joint_map: dict[str, int] = {}
        for j in range(p.getNumJoints(self.robot_id, physicsClientId=self.client_id)):
            info = p.getJointInfo(self.robot_id, j, physicsClientId=self.client_id)
            joint_map[info[1].decode("utf-8")] = j

        self.left_wheel_idx = joint_map["left_wheel_joint"]
        self.right_wheel_idx = joint_map["right_wheel_joint"]

        # Set wheel & caster friction
        for idx in (self.left_wheel_idx, self.right_wheel_idx):
            p.changeDynamics(
                self.robot_id,
                idx,
                lateralFriction=1.35,
                spinningFriction=0.01,
                rollingFriction=0.002,
                physicsClientId=self.client_id,
            )
        for name in ("front_caster_joint", "rear_caster_joint"):
            if name in joint_map:
                p.changeDynamics(
                    self.robot_id,
                    joint_map[name],
                    lateralFriction=0.02,
                    spinningFriction=0.001,
                    rollingFriction=0.001,
                    physicsClientId=self.client_id,
                )

        # Let robot settle cleanly on floor
        for _ in range(30):
            p.stepSimulation(physicsClientId=self.client_id)

    def _read_wheel_angles(self) -> tuple[float, float]:
        ls = p.getJointState(
            self.robot_id, self.left_wheel_idx, physicsClientId=self.client_id
        )
        rs = p.getJointState(
            self.robot_id, self.right_wheel_idx, physicsClientId=self.client_id
        )
        return float(ls[0]), float(rs[0])

    def _update_dynamic_obstacle(self) -> None:
        if self.dyn_body_id is None:
            return
        # Smooth patrol across the central corridor around x = 0.30, y in [-0.95, 0.95]
        # Period = 11.0 s, phase chosen so it crosses directly in front of the robot
        omega = 2.0 * math.pi / 11.0
        y_cart = 0.92 * math.cos(omega * self.sim_time + 0.45)
        x_cart = 0.30 + 0.18 * math.sin(0.5 * omega * self.sim_time)
        self.dyn_pos = np.array([x_cart, y_cart], dtype=float)
        p.resetBasePositionAndOrientation(
            self.dyn_body_id,
            [float(x_cart), float(y_cart), self.dyn_half_extents[2]],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )

    def set_velocity(self, v: float, omega: float) -> None:
        """Command linear velocity v (m/s) and angular velocity omega (rad/s)."""
        self.cmd_v = float(v)
        self.cmd_w = float(omega)
        half_l = 0.5 * self.geom.wheel_track
        w_left = (v - omega * half_l) / self.geom.wheel_radius
        w_right = (v + omega * half_l) / self.geom.wheel_radius
        for idx, target_vel in ((self.left_wheel_idx, w_left), (self.right_wheel_idx, w_right)):
            p.setJointMotorControl2(
                self.robot_id,
                idx,
                p.VELOCITY_CONTROL,
                targetVelocity=float(target_vel),
                force=3.2,
                physicsClientId=self.client_id,
            )

    def step(self, num_substeps: int = 12) -> tuple[np.ndarray, np.ndarray]:
        """Advance physics by num_substeps (default 12 -> 20 Hz control at 240 Hz sim).

        Returns:
            (gt_pose, odom_delta) where gt_pose is [x, y, yaw] and odom_delta is
            [ds, dtheta] in robot body frame from noisy wheel encoders.
        """
        prev_l, prev_r = self._prev_wheel_angles
        for _ in range(num_substeps):
            self.sim_time += self.dt
            self._update_dynamic_obstacle()
            p.stepSimulation(physicsClientId=self.client_id)

        cur_l, cur_r = self._read_wheel_angles()
        self._prev_wheel_angles = (cur_l, cur_r)

        dl_true = (cur_l - prev_l) * self.geom.wheel_radius
        dr_true = (cur_r - prev_r) * self.geom.wheel_radius

        # Apply systematic calibration bias + wheel slip Gaussian noise
        cfg = self.odom_cfg
        dl = dl_true * cfg.left_scale_bias
        dr = dr_true * cfg.right_scale_bias

        ds = 0.5 * (dl + dr)
        dtheta = (dr - dl) / self.geom.wheel_track

        if abs(ds) > 1e-6 or abs(dtheta) > 1e-6:
            ds_noisy = ds * (1.0 + float(self.rng.normal(0.0, cfg.linear_noise_std)))
            dtheta_noisy = (
                dtheta * (1.0 + float(self.rng.normal(0.0, cfg.angular_noise_std)))
                + cfg.drift_yaw_per_meter * abs(ds)
                + float(self.rng.normal(0.0, 0.0012 * math.sqrt(abs(ds) + 1e-5)))
            )
        else:
            ds_noisy = 0.0
            dtheta_noisy = 0.0

        # Integrate dead-reckoning odometry pose
        mid_yaw = self.odom_pose[2] + 0.5 * dtheta_noisy
        self.odom_pose[0] += ds_noisy * math.cos(mid_yaw)
        self.odom_pose[1] += ds_noisy * math.sin(mid_yaw)
        self.odom_pose[2] = wrap_angle(self.odom_pose[2] + dtheta_noisy)

        return self.get_ground_truth_pose(), np.array([ds_noisy, dtheta_noisy], dtype=float)

    def get_ground_truth_pose(self) -> np.ndarray:
        """Return exact ground-truth [x, y, yaw] of the robot base."""
        pos, orn = p.getBasePositionAndOrientation(
            self.robot_id, physicsClientId=self.client_id
        )
        yaw = p.getEulerFromQuaternion(orn)[2]
        return np.array([pos[0], pos[1], wrap_angle(yaw)], dtype=float)

    def get_ground_truth_velocity(self) -> tuple[float, float]:
        """Return exact (v_forward, omega_z) of the robot base."""
        lin, ang = p.getBaseVelocity(self.robot_id, physicsClientId=self.client_id)
        pose = self.get_ground_truth_pose()
        v_fwd = lin[0] * math.cos(pose[2]) + lin[1] * math.sin(pose[2])
        return float(v_fwd), float(ang[2])

    def scan_lidar(self) -> LidarScan:
        """Cast 360-degree 2D LiDAR rays via PyBullet rayTestBatch with realistic noise."""
        pose = self.get_ground_truth_pose()
        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        z = self.lidar_cfg.ray_height
        r_min = self.lidar_cfg.min_range
        r_max = self.lidar_cfg.max_range

        world_angles = ryaw + self.beam_angles
        ca = np.cos(world_angles)
        sa = np.sin(world_angles)

        starts = np.column_stack([rx + r_min * ca, ry + r_min * sa, np.full_like(ca, z)])
        ends = np.column_stack([rx + r_max * ca, ry + r_max * sa, np.full_like(ca, z)])

        results = p.rayTestBatch(
            starts.tolist(), ends.tolist(), physicsClientId=self.client_id
        )

        raw_ranges = np.empty(self.lidar_cfg.num_beams, dtype=float)
        for i, res in enumerate(results):
            hit_id = res[0]
            frac = res[2]
            if hit_id == -1 or hit_id == self.robot_id:
                raw_ranges[i] = r_max
            else:
                raw_ranges[i] = r_min + frac * (r_max - r_min)

        noisy = raw_ranges.copy()
        hit_mask = raw_ranges < (r_max - 0.02)
        if np.any(hit_mask):
            noisy[hit_mask] += self.rng.normal(
                0.0, self.lidar_cfg.range_noise_std, size=int(np.sum(hit_mask))
            )

        # 2% dropout / outlier rays
        drop_mask = self.rng.random(self.lidar_cfg.num_beams) < self.lidar_cfg.dropout_prob
        if np.any(drop_mask):
            # Half dropped to max range, half spurious mid-range outlier
            drop_indices = np.flatnonzero(drop_mask)
            for idx in drop_indices:
                if self.rng.random() < 0.7:
                    noisy[idx] = r_max
                else:
                    hi = min(float(raw_ranges[idx]), 3.5)
                    noisy[idx] = float(self.rng.uniform(0.55, hi)) if hi > 0.6 else r_max

        noisy = np.clip(noisy, r_min, r_max)
        valid = noisy < (r_max - 0.05)
        return LidarScan(
            angles=self.beam_angles.copy(),
            ranges=noisy,
            valid=valid,
            raw_ranges=raw_ranges,
        )

    def check_collision_and_clearance(self) -> tuple[bool, float, bool]:
        """Return (is_colliding, min_surface_clearance_m, hit_dynamic_obstacle).

        Clearance is measured from the robot's outer radius (0.21 m) to the nearest
        static wall or dynamic obstacle surface.
        """
        pose = self.get_ground_truth_pose()
        rx, ry = float(pose[0]), float(pose[1])
        r_rob = self.geom.robot_radius

        min_clear = float("inf")
        for box in self.static_boxes:
            dx = max(abs(rx - box.cx) - 0.5 * box.sx, 0.0)
            dy = max(abs(ry - box.cy) - 0.5 * box.sy, 0.0)
            d = math.hypot(dx, dy) - r_rob
            if d < min_clear:
                min_clear = d

        if self.dyn_body_id is not None:
            dx = max(abs(rx - float(self.dyn_pos[0])) - self.dyn_half_extents[0], 0.0)
            dy = max(abs(ry - float(self.dyn_pos[1])) - self.dyn_half_extents[1], 0.0)
            d_dyn = math.hypot(dx, dy) - r_rob
            if d_dyn < min_clear:
                min_clear = d_dyn

        # Check actual PyBullet contact points against walls and dynamic obstacle
        collided = False
        hit_dyn = False
        for bid in self.static_body_ids:
            pts = p.getContactPoints(self.robot_id, bid, physicsClientId=self.client_id)
            if pts:
                collided = True
                break
        if self.dyn_body_id is not None:
            pts = p.getContactPoints(
                self.robot_id, self.dyn_body_id, physicsClientId=self.client_id
            )
            if pts:
                collided = True
                hit_dyn = True

        return collided, float(min_clear), hit_dyn

    def render_camera(
        self,
        width: int = 640,
        height: int = 720,
        target: tuple[float, float, float] | None = None,
        distance: float = 8.4,
        yaw: float = 0.0,
        pitch: float = -62.0,
    ) -> np.ndarray:
        """Render an RGB frame from PyBullet's software renderer."""
        if target is None:
            pose = self.get_ground_truth_pose()
            target = (0.35 * float(pose[0]), 0.35 * float(pose[1]), 0.15)
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(target),
            distance=distance,
            yaw=yaw,
            pitch=pitch,
            roll=0.0,
            upAxisIndex=2,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=54.0,
            aspect=float(width) / float(height),
            nearVal=0.1,
            farVal=30.0,
        )
        _, _, rgba, _, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view,
            projectionMatrix=proj,
            lightDirection=[4.0, -3.0, 9.0],
            lightColor=[1.0, 0.99, 0.97],
            lightAmbientCoeff=0.55,
            lightDiffuseCoeff=0.65,
            lightSpecularCoeff=0.15,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client_id,
        )
        arr = np.asarray(rgba, dtype=np.uint8).reshape((height, width, 4))
        return arr[:, :, :3].copy()

    def close(self) -> None:
        """Disconnect PyBullet and remove temporary URDF file."""
        if p.isConnected(self.client_id):
            p.disconnect(self.client_id)
        if self._urdf_path is not None and self._urdf_path.exists():
            try:
                self._urdf_path.unlink()
            except OSError:
                pass
