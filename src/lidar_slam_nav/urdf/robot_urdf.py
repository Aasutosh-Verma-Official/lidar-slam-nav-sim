"""Procedural URDF builder for a 2D-LiDAR-equipped differential-drive robot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class RobotGeometry:
    """Physical dimensions and kinematic parameters of the mobile robot."""

    chassis_radius: float = 0.18
    chassis_height: float = 0.12
    chassis_mass: float = 4.5
    wheel_radius: float = 0.065
    wheel_width: float = 0.032
    wheel_track: float = 0.30
    wheel_mass: float = 0.35
    caster_radius: float = 0.025
    caster_offset_x: float = 0.135
    lidar_height: float = 0.24
    lidar_radius: float = 0.055
    robot_radius: float = 0.22


def _cylinder_inertia(mass: float, radius: float, height: float) -> tuple[float, float, float]:
    ixx = (1.0 / 12.0) * mass * (3.0 * radius**2 + height**2)
    iyy = ixx
    izz = 0.5 * mass * radius**2
    return ixx, iyy, izz


def _sphere_inertia(mass: float, radius: float) -> float:
    return 0.4 * mass * radius**2


def build_diff_drive_urdf(geom: RobotGeometry | None = None) -> str:
    """Return a clean, self-contained URDF XML string for the robot."""
    g = geom or RobotGeometry()
    half_track = 0.5 * g.wheel_track
    chassis_z = g.wheel_radius + 0.035  # 0.10 m center height -> bottom at 0.04 m
    caster_z = g.caster_radius - chassis_z  # relative to chassis center
    wheel_z = g.wheel_radius - chassis_z
    lidar_rel_z = (g.lidar_height - 0.02) - chassis_z

    c_ixx, c_iyy, c_izz = _cylinder_inertia(g.chassis_mass, g.chassis_radius, g.chassis_height)
    w_ixx, w_iyy, w_izz = _cylinder_inertia(g.wheel_mass, g.wheel_radius, g.wheel_width)
    cas_i = _sphere_inertia(0.08, g.caster_radius)

    return f"""<?xml version="1.0"?>
<robot name="diff_drive_lidar_bot">
  <material name="slate_blue">
    <color rgba="0.16 0.24 0.34 1.0"/>
  </material>
  <material name="dark_tire">
    <color rgba="0.10 0.11 0.13 1.0"/>
  </material>
  <material name="wheel_hub">
    <color rgba="0.82 0.85 0.90 1.0"/>
  </material>
  <material name="lidar_cyan">
    <color rgba="0.06 0.72 0.82 1.0"/>
  </material>
  <material name="heading_marker">
    <color rgba="0.96 0.62 0.12 1.0"/>
  </material>
  <material name="caster_steel">
    <color rgba="0.65 0.68 0.72 1.0"/>
  </material>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="{g.chassis_mass:.4f}"/>
      <inertia ixx="{c_ixx:.6f}" ixy="0" ixz="0" iyy="{c_iyy:.6f}" iyz="0" izz="{c_izz:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{g.chassis_radius:.4f}" length="{g.chassis_height:.4f}"/>
      </geometry>
      <material name="slate_blue"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{g.chassis_radius:.4f}" length="{g.chassis_height:.4f}"/>
      </geometry>
    </collision>
  </link>

  <!-- Forward heading indicator bar on top of chassis -->
  <link name="heading_bar">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.02"/>
      <inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="0.09 0.04 0.018"/>
      </geometry>
      <material name="heading_marker"/>
    </visual>
  </link>
  <joint name="heading_bar_joint" type="fixed">
    <parent link="base_link"/>
    <child link="heading_bar"/>
    <origin xyz="{g.chassis_radius * 0.62:.4f} 0 {0.5 * g.chassis_height + 0.008:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- 360-degree 2D LiDAR turret -->
  <link name="lidar_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.18"/>
      <inertia ixx="0.0003" ixy="0" ixz="0" iyy="0.0003" iyz="0" izz="0.0003"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{g.lidar_radius:.4f}" length="0.055"/>
      </geometry>
      <material name="lidar_cyan"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <cylinder radius="{g.lidar_radius:.4f}" length="0.055"/>
      </geometry>
    </collision>
  </link>
  <joint name="lidar_joint" type="fixed">
    <parent link="base_link"/>
    <child link="lidar_link"/>
    <origin xyz="0 0 {lidar_rel_z:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- Left drive wheel -->
  <link name="left_wheel">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{g.wheel_mass:.4f}"/>
      <inertia ixx="{w_ixx:.6f}" ixy="0" ixz="0" iyy="{w_iyy:.6f}" iyz="0" izz="{w_izz:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry>
        <cylinder radius="{g.wheel_radius:.4f}" length="{g.wheel_width:.4f}"/>
      </geometry>
      <material name="dark_tire"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry>
        <cylinder radius="{g.wheel_radius:.4f}" length="{g.wheel_width:.4f}"/>
      </geometry>
    </collision>
  </link>
  <joint name="left_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="left_wheel"/>
    <origin xyz="0 {half_track:.4f} {wheel_z:.4f}" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="0.02" friction="0.01"/>
  </joint>

  <!-- Right drive wheel -->
  <link name="right_wheel">
    <inertial>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <mass value="{g.wheel_mass:.4f}"/>
      <inertia ixx="{w_ixx:.6f}" ixy="0" ixz="0" iyy="{w_iyy:.6f}" iyz="0" izz="{w_izz:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry>
        <cylinder radius="{g.wheel_radius:.4f}" length="{g.wheel_width:.4f}"/>
      </geometry>
      <material name="dark_tire"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="1.5707963 0 0"/>
      <geometry>
        <cylinder radius="{g.wheel_radius:.4f}" length="{g.wheel_width:.4f}"/>
      </geometry>
    </collision>
  </link>
  <joint name="right_wheel_joint" type="continuous">
    <parent link="base_link"/>
    <child link="right_wheel"/>
    <origin xyz="0 {-half_track:.4f} {wheel_z:.4f}" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <dynamics damping="0.02" friction="0.01"/>
  </joint>

  <!-- Front low-friction caster -->
  <link name="front_caster">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.08"/>
      <inertia ixx="{cas_i:.6f}" ixy="0" ixz="0" iyy="{cas_i:.6f}" iyz="0" izz="{cas_i:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="{g.caster_radius:.4f}"/>
      </geometry>
      <material name="caster_steel"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="{g.caster_radius:.4f}"/>
      </geometry>
    </collision>
  </link>
  <joint name="front_caster_joint" type="fixed">
    <parent link="base_link"/>
    <child link="front_caster"/>
    <origin xyz="{g.caster_offset_x:.4f} 0 {caster_z:.4f}" rpy="0 0 0"/>
  </joint>

  <!-- Rear low-friction caster -->
  <link name="rear_caster">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.08"/>
      <inertia ixx="{cas_i:.6f}" ixy="0" ixz="0" iyy="{cas_i:.6f}" iyz="0" izz="{cas_i:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="{g.caster_radius:.4f}"/>
      </geometry>
      <material name="caster_steel"/>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="{g.caster_radius:.4f}"/>
      </geometry>
    </collision>
  </link>
  <joint name="rear_caster_joint" type="fixed">
    <parent link="base_link"/>
    <child link="rear_caster"/>
    <origin xyz="{-g.caster_offset_x:.4f} 0 {caster_z:.4f}" rpy="0 0 0"/>
  </joint>
</robot>
"""


def write_robot_urdf(path: str | Path | None = None, geom: RobotGeometry | None = None) -> Path:
    """Write the procedural robot URDF to disk and return its path."""
    xml = build_diff_drive_urdf(geom)
    if path is None:
        tmp = tempfile.NamedTemporaryFile(prefix="diff_drive_", suffix=".urdf", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
    else:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(xml, encoding="utf-8")
    return out_path
