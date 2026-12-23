"""Procedural URDF generation for the differential-drive mobile robot."""

from .robot_urdf import RobotGeometry, build_diff_drive_urdf, write_robot_urdf

__all__ = ["RobotGeometry", "build_diff_drive_urdf", "write_robot_urdf"]
