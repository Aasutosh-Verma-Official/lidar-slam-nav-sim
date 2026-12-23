"""Render 1280x720 H.264 split-screen demo video: 3D PyBullet (left) + Live 2D SLAM/Map/DWA (right)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .controller import DWAConfig, DWAController, DWAResult
from .mapping import GridConfig, OccupancyGridMap
from .planner import plan_grid_path
from .scene import LidarScan, WarehouseArenaSim, default_mission_waypoints
from .slam import ScanToMapSLAM, SlamConfig


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        ]
    )
    # Also check matplotlib's bundled DejaVuSans
    import matplotlib
    mpl_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    candidates.append(str(mpl_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")))
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _render_right_panel(
    grid: OccupancyGridMap,
    scan: LidarScan,
    gt_pose: np.ndarray,
    slam_pose: np.ndarray,
    odom_pose: np.ndarray,
    dyn_pos: np.ndarray,
    slam_trail: list[tuple[float, float]],
    odom_trail: list[tuple[float, float]],
    global_path: np.ndarray,
    dwa_res: DWAResult,
    waypoints: list[tuple[float, float]],
    wp_idx: int,
    sim_time: float,
    min_clearance_cm: float,
    collisions: int,
    font_title: ImageFont.ImageFont,
    font_hud: ImageFont.ImageFont,
    font_small: ImageFont.ImageFont,
) -> np.ndarray:
    """Compose the 640x720 right-hand live 2D SLAM, occupancy map, and DWA panel."""
    panel = Image.new("RGB", (640, 720), (15, 23, 42))
    draw = ImageDraw.Draw(panel)

    # Header bar
    draw.rectangle([0, 0, 640, 48], fill=(15, 23, 42))
    draw.text((16, 13), "Live 2D LiDAR SLAM, Occupancy Map & DWA", fill=(241, 245, 249), font=font_title)

    # Map viewport: 608 x 500 centered at y in [56, 556]
    vp_x0, vp_y0 = 16, 56
    vp_w, vp_h = 608, 500

    # Render occupancy grid to RGB image (origin='lower' -> flip Y for screen coords)
    rgb = np.empty((grid.height, grid.width, 3), dtype=np.uint8)
    unknown = (grid.log_odds >= grid.cfg.free_threshold) & (grid.log_odds <= grid.cfg.occ_threshold)
    occ = grid.occupied_mask()
    rgb[:] = (248, 250, 252)         # free space: crisp white
    rgb[unknown] = (203, 213, 225)   # unknown: slate gray
    rgb[occ] = (15, 23, 42)          # occupied wall: deep navy
    map_img = Image.fromarray(np.flipud(rgb), mode="RGB").resize((vp_w, vp_h), Image.Resampling.NEAREST)
    panel.paste(map_img, (vp_x0, vp_y0))

    x_min, x_max = grid.cfg.x_min, grid.cfg.x_max
    y_min, y_max = grid.cfg.y_min, grid.cfg.y_max

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        px = vp_x0 + int(round((wx - x_min) / (x_max - x_min) * vp_w))
        py = vp_y0 + int(round((y_max - wy) / (y_max - y_min) * vp_h))
        return px, py

    # Draw subtle border around map viewport
    draw.rectangle([vp_x0, vp_y0, vp_x0 + vp_w, vp_y0 + vp_h], outline=(71, 85, 105), width=2)

    # 1. Live LiDAR rays (every 3rd beam for crisp visual clarity)
    rx_p, ry_p = w2p(float(slam_pose[0]), float(slam_pose[1]))
    for i in range(0, len(scan.ranges), 3):
        if not scan.valid[i]:
            continue
        ang = float(slam_pose[2]) + float(scan.angles[i])
        ex = float(slam_pose[0]) + float(scan.ranges[i]) * math.cos(ang)
        ey = float(slam_pose[1]) + float(scan.ranges[i]) * math.sin(ang)
        ex_p, ey_p = w2p(ex, ey)
        draw.line([(rx_p, ry_p), (ex_p, ey_p)], fill=(125, 211, 252), width=1)

    # 2. Wheel Odometry drifting trail (dashed red)
    if len(odom_trail) >= 2:
        pts_o = [w2p(x, y) for x, y in odom_trail[::2]]
        for k in range(0, len(pts_o) - 1, 2):
            draw.line([pts_o[k], pts_o[k + 1]], fill=(239, 68, 68), width=2)

    # 3. LiDAR SLAM trail (solid teal)
    if len(slam_trail) >= 2:
        pts_s = [w2p(x, y) for x, y in slam_trail]
        draw.line(pts_s, fill=(8, 145, 178), width=3)

    # 4. A* global path (amber/gold)
    if len(global_path) >= 2:
        pts_g = [w2p(float(pt[0]), float(pt[1])) for pt in global_path]
        draw.line(pts_g, fill=(245, 158, 11), width=3)

    # 5. DWA candidate rollouts (light green) + selected trajectory (bright emerald)
    for traj in dwa_res.candidate_trajs:
        if len(traj) >= 2:
            pts_c = [w2p(float(pt[0]), float(pt[1])) for pt in traj]
            draw.line(pts_c, fill=(134, 239, 172), width=1)
    if len(dwa_res.best_traj) >= 2:
        pts_b = [(rx_p, ry_p)] + [w2p(float(pt[0]), float(pt[1])) for pt in dwa_res.best_traj]
        draw.line(pts_b, fill=(16, 185, 129), width=3)

    # 6. Mission waypoints
    for i, (wx, wy) in enumerate(waypoints):
        px, py = w2p(wx, wy)
        if i < wp_idx:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(34, 197, 94), outline=(20, 83, 45))
        elif i == wp_idx:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(250, 204, 21), outline=(146, 64, 14), width=2)
        else:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(226, 232, 240), outline=(100, 116, 139))

    # 7. Moving dynamic obstacle (vivid orange box)
    cx0, cy0 = w2p(float(dyn_pos[0]) - 0.21, float(dyn_pos[1]) + 0.21)
    cx1, cy1 = w2p(float(dyn_pos[0]) + 0.21, float(dyn_pos[1]) - 0.21)
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(249, 115, 22), outline=(124, 45, 18), width=2)

    # 8. Robot SLAM pose marker + heading arrow
    r_px = max(8, int(round(0.21 / (x_max - x_min) * vp_w)))
    draw.ellipse([rx_p - r_px, ry_p - r_px, rx_p + r_px, ry_p + r_px], fill=(6, 182, 212), outline=(15, 23, 42), width=2)
    hx, hy = w2p(
        float(slam_pose[0]) + 0.34 * math.cos(float(slam_pose[2])),
        float(slam_pose[1]) + 0.34 * math.sin(float(slam_pose[2])),
    )
    draw.line([(rx_p, ry_p), (hx, hy)], fill=(255, 255, 255), width=2)

    # Legend strip right under the map (y in [564, 592])
    leg_y = 568
    legend_items = [
        ((8, 145, 178), "SLAM"),
        ((239, 68, 68), "Odom Drift"),
        ((245, 158, 11), "A* Path"),
        ((16, 185, 129), "DWA Arc"),
        ((249, 115, 22), "Moving Cart"),
    ]
    lx = 18
    for col, label in legend_items:
        draw.rectangle([lx, leg_y + 3, lx + 12, leg_y + 13], fill=col)
        draw.text((lx + 17, leg_y), label, fill=(203, 213, 225), font=font_small)
        lx += 122

    # Bottom HUD telemetry card (y in [598, 706])
    draw.rounded_rectangle([16, 598, 624, 706], radius=10, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
    slam_err_cm = 100.0 * math.hypot(float(slam_pose[0] - gt_pose[0]), float(slam_pose[1] - gt_pose[1]))
    odom_err_cm = 100.0 * math.hypot(float(odom_pose[0] - gt_pose[0]), float(odom_pose[1] - gt_pose[1]))

    draw.text((32, 610), f"Sim Time: {sim_time:5.1f} s (2.0x)", fill=(226, 232, 240), font=font_hud)
    draw.text((335, 610), f"Waypoints: {min(wp_idx, len(waypoints))}/{len(waypoints)}", fill=(250, 204, 21), font=font_hud)

    draw.text((32, 642), f"SLAM ATE: {slam_err_cm:5.1f} cm", fill=(56, 189, 248), font=font_hud)
    draw.text((335, 642), f"Odom Drift: {odom_err_cm:5.1f} cm", fill=(248, 113, 113), font=font_hud)

    draw.text((32, 674), f"Min Clearance: {min_clearance_cm:5.1f} cm", fill=(167, 243, 208), font=font_hud)
    col_color = (74, 222, 128) if collisions == 0 else (248, 113, 113)
    draw.text((335, 674), f"Collisions: {collisions}", fill=col_color, font=font_hud)

    return np.asarray(panel, dtype=np.uint8)


def render_split_screen_video(
    output_path: str | Path = "outputs/lidar_slam_nav_demo.mp4",
    seed: int = 42,
    fps: int = 20,
    record_every_n_steps: int = 2,
    max_time_s: float = 110.0,
) -> Path:
    """Run the 240 Hz PyBullet SLAM+A*+DWA mission and stream 1280x720 H.264 video via ffmpeg."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    font_title = _load_font(19, bold=True)
    font_hud = _load_font(17, bold=True)
    font_small = _load_font(13, bold=False)

    sim = WarehouseArenaSim(seed=seed, enable_dynamic_obstacle=True)
    waypoints = default_mission_waypoints()
    grid = OccupancyGridMap(GridConfig())
    slam = ScanToMapSLAM(grid, sim.start_pose, SlamConfig())
    dwa = DWAController(DWAConfig())

    init_scan = sim.scan_lidar()
    slam.update(np.array([0.0, 0.0]), init_scan)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", "1280x720",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "medium",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out),
    ]
    proc = subprocess.Popen(
        ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )

    slam_trail: list[tuple[float, float]] = [(float(slam.pose[0]), float(slam.pose[1]))]
    odom_trail: list[tuple[float, float]] = [(float(sim.odom_pose[0]), float(sim.odom_pose[1]))]

    wp_idx = 0
    replan_counter = 0
    current_path = np.array([sim.start_pose[:2], waypoints[0]], dtype=float)
    step_dt = 12.0 * sim.dt
    max_steps = int(round(max_time_s / step_dt))
    min_clear_seen_cm = 99.9
    collisions = 0
    goal_tol = 0.38

    try:
        for step in range(max_steps):
            if wp_idx >= len(waypoints):
                break

            est = slam.pose.copy()
            goal = waypoints[wp_idx]
            if math.hypot(est[0] - goal[0], est[1] - goal[1]) <= goal_tol:
                wp_idx += 1
                replan_counter = 0
                if wp_idx >= len(waypoints):
                    break
                goal = waypoints[wp_idx]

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

            collided, min_clear, _ = sim.check_collision_and_clearance()
            min_clear_seen_cm = min(min_clear_seen_cm, 100.0 * min_clear)
            if collided:
                collisions += 1

            slam_trail.append((float(est_next[0]), float(est_next[1])))
            odom_trail.append((float(sim.odom_pose[0]), float(sim.odom_pose[1])))

            if step % record_every_n_steps == 0:
                # Left panel: 3D PyBullet angled overhead camera
                cam_rgb = sim.render_camera(
                    width=640,
                    height=672,
                    target=(0.25 * float(gt_next[0]), 0.25 * float(gt_next[1]), 0.10),
                    distance=9.2,
                    yaw=0.0,
                    pitch=-60.0,
                )
                left_img = Image.new("RGB", (640, 720), (15, 23, 42))
                ld = ImageDraw.Draw(left_img)
                ld.rectangle([0, 0, 640, 48], fill=(15, 23, 42))
                ld.text(
                    (16, 13),
                    "3D PyBullet Arena (240 Hz) — Diff-Drive + Moving Cart",
                    fill=(241, 245, 249),
                    font=font_title,
                )
                left_img.paste(Image.fromarray(cam_rgb, mode="RGB"), (0, 48))

                right_arr = _render_right_panel(
                    grid=grid,
                    scan=scan_next,
                    gt_pose=gt_next,
                    slam_pose=est_next,
                    odom_pose=sim.odom_pose,
                    dyn_pos=sim.dyn_pos,
                    slam_trail=slam_trail,
                    odom_trail=odom_trail,
                    global_path=current_path,
                    dwa_res=dwa_res,
                    waypoints=waypoints,
                    wp_idx=wp_idx,
                    sim_time=sim.sim_time,
                    min_clearance_cm=min_clear_seen_cm,
                    collisions=collisions,
                    font_title=font_title,
                    font_hud=font_hud,
                    font_small=font_small,
                )
                frame = np.concatenate([np.asarray(left_img, dtype=np.uint8), right_arr], axis=1)
                assert proc.stdin is not None
                proc.stdin.write(frame.tobytes())

        # Hold final completed frame for 1.5 seconds (30 frames)
        if proc.stdin is not None and "frame" in locals():
            final_bytes = frame.tobytes()
            for _ in range(fps + 10):
                proc.stdin.write(final_bytes)
    finally:
        sim.close()
        if proc.stdin is not None:
            proc.stdin.close()
        err = proc.stderr.read() if proc.stderr is not None else b""
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', errors='ignore')}")

    return out
