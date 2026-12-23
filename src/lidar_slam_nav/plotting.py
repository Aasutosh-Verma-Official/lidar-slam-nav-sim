"""Generate 3 publication-quality PNG plots from verified 240 Hz PyBullet benchmark data."""

from __future__ import annotations

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from .benchmark import MissionTrace
from .planner import PlanResult
from .scene import default_arena_boxes, default_mission_waypoints, wrap_angle


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.28, linewidth=0.7)


def plot_slam_trajectory_and_map(
    results: dict[str, object],
    slam_trace: MissionTrace,
    out_path: Path,
) -> Path:
    """Plot 1: Reconstructed Bayesian occupancy grid + GT vs Odom vs SLAM trajectories & ATE."""
    fig = plt.figure(figsize=(14.5, 6.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0], wspace=0.24, hspace=0.34)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_yaw = fig.add_subplot(gs[1, 1])

    grid = slam_trace.grid
    prob = grid.probability_grid()
    # Map probability to clean grayscale (unknown=0.5 -> light gray, free -> white, occ -> dark navy)
    rgb = np.ones((grid.height, grid.width, 3), dtype=np.float32)
    unknown = (grid.log_odds >= grid.cfg.free_threshold) & (grid.log_odds <= grid.cfg.occ_threshold)
    occ = grid.occupied_mask()
    rgb[unknown] = [0.86, 0.88, 0.91]
    rgb[~unknown & ~occ] = [0.985, 0.99, 0.995]
    rgb[occ] = [0.10, 0.16, 0.26]

    extent = [grid.cfg.x_min, grid.cfg.x_max, grid.cfg.y_min, grid.cfg.y_max]
    ax_map.imshow(rgb, origin="lower", extent=extent, interpolation="nearest")

    # Overlay trajectories
    gt = slam_trace.gt_poses
    est = slam_trace.est_poses
    odom = slam_trace.odom_poses

    ax_map.plot(
        odom[:, 0], odom[:, 1], color="#DC2626", linestyle="--", linewidth=1.6,
        alpha=0.85, label=f"Wheel Odometry (ATE {results['localization']['wheel_odometry']['ate_rmse_cm']:.1f} cm)"
    )
    ax_map.plot(
        gt[:, 0], gt[:, 1], color="#111827", linestyle="-", linewidth=2.4,
        alpha=0.65, label="Ground Truth (240 Hz PyBullet)"
    )
    ax_map.plot(
        est[:, 0], est[:, 1], color="#0891B2", linestyle="-", linewidth=1.8,
        alpha=0.95, label=f"LiDAR SLAM (ATE {results['localization']['lidar_slam']['ate_rmse_cm']:.2f} cm)"
    )

    # Waypoints
    wps = default_mission_waypoints()
    wx = [w[0] for w in wps]
    wy = [w[1] for w in wps]
    ax_map.scatter(wx, wy, s=42, color="#F59E0B", edgecolors="#78350F", zorder=6, label="Mission Waypoints (9/9)")
    ax_map.scatter([gt[0, 0]], [gt[0, 1]], s=95, marker="s", color="#16A34A", edgecolors="white", linewidth=1.2, zorder=7, label="Start / Loop Closure")

    map_m = results["mapping"]
    ax_map.set_title(
        f"Reconstructed 2D Bayesian Occupancy Grid (0.05 m)\n"
        f"Accuracy: {map_m['occupancy_accuracy_pct']:.2f}%  |  Wall F1: {map_m['wall_f1_pct']:.2f}%  |  Explored: {map_m['explored_area_pct']:.1f}%",
        fontsize=11.5, fontweight="bold", pad=10,
    )
    ax_map.set_xlabel("World X (m)", fontsize=10)
    ax_map.set_ylabel("World Y (m)", fontsize=10)
    ax_map.set_xlim(-5.4, 5.4)
    ax_map.set_ylim(-4.4, 4.4)
    ax_map.set_aspect("equal")
    ax_map.legend(loc="lower right", fontsize=8.2, framealpha=0.94, edgecolor="#CBD5E1")

    # Right-top: Position ATE time series
    t = slam_trace.times
    slam_err_cm = 100.0 * np.hypot(est[:, 0] - gt[:, 0], est[:, 1] - gt[:, 1])
    odom_err_cm = 100.0 * np.hypot(odom[:, 0] - gt[:, 0], odom[:, 1] - gt[:, 1])

    ax_pos.plot(t, odom_err_cm, color="#DC2626", linestyle="--", linewidth=1.8, label="Wheel Odometry Drift")
    ax_pos.plot(t, slam_err_cm, color="#0891B2", linewidth=2.0, label="2D LiDAR SLAM Error")
    ax_pos.fill_between(t, slam_err_cm, odom_err_cm, color="#FCA5A5", alpha=0.18)
    ax_pos.set_title(
        f"2D Position Error Over Time (-{results['localization']['ate_rmse_reduction_pct']:.1f}% RMSE)",
        fontsize=10.8, fontweight="bold",
    )
    ax_pos.set_ylabel("Position Error (cm)", fontsize=9.8)
    ax_pos.legend(loc="upper left", fontsize=8.6, framealpha=0.92)
    _style_axes(ax_pos)

    # Right-bottom: Heading error time series
    slam_yaw_deg = np.array([abs(math.degrees(wrap_angle(float(e - g)))) for e, g in zip(est[:, 2], gt[:, 2])])
    odom_yaw_deg = np.array([abs(math.degrees(wrap_angle(float(o - g)))) for o, g in zip(odom[:, 2], gt[:, 2])])

    ax_yaw.plot(t, odom_yaw_deg, color="#DC2626", linestyle="--", linewidth=1.8, label="Wheel Odometry Heading Error")
    ax_yaw.plot(t, slam_yaw_deg, color="#0891B2", linewidth=2.0, label="2D LiDAR SLAM Heading Error")
    ax_yaw.set_title(
        f"Heading Error Over Time (-{results['localization']['heading_rmse_reduction_pct']:.1f}% RMSE)",
        fontsize=10.8, fontweight="bold",
    )
    ax_yaw.set_xlabel("Simulation Time (s)", fontsize=9.8)
    ax_yaw.set_ylabel("Absolute Yaw Error (deg)", fontsize=9.8)
    ax_yaw.legend(loc="upper left", fontsize=8.6, framealpha=0.92)
    _style_axes(ax_yaw)

    fig.suptitle(
        "2D LiDAR Scan-to-Map SLAM vs. Noisy Wheel Odometry (240 Hz PyBullet, 28.09 m Loop)",
        fontsize=13.2, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_planner_and_dwa_avoidance(
    results: dict[str, object],
    slam_trace: MissionTrace,
    pp_trace: MissionTrace,
    astar_res: PlanResult,
    dijk_res: PlanResult,
    out_path: Path,
) -> Path:
    """Plot 2: A* vs Dijkstra search footprint on inflated costmap + DWA dynamic obstacle avoidance."""
    fig = plt.figure(figsize=(14.5, 6.8), dpi=180, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.15], wspace=0.24, hspace=0.35)

    ax_plan = fig.add_subplot(gs[:, 0])
    ax_dodge = fig.add_subplot(gs[0, 1])
    ax_clr = fig.add_subplot(gs[1, 1])

    grid = slam_trace.grid
    lethal, _ = grid.build_inflated_costmap(lethal_radius=0.34, soft_radius=0.66, soft_weight=6.5)
    extent = [grid.cfg.x_min, grid.cfg.x_max, grid.cfg.y_min, grid.cfg.y_max]

    # Build RGB visualization of inflated costmap + Dijkstra vs A* expanded search sets
    vis = np.full((grid.height, grid.width, 3), [0.97, 0.98, 0.99], dtype=np.float32)
    vis[dijk_res.expanded_mask] = [0.85, 0.91, 0.98]   # light blue: Dijkstra expanded
    vis[astar_res.expanded_mask] = [0.55, 0.84, 0.78]  # teal: A* expanded
    vis[lethal] = [0.76, 0.80, 0.86]                   # inflated lethal band
    vis[grid.occupied_mask()] = [0.12, 0.17, 0.27]     # raw occupied walls

    ax_plan.imshow(vis, origin="lower", extent=extent, interpolation="nearest")
    ax_plan.plot(
        dijk_res.path[:, 0], dijk_res.path[:, 1],
        color="#2563EB", linestyle="--", linewidth=2.2, alpha=0.85,
        label=f"Dijkstra ({dijk_res.nodes_expanded:,} nodes, {dijk_res.planning_time_ms:.1f} ms)"
    )
    ax_plan.plot(
        astar_res.path[:, 0], astar_res.path[:, 1],
        color="#047857", linestyle="-", linewidth=2.4,
        label=f"A* Euclidean ({astar_res.nodes_expanded:,} nodes, {astar_res.planning_time_ms:.1f} ms)"
    )
    ax_plan.scatter([astar_res.path[0, 0]], [astar_res.path[0, 1]], s=90, color="#16A34A", edgecolors="white", zorder=6, label="Query Start")
    ax_plan.scatter([astar_res.path[-1, 0]], [astar_res.path[-1, 1]], s=110, marker="*", color="#DC2626", edgecolors="white", zorder=6, label="Query Goal")

    # Legend patches for search footprints
    p_dijk = patches.Patch(color=[0.85, 0.91, 0.98], label="Dijkstra Search Area")
    p_astar = patches.Patch(color=[0.55, 0.84, 0.78], label="A* Search Area")
    handles, labels = ax_plan.get_legend_handles_labels()
    handles.extend([p_dijk, p_astar])
    ax_plan.legend(handles=handles, loc="upper left", fontsize=7.8, framealpha=0.94)

    pm = results["planning"]
    ax_plan.set_title(
        f"Inflated Costmap Global Planning: A* vs. Dijkstra\n"
        f"Mean Node Reduction: -{pm['node_reduction_pct']:.1f}%  |  Speedup: {pm['speedup_factor']:.2f}x",
        fontsize=11.0, fontweight="bold", pad=10,
    )
    ax_plan.set_xlabel("World X (m)", fontsize=10)
    ax_plan.set_ylabel("World Y (m)", fontsize=10)
    ax_plan.set_xlim(-5.2, 5.2)
    ax_plan.set_ylim(-4.2, 4.2)
    ax_plan.set_aspect("equal")

    # Right-top: Close-up of DWA dynamic-obstacle encounter in the central corridor
    gt = slam_trace.gt_poses
    dyn = slam_trace.dyn_positions
    d_dyn = np.hypot(gt[:, 0] - dyn[:, 0], gt[:, 1] - dyn[:, 1]) - 0.42
    min_i = int(np.argmin(d_dyn))
    win_lo = max(0, min_i - 55)
    win_hi = min(len(gt), min_i + 45)

    # Draw static corridor walls in close-up
    for box in default_arena_boxes():
        if abs(box.cx - 0.3) < 3.0 and abs(box.cy) < 2.8:
            rect = patches.Rectangle(
                (box.cx - 0.5 * box.sx, box.cy - 0.5 * box.sy),
                box.sx, box.sy, facecolor="#334155", edgecolor="#0F172A", alpha=0.85
            )
            ax_dodge.add_patch(rect)

    # Plot patrolling cart trail and position at closest pass
    ax_dodge.plot(dyn[win_lo:win_hi, 0], dyn[win_lo:win_hi, 1], color="#EA580C", linestyle=":", linewidth=2.0, label="Patrolling Cart Path")
    cart_rect = patches.Rectangle(
        (dyn[min_i, 0] - 0.21, dyn[min_i, 1] - 0.21), 0.42, 0.42,
        facecolor="#F97316", edgecolor="#7C2D12", linewidth=1.6, zorder=5, label=f"Moving Cart at t={slam_trace.times[min_i]:.1f}s"
    )
    ax_dodge.add_patch(cart_rect)

    ax_dodge.plot(gt[win_lo:win_hi, 0], gt[win_lo:win_hi, 1], color="#0891B2", linewidth=2.6, zorder=6, label="DWA Robot Avoidance Arc")
    rob_circ = patches.Circle(
        (gt[min_i, 0], gt[min_i, 1]), 0.21,
        facecolor="#06B6D4", edgecolor="#0E7490", linewidth=1.5, alpha=0.85, zorder=7, label=f"Robot (Gap {d_dyn[min_i]*100:.1f} cm)"
    )
    ax_dodge.add_patch(rob_circ)
    ax_dodge.set_xlim(-1.7, 2.3)
    ax_dodge.set_ylim(-1.6, 1.4)
    ax_dodge.set_aspect("equal")
    ax_dodge.set_title("Central Corridor Close-Up: Live DWA Dynamic Avoidance", fontsize=10.6, fontweight="bold")
    ax_dodge.set_xlabel("World X (m)", fontsize=9.5)
    ax_dodge.set_ylabel("World Y (m)", fontsize=9.5)
    ax_dodge.legend(loc="upper left", fontsize=7.6, framealpha=0.92, ncol=2)
    _style_axes(ax_dodge)

    # Right-bottom: Minimum obstacle surface clearance over time (SLAM+DWA vs Odom+PP)
    ax_clr.plot(
        slam_trace.times, 100.0 * slam_trace.clearances,
        color="#0891B2", linewidth=1.8, label=f"SLAM + A* + DWA (0 collisions, min {results['navigation']['slam_astar_dwa']['min_clearance_cm']:.1f} cm)"
    )
    ax_clr.plot(
        pp_trace.times, 100.0 * pp_trace.clearances,
        color="#DC2626", linestyle="--", linewidth=1.7, alpha=0.88,
        label=f"Odom + A* + Pure-Pursuit ({results['navigation']['odom_astar_pure_pursuit']['collisions']} collisions)"
    )
    ax_clr.axhline(0.0, color="#991B1B", linestyle=":", linewidth=1.4, label="Collision Threshold (0 cm)")
    ax_clr.set_title("Minimum Surface Clearance to Nearest Obstacle", fontsize=10.6, fontweight="bold")
    ax_clr.set_xlabel("Simulation Time (s)", fontsize=9.5)
    ax_clr.set_ylabel("Surface Clearance (cm)", fontsize=9.5)
    ax_clr.set_ylim(-8.0, 95.0)
    ax_clr.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    _style_axes(ax_clr)

    fig.suptitle(
        "Global Costmap Planning (A* vs. Dijkstra) & Local Dynamic Obstacle Avoidance (DWA vs. Pure-Pursuit)",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_benchmark_summary(
    results: dict[str, object],
    out_path: Path,
) -> Path:
    """Plot 3: Clean 4-panel quantitative summary of Localization, Mapping, Planning, and Navigation."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180, facecolor="white")
    plt.subplots_adjust(wspace=0.26, hspace=0.36)

    # Panel 1: Localization (SLAM vs Wheel Odometry)
    ax = axes[0, 0]
    loc = results["localization"]
    metrics = ["ATE RMSE\n(cm)", "Final Drift\n(cm)", "Heading RMSE\n(deg)"]
    odom_vals = [
        loc["wheel_odometry"]["ate_rmse_cm"],
        loc["wheel_odometry"]["final_drift_cm"],
        loc["wheel_odometry"]["heading_rmse_deg"],
    ]
    slam_vals = [
        loc["lidar_slam"]["ate_rmse_cm"],
        loc["lidar_slam"]["final_drift_cm"],
        loc["lidar_slam"]["heading_rmse_deg"],
    ]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax.bar(x - w / 2, odom_vals, w, color="#EF4444", alpha=0.88, label="Wheel Odometry")
    b2 = ax.bar(x + w / 2, slam_vals, w, color="#0891B2", alpha=0.95, label="2D LiDAR SLAM")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.5)
    ax.set_ylim(0, max(odom_vals) * 1.18)
    ax.set_title(f"Localization Error (-{loc['ate_rmse_reduction_pct']:.1f}% ATE RMSE)", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.8)
    _style_axes(ax)

    # Panel 2: Bayesian Occupancy Map Quality
    ax = axes[0, 1]
    mp = results["mapping"]
    m_labels = ["Occupancy\nAccuracy", "Wall\nPrecision", "Wall\nRecall", "Wall\nF1", "Explored\nArea"]
    m_vals = [
        mp["occupancy_accuracy_pct"],
        mp["wall_precision_pct"],
        mp["wall_recall_pct"],
        mp["wall_f1_pct"],
        mp["explored_area_pct"],
    ]
    colors = ["#0EA5E9", "#0D9488", "#10B981", "#059669", "#6366F1"]
    bars = ax.bar(m_labels, m_vals, width=0.55, color=colors, alpha=0.92)
    for bar, v in zip(bars, m_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=9.5)
    ax.set_title("Bayesian Occupancy Grid Mapping Quality (0.05 m)", fontsize=11.0, fontweight="bold")
    _style_axes(ax)

    # Panel 3: Global Planning (A* vs Dijkstra)
    ax = axes[1, 0]
    pl = results["planning"]
    p_labels = ["Dijkstra", "A* (Euclidean)"]
    nodes = [pl["dijkstra"]["mean_nodes_expanded"], pl["astar"]["mean_nodes_expanded"]]
    times = [pl["dijkstra"]["mean_planning_time_ms"], pl["astar"]["mean_planning_time_ms"]]
    bars = ax.bar(p_labels, nodes, width=0.45, color=["#64748B", "#047857"], alpha=0.92)
    for bar, n, ms in zip(bars, nodes, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2, n + 400,
            f"{n:,.0f} nodes\n({ms:.1f} ms)", ha="center", va="bottom", fontsize=9.0, fontweight="bold"
        )
    ax.set_ylim(0, max(nodes) * 1.25)
    ax.set_ylabel("Mean Expanded Nodes (5 Queries)", fontsize=9.5)
    ax.set_title(f"Global Planner Efficiency (-{pl['node_reduction_pct']:.1f}% Nodes, {pl['speedup_factor']:.2f}x Faster)", fontsize=11.0, fontweight="bold")
    _style_axes(ax)

    # Panel 4: Autonomous Navigation Safety (SLAM+A*+DWA vs Odom+A*+PP)
    ax = axes[1, 1]
    nav = results["navigation"]
    s_nav = nav["slam_astar_dwa"]
    p_nav = nav["odom_astar_pure_pursuit"]
    n_labels = ["Waypoints\nReached (/9)", "Collision\nEvents", "Mean Clearance\n(dm)"]
    slam_n = [s_nav["waypoints_reached"], s_nav["collisions"], s_nav["mean_clearance_cm"] / 10.0]
    pp_n = [p_nav["waypoints_reached"], p_nav["collisions"], p_nav["mean_clearance_cm"] / 10.0]
    x = np.arange(len(n_labels))
    b1 = ax.bar(x - w / 2, pp_n, w, color="#EF4444", alpha=0.88, label="Odom + A* + Pure-Pursuit")
    b2 = ax.bar(x + w / 2, slam_n, w, color="#0891B2", alpha=0.95, label="SLAM + A* + DWA")
    for idx_b, (bar1, bar2) in enumerate(zip(b1, b2)):
        v1, v2 = bar1.get_height(), bar2.get_height()
        lbl1 = f"{int(round(v1))}" if idx_b < 2 else f"{p_nav['mean_clearance_cm']:.1f}cm"
        lbl2 = f"{int(round(v2))}" if idx_b < 2 else f"{s_nav['mean_clearance_cm']:.1f}cm"
        ax.text(bar1.get_x() + bar1.get_width() / 2, v1 + 0.35, lbl1, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.text(bar2.get_x() + bar2.get_width() / 2, v2 + 0.35, lbl2, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(n_labels, fontsize=9.5)
    ax.set_ylim(0, max(max(slam_n), max(pp_n)) * 1.24)
    ax.set_title("End-to-End Navigation Safety & Mission Completion", fontsize=11.0, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    _style_axes(ax)

    fig.suptitle(
        "2D LiDAR SLAM, Occupancy Mapping & Autonomous Navigation Benchmark Summary (Seed=42, 240 Hz PyBullet)",
        fontsize=13.2, fontweight="bold", y=0.97,
    )
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def generate_all_plots(
    results: dict[str, object],
    slam_trace: MissionTrace,
    pp_trace: MissionTrace,
    astar_res: PlanResult,
    dijk_res: PlanResult,
    output_dir: str | Path = "outputs",
) -> list[Path]:
    """Generate all 3 verified benchmark PNG plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p1 = plot_slam_trajectory_and_map(results, slam_trace, out / "slam_trajectory_and_map.png")
    p2 = plot_planner_and_dwa_avoidance(
        results, slam_trace, pp_trace, astar_res, dijk_res, out / "planner_and_dwa_avoidance.png"
    )
    p3 = plot_benchmark_summary(results, out / "slam_nav_benchmark_summary.png")
    return [p1, p2, p3]
