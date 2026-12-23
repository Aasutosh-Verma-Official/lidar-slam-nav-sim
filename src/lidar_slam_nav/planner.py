"""Global path planning on inflated 2D occupancy costmaps: A* vs. Dijkstra."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
import numpy as np

from .mapping import OccupancyGridMap, bresenham_line


@dataclass
class PlanResult:
    """Output of a single global grid-planning query."""

    algorithm: str
    success: bool
    path: np.ndarray              # (K, 2) world coordinates
    raw_grid_path: list[tuple[int, int]]
    nodes_expanded: int
    expanded_mask: np.ndarray     # bool [H, W] cells popped from open set
    planning_time_ms: float
    path_length_m: float


_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def _nearest_free_cell(
    lethal_mask: np.ndarray, ix: int, iy: int, max_radius: int = 12
) -> tuple[int, int]:
    """If (ix, iy) lies inside an inflated lethal cell, snap to the closest free cell."""
    h, w = lethal_mask.shape
    ix = max(0, min(w - 1, ix))
    iy = max(0, min(h - 1, iy))
    if not lethal_mask[iy, ix]:
        return ix, iy

    best = (ix, iy)
    best_d2 = 1e18
    for r in range(1, max_radius + 1):
        found = False
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if abs(dx) != r and abs(dy) != r:
                    continue
                nx, ny = ix + dx, iy + dy
                if 0 <= nx < w and 0 <= ny < h and not lethal_mask[ny, nx]:
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (nx, ny)
                        found = True
        if found:
            return best
    return best


def _line_of_sight_free(
    lethal_mask: np.ndarray, p0: tuple[int, int], p1: tuple[int, int]
) -> bool:
    xs, ys = bresenham_line(p0[0], p0[1], p1[0], p1[1])
    return not bool(np.any(lethal_mask[ys, xs]))


def smooth_and_resample_path(
    grid: OccupancyGridMap,
    lethal_mask: np.ndarray,
    grid_path: list[tuple[int, int]],
    spacing_m: float = 0.20,
    soft_cost: np.ndarray | None = None,
) -> np.ndarray:
    """Apply line-of-sight shortcutting and uniform arc-length resampling."""
    if not grid_path:
        return np.zeros((0, 2), dtype=float)
    if len(grid_path) <= 2:
        pts = [grid.grid_to_world(ix, iy) for ix, iy in grid_path]
        return np.asarray(pts, dtype=float)

    # Greedy line-of-sight shortcutting (never cut corners into high soft-cost zones)
    if soft_cost is not None:
        shortcut_block = lethal_mask | (soft_cost > 0.65)
    else:
        shortcut_block = lethal_mask
    pruned: list[tuple[int, int]] = [grid_path[0]]
    i = 0
    n = len(grid_path)
    while i < n - 1:
        j = n - 1
        while j > i + 1:
            if _line_of_sight_free(shortcut_block, grid_path[i], grid_path[j]):
                break
            j -= 1
        pruned.append(grid_path[j])
        i = j

    world_pts = np.asarray([grid.grid_to_world(ix, iy) for ix, iy in pruned], dtype=float)

    # Uniform resampling along polyline
    out: list[np.ndarray] = [world_pts[0]]
    for k in range(len(world_pts) - 1):
        p0 = world_pts[k]
        p1 = world_pts[k + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-6:
            continue
        steps = max(1, int(math.ceil(seg_len / spacing_m)))
        for s in range(1, steps + 1):
            alpha = s / steps
            out.append((1.0 - alpha) * p0 + alpha * p1)
    return np.asarray(out, dtype=float)


def compute_path_length(path: np.ndarray) -> float:
    """Compute Euclidean arc length of a 2D polyline in meters."""
    if len(path) < 2:
        return 0.0
    diffs = np.diff(path, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def plan_grid_path(
    grid: OccupancyGridMap,
    lethal_mask: np.ndarray,
    soft_cost: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    algorithm: str = "astar",
    smooth: bool = True,
) -> PlanResult:
    """Run 8-connected A* (Euclidean heuristic) or Dijkstra on the inflated costmap."""
    algo = algorithm.lower()
    if algo not in ("astar", "dijkstra"):
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    t0 = time.perf_counter()
    h, w = lethal_mask.shape
    res = grid.cfg.resolution

    sx, sy = grid.world_to_grid(start_xy[0], start_xy[1])
    gx, gy = grid.world_to_grid(goal_xy[0], goal_xy[1])
    sx, sy = _nearest_free_cell(lethal_mask, sx, sy)
    gx, gy = _nearest_free_cell(lethal_mask, gx, gy)

    g_score = np.full((h, w), np.inf, dtype=np.float64)
    g_score[sy, sx] = 0.0
    closed = np.zeros((h, w), dtype=bool)
    parent_x = np.full((h, w), -1, dtype=np.int32)
    parent_y = np.full((h, w), -1, dtype=np.int32)

    use_heuristic = algo == "astar"
    h0 = math.hypot(gx - sx, gy - sy) * res if use_heuristic else 0.0
    open_heap: list[tuple[float, int, int, int]] = [(h0, 0, sx, sy)]
    tie = 0
    nodes_expanded = 0
    found = False

    while open_heap:
        _, _, cx, cy = heapq.heappop(open_heap)
        if closed[cy, cx]:
            continue
        closed[cy, cx] = True
        nodes_expanded += 1

        if cx == gx and cy == gy:
            found = True
            break

        cur_g = g_score[cy, cx]
        for dx, dy, step_cells in _NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if nx < 0 or nx >= w or ny < 0 or ny >= h:
                continue
            if closed[ny, nx] or lethal_mask[ny, nx]:
                continue
            # Prevent diagonal corner-cutting through lethal obstacles
            if dx != 0 and dy != 0:
                if lethal_mask[cy, nx] or lethal_mask[ny, cx]:
                    continue

            step_cost = step_cells * res * (1.0 + float(soft_cost[ny, nx]))
            tentative_g = cur_g + step_cost
            if tentative_g < g_score[ny, nx]:
                g_score[ny, nx] = tentative_g
                parent_x[ny, nx] = cx
                parent_y[ny, nx] = cy
                tie += 1
                heur = math.hypot(gx - nx, gy - ny) * res if use_heuristic else 0.0
                heapq.heappush(open_heap, (tentative_g + heur, tie, nx, ny))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not found:
        return PlanResult(
            algorithm=algo,
            success=False,
            path=np.zeros((0, 2), dtype=float),
            raw_grid_path=[],
            nodes_expanded=nodes_expanded,
            expanded_mask=closed,
            planning_time_ms=elapsed_ms,
            path_length_m=0.0,
        )

    # Reconstruct grid path
    grid_path: list[tuple[int, int]] = []
    px, py = gx, gy
    while px != -1 and py != -1:
        grid_path.append((px, py))
        if px == sx and py == sy:
            break
        nx = int(parent_x[py, px])
        ny = int(parent_y[py, px])
        px, py = nx, ny
    grid_path.reverse()

    if smooth:
        world_path = smooth_and_resample_path(
            grid, lethal_mask, grid_path, spacing_m=0.20, soft_cost=soft_cost
        )
    else:
        world_path = np.asarray(
            [grid.grid_to_world(ix, iy) for ix, iy in grid_path], dtype=float
        )

    return PlanResult(
        algorithm=algo,
        success=True,
        path=world_path,
        raw_grid_path=grid_path,
        nodes_expanded=nodes_expanded,
        expanded_mask=closed,
        planning_time_ms=elapsed_ms,
        path_length_m=compute_path_length(world_path),
    )
