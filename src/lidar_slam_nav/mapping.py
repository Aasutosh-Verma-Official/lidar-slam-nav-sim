"""Bayesian log-odds 2D occupancy grid mapping, inflated costmaps, and GT evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

from .scene import BoxObstacle


@dataclass(frozen=True)
class GridConfig:
    """2D occupancy grid dimensions and Bayesian log-odds parameters."""

    x_min: float = -5.6
    x_max: float = 5.6
    y_min: float = -4.6
    y_max: float = 4.6
    resolution: float = 0.05  # 5 cm cells
    l_occ: float = 0.95       # log-odds increment for hit cell
    l_free: float = -0.55     # log-odds decrement for free ray cells
    l_min: float = -4.5
    l_max: float = 4.5
    occ_threshold: float = 0.45
    free_threshold: float = -0.35


def bresenham_line(x0: int, y0: int, x1: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact integer Bresenham line algorithm returning (xs, ys) cell coordinates."""
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    xs: list[int] = []
    ys: list[int] = []
    x, y = x0, y0
    while True:
        xs.append(x)
        ys.append(y)
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return np.asarray(xs, dtype=np.int32), np.asarray(ys, dtype=np.int32)


class OccupancyGridMap:
    """Bayesian log-odds 2D occupancy grid with inflated planning costmap."""

    def __init__(self, cfg: GridConfig | None = None) -> None:
        self.cfg = cfg or GridConfig()
        self.width = int(round((self.cfg.x_max - self.cfg.x_min) / self.cfg.resolution))
        self.height = int(round((self.cfg.y_max - self.cfg.y_min) / self.cfg.resolution))
        # Stored as [row=iy, col=ix]
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self._likelihood_cache: dict[float, np.ndarray] = {}
        self._likelihood_dirty: bool = True

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world (x, y) meters to grid (ix, iy) indices."""
        ix = int(math.floor((x - self.cfg.x_min) / self.cfg.resolution))
        iy = int(math.floor((y - self.cfg.y_min) / self.cfg.resolution))
        return ix, iy

    def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        """Convert grid (ix, iy) cell center to world (x, y) meters."""
        x = self.cfg.x_min + (ix + 0.5) * self.cfg.resolution
        y = self.cfg.y_min + (iy + 0.5) * self.cfg.resolution
        return x, y

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height

    def update_scan(
        self,
        pose: np.ndarray,
        beam_angles: np.ndarray,
        ranges: np.ndarray,
        valid_hits: np.ndarray,
    ) -> None:
        """Integrate a 2D LiDAR scan into the log-odds grid using Bresenham ray tracing."""
        rx, ry, ryaw = float(pose[0]), float(pose[1]), float(pose[2])
        ix0, iy0 = self.world_to_grid(rx, ry)
        if not self.in_bounds(ix0, iy0):
            return

        world_angles = ryaw + beam_angles
        ex = rx + ranges * np.cos(world_angles)
        ey = ry + ranges * np.sin(world_angles)

        ix_end = np.floor((ex - self.cfg.x_min) / self.cfg.resolution).astype(np.int32)
        iy_end = np.floor((ey - self.cfg.y_min) / self.cfg.resolution).astype(np.int32)

        lo = self.log_odds
        l_free = self.cfg.l_free
        l_occ = self.cfg.l_occ
        w, h = self.width, self.height

        for i in range(len(ranges)):
            x1 = int(ix_end[i])
            y1 = int(iy_end[i])
            xs, ys = bresenham_line(ix0, iy0, x1, y1)
            mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            xs = xs[mask]
            ys = ys[mask]
            if len(xs) == 0:
                continue
            if valid_hits[i] and len(xs) >= 1:
                if len(xs) > 1:
                    lo[ys[:-1], xs[:-1]] += l_free
                lo[ys[-1], xs[-1]] += l_occ
            else:
                lo[ys, xs] += l_free

        np.clip(lo, self.cfg.l_min, self.cfg.l_max, out=lo)
        self._likelihood_dirty = True

    def probability_grid(self) -> np.ndarray:
        """Return occupancy probability P(occ) in [0, 1] for each cell."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def occupied_mask(self) -> np.ndarray:
        """Return boolean mask of cells classified as occupied."""
        return self.log_odds > self.cfg.occ_threshold

    def free_mask(self) -> np.ndarray:
        """Return boolean mask of cells classified as free."""
        return self.log_odds < self.cfg.free_threshold

    def likelihood_field(self, sigma_cells: float = 1.10) -> np.ndarray:
        """Return a smooth Gaussian-blurred obstacle likelihood field for scan matching."""
        if self._likelihood_dirty:
            self._likelihood_cache.clear()
            self._likelihood_dirty = False
        key = round(float(sigma_cells), 2)
        if key not in self._likelihood_cache:
            occ = (self.log_odds > self.cfg.occ_threshold).astype(np.float32)
            blurred = gaussian_filter(occ, sigma=key, mode="constant", cval=0.0)
            peak = float(np.max(blurred))
            if peak > 1e-6:
                blurred = blurred / peak
            self._likelihood_cache[key] = blurred
        return self._likelihood_cache[key]

    def build_inflated_costmap(
        self,
        lethal_radius: float = 0.29,
        soft_radius: float = 0.56,
        soft_weight: float = 6.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build lethal obstacle mask and soft traversal costmap via Euclidean EDT.

        Returns:
            (lethal_mask, soft_cost) where lethal_mask is bool [H, W] and
            soft_cost is float32 [H, W] >= 0.0.
        """
        occ = self.occupied_mask()
        # Distance in meters from every cell to nearest occupied cell
        dist_m = distance_transform_edt(~occ) * self.cfg.resolution
        lethal_mask = dist_m <= lethal_radius

        soft_cost = np.zeros_like(dist_m, dtype=np.float32)
        in_band = (dist_m > lethal_radius) & (dist_m < soft_radius)
        if np.any(in_band):
            ratio = (soft_radius - dist_m[in_band]) / max(soft_radius - lethal_radius, 1e-4)
            soft_cost[in_band] = (soft_weight * (ratio ** 2)).astype(np.float32)

        return lethal_mask, soft_cost


def rasterize_ground_truth_grid(
    boxes: list[BoxObstacle],
    cfg: GridConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize exact analytical static arena walls/pillars onto the occupancy grid.

    Returns:
        (gt_occupied, arena_interior_mask) both bool [H, W].
    """
    c = cfg or GridConfig()
    width = int(round((c.x_max - c.x_min) / c.resolution))
    height = int(round((c.y_max - c.y_min) / c.resolution))
    xs = c.x_min + (np.arange(width) + 0.5) * c.resolution
    ys = c.y_min + (np.arange(height) + 0.5) * c.resolution
    xx, yy = np.meshgrid(xs, ys)

    gt_occ = np.zeros((height, width), dtype=bool)
    for box in boxes:
        in_x = np.abs(xx - box.cx) <= (0.5 * box.sx + 0.005)
        in_y = np.abs(yy - box.cy) <= (0.5 * box.sy + 0.005)
        gt_occ |= (in_x & in_y)

    # Interior arena mask (inside perimeter wall outer bounds)
    interior = (np.abs(xx) <= 5.09) & (np.abs(yy) <= 4.09)
    return gt_occ, interior


def evaluate_map_against_ground_truth(
    grid: OccupancyGridMap,
    boxes: list[BoxObstacle],
) -> dict[str, float]:
    """Evaluate reconstructed Bayesian occupancy grid against exact static arena geometry.

    Because a 2D LiDAR only observes the visible surface (front face) of thick walls
    and not the solid interior of a 0.18 m wall, wall recall is evaluated against
    the observable wall-surface cells (occupied cells adjacent to free interior space),
    with a 1-cell (5 cm) localization/discretization tolerance.
    """
    gt_occ, interior = rasterize_ground_truth_grid(boxes, grid.cfg)
    est_occ = grid.occupied_mask()
    est_free = grid.free_mask()
    explored = (est_occ | est_free) & interior

    # Observable wall surface: GT occupied cells adjacent to GT free interior cells
    gt_free_interior = (~gt_occ) & interior
    gt_surface = gt_occ & binary_dilation(gt_free_interior, iterations=1)

    # 1-cell tolerance bands for discretization boundary effects
    gt_occ_tol = binary_dilation(gt_occ, iterations=1)
    est_occ_tol = binary_dilation(est_occ, iterations=1)

    # Cell occupancy accuracy on explored interior cells
    # A cell is correct if (est_free and not gt_occ) or (est_occ and gt_occ_tol)
    correct_free = est_free & (~gt_occ) & interior
    correct_occ = est_occ & gt_occ_tol & interior
    explored_count = int(np.sum(explored))
    occ_accuracy = 100.0 * float(np.sum(correct_free | correct_occ)) / max(explored_count, 1)

    # Explored interior area percentage (relative to navigable free + surface cells)
    observable_interior = gt_free_interior | gt_surface
    explored_pct = 100.0 * float(np.sum(explored & observable_interior)) / max(
        int(np.sum(observable_interior)), 1
    )

    # Wall surface precision, recall, F1 (within 1-cell = 5 cm tolerance)
    est_occ_int = est_occ & interior
    tp_prec = int(np.sum(est_occ_int & gt_occ_tol))
    precision = 100.0 * tp_prec / max(int(np.sum(est_occ_int)), 1)

    # Recall over explored observable wall surface
    explored_surface = gt_surface & binary_dilation(explored, iterations=1)
    tp_rec = int(np.sum(explored_surface & est_occ_tol))
    recall = 100.0 * tp_rec / max(int(np.sum(explored_surface)), 1)

    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-6 else 0.0

    return {
        "occupancy_accuracy_pct": round(occ_accuracy, 2),
        "wall_precision_pct": round(precision, 2),
        "wall_recall_pct": round(recall, 2),
        "wall_f1_pct": round(f1, 2),
        "explored_area_pct": round(explored_pct, 2),
        "explored_cells": explored_count,
    }
