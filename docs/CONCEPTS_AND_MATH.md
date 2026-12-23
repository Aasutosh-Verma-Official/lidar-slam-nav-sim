# Concepts, Mathematics & Engineering Notes

This document explains the engineering story behind `lidar-slam-nav-sim` using the STAR framework (Situation, Task, Action, Result), followed by a clear mathematical breakdown and glossary of every core term used in the codebase.

---

## Engineering Summary (STAR)

- **Situation:** Indoor autonomous mobile robots rarely have GPS or a pre-built map. Relying on wheel encoders alone causes heading and position drift within seconds, while relying on a static path planner fails as soon as a person or warehouse cart crosses a corridor.
- **Task:** Build a reproducible, physics-verified 2D LiDAR SLAM and navigation stack from scratch in Python and 240 Hz PyBullet that maps an unknown multi-room environment, localizes accurately despite noisy sensors, plans globally on an inflated costmap, and avoids a moving obstacle without collisions.
- **Action:**
  1. Created a procedural differential-drive robot URDF with actuated drive wheels, low-friction casters, and a top-mounted 180-beam 360-degree LiDAR turret inside a 10 m by 8 m multi-room arena with a patrolling dynamic obstacle.
  2. Modeled realistic sensor imperfections: 1.5 cm Gaussian LiDAR range noise, 2% ray dropout/outliers, left/right wheel radius calibration bias (-0.4% and +0.5%), and wheel-slip Gaussian noise.
  3. Implemented a 0.05 m Bayesian log-odds occupancy grid with Bresenham ray tracing and Euclidean distance-transform costmap inflation.
  4. Built a two-stage 2D scan-to-map SLAM front end combining multi-resolution coarse-to-fine correlative grid search with inlier-weighted Gauss-Newton sub-cell refinement.
  5. Implemented 8-connected A* and Dijkstra global planners plus a vectorized Dynamic Window Approach (DWA) local controller that evaluates live LiDAR points over short circular-arc rollouts.
- **Result:** On the deterministic 28.09 m loop (seed 42), SLAM cut 2D ATE RMSE by **92.31%** (3.64 cm vs. 47.34 cm wheel odometry) and heading RMSE by **94.82%** (0.53 deg vs. 10.24 deg). The reconstructed map reached **95.15% occupancy accuracy** and **97.04% wall F1** across **99.43%** of the arena. A* expanded **53.63%** fewer nodes than Dijkstra, and **SLAM + A* + DWA** completed **9/9** waypoints with **0 collisions** (compared to 3/9 waypoints and 13 collisions for Odometry + A* + Pure-Pursuit).

---

## Mathematical Foundations

### 1. Differential-Drive Wheel Odometry
Given wheel radius $r$, wheel track $L$, and left/right encoder increments $\Delta \theta_L, \Delta \theta_R$:

$$\Delta s_L = r \Delta \theta_L, \quad \Delta s_R = r \Delta \theta_R$$
$$\Delta s = \frac{\Delta s_L + \Delta s_R}{2}, \quad \Delta \theta = \frac{\Delta s_R - \Delta s_L}{L}$$

Using midpoint integration, the predicted pose update is:

$$x_{t} = x_{t-1} + \Delta s \cos\left(\theta_{t-1} + \frac{\Delta \theta}{2}\right), \quad y_{t} = y_{t-1} + \Delta s \sin\left(\theta_{t-1} + \frac{\Delta \theta}{2}\right), \quad \theta_{t} = \text{wrap}(\theta_{t-1} + \Delta \theta)$$

### 2. Bayesian Log-Odds Occupancy Grid Mapping
Each map cell $m_i$ stores its occupancy probability $p_i = P(m_i = \text{occ} \mid z_{1:t}, x_{1:t})$ in log-odds form:

$$\ell_i = \log\left(\frac{p_i}{1 - p_i}\right), \quad p_i = \frac{1}{1 + e^{-\ell_i}}$$

For every LiDAR ray from the robot cell to the beam endpoint, Bresenham's integer line algorithm enumerates the traversed cells. The recursive Bayesian update reduces to clamped addition:

$$\ell_i^{(t)} = \text{clip}\left(\ell_i^{(t-1)} + \Delta \ell, \; \ell_{\min}, \; \ell_{\max}\right)$$

where $\Delta \ell = -0.55$ for free interior cells along the ray and $\Delta \ell = +0.95$ for a valid obstacle hit endpoint. Clamping to $[-4.5, 4.5]$ prevents over-confidence so that free rays quickly erase transient hits after a moving obstacle passes.

### 3. 2D SE(2) Scan-to-Map SLAM
A robot pose $x = [x, y, \theta]^T \in SE(2)$ maps a local LiDAR endpoint $p_k = [p_{kx}, p_{ky}]^T$ into world coordinates:

$$T(x) p_k = \begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} p_{kx} \\ p_{ky} \end{bmatrix}$$

Let $M(w) \in [0, 1]$ denote the Gaussian-smoothed obstacle likelihood field built from the current occupied cells. Scan matching solves:

$$x^* = \arg\max_{x} \left( \frac{1}{N} \sum_{k=1}^{N} M(T(x) p_k) - \lambda_{xy} \|x_{xy} - \hat{x}_{xy}\|^2 - \lambda_{\theta} (\theta - \hat{\theta})^2 \right)$$

1. **Coarse-to-fine correlative search:** Evaluates a vectorized 3D grid of $(\Delta x, \Delta y, \Delta \theta)$ offsets around the odometry prior $\hat{x}$, first on a smooth field ($\sigma = 2.2$ cells) and then on a sharp field ($\sigma = 1.0$ cell).
2. **Inlier-weighted Gauss-Newton refinement:** Minimizes $\sum_{k \in \mathcal{I}} (1 - M(T(x) p_k))^2$ over inlier points ($M > 0.12$) using bilinearly interpolated spatial gradients $(\partial M / \partial x, \partial M / \partial y)$ and Levenberg-Marquardt damping. Filtering to inliers keeps unmapped walls, dropout outliers, and the moving cart from pulling the pose estimate.

### 4. Localization Metric: 2D ATE RMSE
Absolute Trajectory Error (ATE) Root Mean Square Error measures overall global positioning accuracy over $T$ timesteps:

$$\text{ATE}_{\text{RMSE}} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} \left( (\hat{x}_t - x_t^{\text{gt}})^2 + (\hat{y}_t - y_t^{\text{gt}})^2 \right)}$$

### 5. Inflated Costmap & A* vs. Dijkstra Global Planning
Using the exact Euclidean Distance Transform (EDT), every grid cell stores its distance $d(c)$ in meters to the nearest occupied cell. Cells with $d(c) \le r_{\text{lethal}}$ (0.34 m) are marked impassable. Cells in $(r_{\text{lethal}}, r_{\text{soft}})$ (0.34 m to 0.66 m) receive a quadratic soft penalty so planned paths naturally stay centered through doorways and corridors.

Both Dijkstra and A* minimize the cumulative traversal cost $g(n)$, with priority $f(n) = g(n) + h(n)$:
- **Dijkstra:** $h(n) = 0$ (uniform expansion in all directions).
- **A*:** $h(n) = \|n - n_{\text{goal}}\|_2 \cdot \text{res}$ (Euclidean distance). Because the minimum edge cost per meter is $1.0$, this heuristic never overestimates the true remaining cost (it is admissible), so A* preserves path optimality while expanding far fewer nodes.

### 6. Dynamic Window Approach (DWA) Local Control
At each 20 Hz control tick, DWA restricts candidate commands $(v, \omega)$ to the dynamic window reachable within the robot's velocity and acceleration limits:

$$v \in [\max(v_{\min}, v_c - a_v \Delta t), \; \min(v_{\max}, v_c + a_v \Delta t)], \quad \omega \in [\max(-\omega_{\max}, \omega_c - a_\omega \Delta t), \; \min(\omega_{\max}, \omega_c + a_\omega \Delta t)]$$

For each candidate pair, the controller rolls out a circular arc over horizon $T = 0.85\text{ s}$, computes exact minimum distance to the live 2D LiDAR point cloud, rejects unsafe arcs below the robot radius plus safety margin, and picks the feasible command maximizing:

$$J(v, \omega) = w_h \cdot \text{heading} + w_p \cdot \text{progress} + w_c \cdot \text{clearance} + w_v \cdot \text{velocity}$$

---

## Glossary of Key Terms

- **2D LiDAR (Light Detection and Ranging):** A spinning laser sensor that measures distances to surrounding surfaces across a 360-degree horizontal plane.
- **Occupancy Grid:** A 2D raster map where each cell holds the probability that the space is occupied by an obstacle, free, or still unknown.
- **Log-Odds:** The logarithm of the odds ratio $p / (1 - p)$, used so Bayesian probability updates become fast additions instead of multiplications.
- **Bresenham Ray Casting:** An exact integer algorithm for finding every grid cell crossed by a straight line between two cells.
- **Likelihood Field:** A Gaussian-blurred version of the occupied map cells that gives scan matching a smooth gradient instead of sharp binary edges.
- **SE(2) Pose:** A 2D rigid-body position and heading $(x, y, \theta)$ in the Special Euclidean group of planar translations and rotations.
- **Correlative Scan Matching:** Searching over a grid of candidate $(x, y, \theta)$ poses to find the alignment where LiDAR endpoints best overlap known map walls.
- **Gauss-Newton Refinement:** An iterative nonlinear least-squares method that uses local map gradients to refine a pose to sub-cell accuracy.
- **Dead Reckoning:** Estimating position solely by integrating wheel encoder increments without external sensor corrections; errors grow without bound over distance.
- **ATE RMSE:** Absolute Trajectory Error Root Mean Square Error, the standard benchmark metric comparing an estimated robot path against ground truth.
- **Inflated Costmap:** A planning grid where obstacles are expanded by the robot's physical radius plus a safety buffer so the robot can be planned as a single point.
- **Admissible Heuristic:** A goal-distance estimate $h(n)$ that never exceeds the true shortest-path cost, guaranteeing that A* finds an optimal path.
- **Dynamic Window Approach (DWA):** A real-time local obstacle-avoidance controller that scores short-horizon velocity arcs directly against live sensor points.
- **Pure-Pursuit:** A geometric path-tracking controller that steers toward a lookahead point on a fixed path without accounting for unexpected moving obstacles.
