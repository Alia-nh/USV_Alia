"""
path_planning.py
----------------
Weighted A* with a mandatory via-waypoint (S → WP → G).

The grid uses a two-phase state: phase 0 = heading to WP,
phase 1 = heading to Goal. This mirrors the MATLAB implementation.

Coordinates are always in METRES; conversion to/from grid cells
is done internally via `cell_size`.
"""

import heapq
import numpy as np
from typing import Optional
from scipy.ndimage import distance_transform_edt

from utils import remove_dups


# ──────────────────────────────────────────────────────────────
#  Helper: occupancy map → distance map (metres)
# ──────────────────────────────────────────────────────────────

def build_distance_map(occ_map: np.ndarray,
                       cell_size: float) -> np.ndarray:
    """
    Euclidean distance transform of the free space,
    returned in metres.

    Parameters
    ----------
    occ_map   : (NY, NX) binary occupancy grid  (1 = obstacle)
    cell_size : metres per cell

    Returns
    -------
    dist_m : (NY, NX) distance to nearest obstacle in metres
    """
    # distance_transform_edt returns distances in *cells*
    dist_cells = distance_transform_edt(occ_map == 0)
    return dist_cells * cell_size


# ──────────────────────────────────────────────────────────────
#  Main A* via-WP planner
# ──────────────────────────────────────────────────────────────

def weighted_astar_via(occ_map: np.ndarray,
                       start_xy: np.ndarray,
                       wp_xy: np.ndarray,
                       goal_xy: np.ndarray,
                       epsilon: float,
                       safe_dist_plan: float,
                       cell_size: float) -> Optional[np.ndarray]:
    """
    Weighted A* that forces passage through `wp_xy` (via-waypoint).

    Uses a 2-phase state:
      Phase 0: S → WP
      Phase 1: WP → G

    Parameters
    ----------
    occ_map        : (NY, NX) binary occupancy grid
    start_xy       : [x, y] in metres
    wp_xy          : [x, y] in metres
    goal_xy        : [x, y] in metres
    epsilon        : A* weight (>1 = faster, less optimal)
    safe_dist_plan : minimum clearance from obstacles (metres)
    cell_size      : metres per cell

    Returns
    -------
    path : (N, 2) ndarray in metres, or None if not found
    """
    NY, NX = occ_map.shape

    # ---- coordinate helpers ----
    def m2cell(x, y):
        """metres → (col, row) 0-based cell indices (clamped)."""
        col = int(np.clip(round(x / cell_size - 0.5), 0, NX-1))
        row = int(np.clip(round(y / cell_size - 0.5), 0, NY-1))
        return col, row

    # Build traversability mask from distance map
    dist_m = build_distance_map(occ_map, cell_size)
    traversable = dist_m >= safe_dist_plan

    sc, sr = m2cell(*start_xy)
    wc, wr = m2cell(*wp_xy)
    gc, gr = m2cell(*goal_xy)

    def ok(c, r):
        return 0 <= c < NX and 0 <= r < NY and traversable[r, c]

    if not ok(sc, sr):
        raise ValueError("Start is too close to obstacle (planning).")

    if not ok(wc, wr):
        raise ValueError("Waypoint is too close to obstacle (planning).")

    if not ok(gc, gr):
        raise ValueError("Goal is too close to obstacle (planning).")

    # ---- 8-connected moves ----
    moves = [
        (1,0), (-1,0),
        (0,1), (0,-1),
        (1,1), (-1,-1),
        (1,-1), (-1,1)
    ]

    costs = [np.hypot(dc, dr) for dc, dr in moves]

    # ---- heuristic tables ----
    cols = np.arange(NX)
    rows = np.arange(NY)

    C, R = np.meshgrid(cols, rows)

    h_to_wp = np.hypot(C - wc, R - wr)
    h_to_g  = np.hypot(C - gc, R - gr)

    INF = 1e18

    # g[phase][row, col]
    g_arr = [
        np.full((NY, NX), INF),
        np.full((NY, NX), INF)
    ]

    par = {}

    # priority queue: (f, col, row, phase)
    h0 = h_to_wp[sr, sc] + np.hypot(wc - gc, wr - gr)

    g_arr[0][sr, sc] = 0.0

    pq = [(epsilon * h0, 0.0, sc, sr, 0)]

    while pq:

        f_cur, g_pushed, cc, cr, ph = heapq.heappop(pq)

        g_cur = g_arr[ph][cr, cc]

        # stale entry check: skip if a better path was already found
        if g_pushed > g_cur + 1e-9:
            continue

        # ---- goal check ----
        if cc == gc and cr == gr and ph == 1:
            return _reconstruct(
                par,
                gc, gr,
                sc, sr,
                start_xy,
                wp_xy,
                goal_xy,
                cell_size
            )

        for (dc, dr), cost in zip(moves, costs):

            nc = cc + dc
            nr = cr + dr

            if not ok(nc, nr):
                continue

            nph = ph

            # passed through waypoint
            if ph == 0 and nc == wc and nr == wr:
                nph = 1

            tg = g_cur + cost

            if tg < g_arr[nph][nr, nc]:

                g_arr[nph][nr, nc] = tg

                par[(nc, nr, nph)] = (cc, cr, ph)

                if nph == 0:
                    h_lb = h_to_wp[nr, nc] + np.hypot(wc-gc, wr-gr)
                else:
                    h_lb = h_to_g[nr, nc]

                heapq.heappush(
                    pq,
                    (tg + epsilon * h_lb, tg, nc, nr, nph)
                )

    return None


def _reconstruct(par, gc, gr, sc, sr,
                 start_xy, wp_xy, goal_xy, cell_size):
    """
    Back-trace `par` dict to recover the cell path,
    then convert to metres and pin S/WP/G exactly.
    """
    ph = 1
    path_cells = [(gc, gr)]
    cc, cr = gc, gr
    while not (cc == sc and cr == sr and ph == 0):
        key = (cc, cr, ph)
        if key not in par:
            break
        pc, pr, pph = par[key]
        path_cells.append((pc, pr))
        cc, cr, ph = pc, pr, pph
    path_cells.reverse()

    # convert cell centres → metres
    path_m = np.array([
        [(c + 0.5) * cell_size, (r + 0.5) * cell_size]
        for c, r in path_cells
    ])

    # pin S and G exactly
    path_m[0]  = start_xy.copy()
    path_m[-1] = goal_xy.copy()

    # pin WP exactly (find closest point)
    dists  = np.linalg.norm(path_m - wp_xy, axis=1)
    idx_wp = int(np.argmin(dists))
    path_m[idx_wp] = wp_xy.copy()

    return path_m


# ──────────────────────────────────────────────────────────────
#  Support points around waypoint
# ──────────────────────────────────────────────────────────────

def insert_support_points_around_wp(path: np.ndarray,
                                    waypoint: np.ndarray,
                                    beta: float = 0.30) -> np.ndarray:
    """
    Insert two helper control points just before/after the waypoint
    to improve spline shape near the via-point.

    beta ∈ (0,1): interpolation fraction toward waypoint from neighbours.
    """
    if path.shape[0] == 0:
        return path

    dists = np.linalg.norm(path - waypoint, axis=1)
    j = int(np.argmin(dists))

    if 0 < j < path.shape[0]-1:
        prev   = path[j-1]
        nxt    = path[j+1]
        p_in   = (1-beta)*prev + beta*waypoint
        p_out  = (1-beta)*nxt  + beta*waypoint
        if (np.linalg.norm(p_in-prev) > 1e-9 and
                np.linalg.norm(p_out-nxt) > 1e-9):
            out = np.vstack([path[:j], p_in, waypoint, p_out, path[j+1:]])
        else:
            out = np.vstack([path[:j], waypoint, path[j+1:]])
    else:
        out = path.copy()

    return remove_dups(out)