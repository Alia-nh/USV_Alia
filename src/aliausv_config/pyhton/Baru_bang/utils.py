"""
utils.py
--------
Utility functions for USV simulation:
  - cumulative arc-length
  - point-to-segment distance (signed)
  - cross-track error (CTE)
  - ALOS arc projection
  - lookahead on path
  - Ramer-Douglas-Peucker (RDP) simplification
  - duplicate-point removal
  - path resampling by arc-length
  - wrapToPi
"""

import numpy as np
from scipy.interpolate import interp1d


# ──────────────────────────────────────────────
#  Arc-length
# ──────────────────────────────────────────────

def cumulative_arc(P: np.ndarray) -> np.ndarray:
    """
    Compute cumulative arc-length along a polyline.

    Parameters
    ----------
    P : (N, 2) array of waypoints

    Returns
    -------
    cum : (N,) array, cum[0] = 0
    """
    if P.shape[0] < 2:
        return np.zeros(P.shape[0])
    segs = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(segs)])


# ──────────────────────────────────────────────
#  Signed distance point → segment
# ──────────────────────────────────────────────

def signed_dist_point_to_seg(p: np.ndarray,
                              a: np.ndarray,
                              b: np.ndarray) -> float:
    """
    Signed cross-track distance from point p to segment [a, b].
    Positive = left of direction a→b.
    """
    AB = b - a
    AP = p - a
    L2 = max(1e-12, float(np.dot(AB, AB)))
    t  = float(np.dot(AP, AB) / L2)
    t  = max(0.0, min(1.0, t))
    # signed area / length
    cross = AB[0] * (p[1] - a[1]) - AB[1] * (p[0] - a[0])
    return cross / max(1e-6, np.sqrt(L2))


# ──────────────────────────────────────────────
#  Cross-track error
# ──────────────────────────────────────────────

def cte_by_projection(P: np.ndarray,
                      p: np.ndarray):
    """
    Find the segment of P closest to point p and return
    (segment_index, signed_CTE).

    Parameters
    ----------
    P : (N, 2) path
    p : (2,)  current position

    Returns
    -------
    seg_idx : int (1-based to mirror MATLAB, but Python 0-based here = i+1)
    e_ct    : float signed cross-track error
    """
    best_d   = np.inf
    best_idx = 1
    for i in range(1, P.shape[0]):
        e = signed_dist_point_to_seg(p, P[i-1], P[i])
        if abs(e) < best_d:
            best_d   = abs(e)
            best_idx = i
    e_ct = signed_dist_point_to_seg(p, P[best_idx-1], P[best_idx])
    return best_idx, e_ct


# ──────────────────────────────────────────────
#  ALOS arc projection
# ──────────────────────────────────────────────

def project_arc_alos(P: np.ndarray,
                     cum: np.ndarray,
                     p: np.ndarray):
    """
    Project current position p onto path P and compute ALOS quantities.

    Returns
    -------
    s_on      : float  arc-length at projection
    remaining : float  remaining arc-length to end
    proj_pt   : (2,)  projection point
    psi_id    : float  path tangent angle at projection (rad)
    y_e       : float  signed cross-track error in path frame
    """
    best_d    = np.inf
    best_i    = 0
    best_proj = P[0].copy()
    s_on      = 0.0

    for i in range(P.shape[0] - 1):
        A  = P[i];  B = P[i+1]
        AB = B - A
        L2 = max(1e-12, float(np.dot(AB, AB)))
        t  = float(np.dot(p - A, AB) / L2)
        t  = max(0.0, min(1.0, t))
        proj = A + t * AB
        d = np.hypot(p[0] - proj[0], p[1] - proj[1])
        if d < best_d:
            best_d    = d
            best_i    = i
            best_proj = proj
            s_on      = cum[i] + t * np.sqrt(L2)

    remaining = cum[-1] - s_on

    # Tangent direction
    AB = P[best_i+1] - P[best_i]
    if np.linalg.norm(AB) < 1e-9:
        AB = np.array([1.0, 0.0])
    psi_id = np.arctan2(AB[1], AB[0])

    # Signed CTE in path frame
    R = np.array([[ np.cos(psi_id),  np.sin(psi_id)],
                  [-np.sin(psi_id),  np.cos(psi_id)]])
    rel = (p - best_proj).reshape(2, 1)
    rel_s = R @ rel
    y_e = float(rel_s[1, 0])

    return s_on, remaining, best_proj, psi_id, y_e


# ──────────────────────────────────────────────
#  Lookahead point on path
# ──────────────────────────────────────────────

def lookahead_on_path(P: np.ndarray,
                      cum: np.ndarray,
                      s_on: float,
                      Ld: float) -> np.ndarray:
    """
    Return the point on P that is arc-distance Ld ahead of s_on.
    """
    s_tgt = s_on + Ld
    if s_tgt >= cum[-1]:
        return P[-1].copy()
    j = int(np.searchsorted(cum, s_tgt, side='right')) - 1
    j = max(0, min(P.shape[0]-2, j))
    ds  = s_tgt - cum[j]
    seg = P[j+1] - P[j]
    L   = np.linalg.norm(seg)
    if L < 1e-9:
        return P[j+1].copy()
    return P[j] + seg * (ds / L)


# ──────────────────────────────────────────────
#  wrapToPi
# ──────────────────────────────────────────────

def wrap_to_pi(angle: float) -> float:
    """Wrap angle to [-π, π]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


# ──────────────────────────────────────────────
#  Duplicate removal
# ──────────────────────────────────────────────

def remove_dups(P: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Remove consecutive duplicate rows from path P."""
    if P.shape[0] == 0:
        return P
    keep = np.concatenate([[True],
                           np.linalg.norm(np.diff(P, axis=0), axis=1) > tol])
    return P[keep]


# ──────────────────────────────────────────────
#  Ramer-Douglas-Peucker
# ──────────────────────────────────────────────

def _max_point_dist(P: np.ndarray):
    """Return (max_dist, index) of the point farthest from line P[0]→P[-1]."""
    A = P[0];  B = P[-1]
    AB = B - A
    L2 = max(1e-12, float(np.dot(AB, AB)))
    dmax = -1.0
    idx  = 0
    for i in range(1, P.shape[0]-1):
        AP = P[i] - A
        t  = max(0.0, min(1.0, float(np.dot(AP, AB) / L2)))
        proj = A + t * AB
        d = np.linalg.norm(P[i] - proj)
        if d > dmax:
            dmax = d
            idx  = i
    return max(0.0, dmax), idx


def rdp(P: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker path simplification."""
    if P.shape[0] <= 2:
        return P
    d, idx = _max_point_dist(P)
    if d > eps:
        q1 = rdp(P[:idx+1], eps)
        q2 = rdp(P[idx:],   eps)
        return np.vstack([q1[:-1], q2])
    else:
        return np.array([P[0], P[-1]])


# ──────────────────────────────────────────────
#  Resample path by arc-length
# ──────────────────────────────────────────────

def resample_by_arclength(P: np.ndarray, ds: float) -> np.ndarray:
    """
    Resample path P with uniform arc-length spacing ds.
    Uses linear interpolation.
    """
    if P.shape[0] <= 2 or ds <= 0:
        return P
    s = cumulative_arc(P)
    ss = np.arange(0.0, s[-1], ds)
    if ss[-1] < s[-1]:
        ss = np.append(ss, s[-1])

    fx = interp1d(s, P[:, 0], kind='linear')
    fy = interp1d(s, P[:, 1], kind='linear')
    return np.column_stack([fx(ss), fy(ss)])


# ──────────────────────────────────────────────
#  Min clearance of a polyline vs obstacles
# ──────────────────────────────────────────────

def min_clearance_poly(P: np.ndarray,
                       obs: np.ndarray,
                       safe_dist: float) -> float:
    """
    Minimum (signed) clearance between any path point and all obstacles.
    Positive = safe,  Negative = in collision zone.

    Parameters
    ----------
    P        : (N, 2) path
    obs      : (K, 3) [cx, cy, radius]
    safe_dist: float  planning safety margin
    """
    m = np.inf
    for k in range(obs.shape[0]):
        cx, cy, R = obs[k]
        d = np.sqrt((P[:, 0]-cx)**2 + (P[:, 1]-cy)**2) - (R + safe_dist)
        m = min(m, float(np.min(d)))
    return m