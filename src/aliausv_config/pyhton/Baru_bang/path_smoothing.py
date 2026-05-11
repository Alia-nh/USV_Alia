"""
path_smoothing.py
-----------------
1. smooth_path_g2cbs_c2  – natural cubic spline → G2-continuous Bézier (C²)
2. enforce_safe_clearance – elastic-band clearance guard
3. resmooth_keep_clearance – re-smooth with pinned points (S / WP / G)
"""

import numpy as np
from typing import Optional
from scipy.interpolate import interp1d

from utils import (cumulative_arc, rdp, remove_dups,
                   resample_by_arclength, min_clearance_poly)


# ══════════════════════════════════════════════════════════════
#  1. G2-CBS C² smoothing
# ══════════════════════════════════════════════════════════════

def _natural_spline_second_derivs(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Solve for the second derivatives M of a natural cubic spline
    through knots (t, y) using a tridiagonal system.
    """
    N = len(y)
    if N <= 2:
        return np.zeros(N)
    h = np.diff(t)
    A = np.zeros((N, N))
    d = np.zeros(N)

    A[0, 0]   = 1.0;  d[0] = 0.0   # natural BC: M[0] = 0
    A[-1,-1]  = 1.0;  d[-1]= 0.0   # natural BC: M[N-1] = 0

    for i in range(1, N-1):
        A[i, i-1] = h[i-1]
        A[i, i]   = 2.0*(h[i-1]+h[i])
        A[i, i+1] = h[i]
        d[i] = 6.0*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])

    return np.linalg.solve(A, d)


def smooth_path_g2cbs_c2(P: np.ndarray,
                          n_per_seg: int = 40,
                          eps_rdp: float = 0.0) -> np.ndarray:
    """
    Smooth a polyline with G2-continuous cubic Bézier curves (C² globally).

    Steps:
      1. (optional) RDP simplification
      2. Parameterise by chord length
      3. Natural cubic spline → first derivatives m_i
      4. Build cubic Bézier per segment using m_i control points
      5. Sample uniformly in parameter space

    Parameters
    ----------
    P         : (N, 2) input polyline
    n_per_seg : samples per Bézier segment
    eps_rdp   : RDP tolerance (0 = no simplification)

    Returns
    -------
    Ps : (M, 2) smoothed path
    """
    P = remove_dups(P)
    if P.shape[0] <= 2:
        return P

    if eps_rdp > 0 and P.shape[0] > 3:
        P = rdp(P, eps_rdp)
        P = remove_dups(P)
        if P.shape[0] <= 2:
            return P

    N = P.shape[0]
    # Chord-length parameterisation
    t = np.zeros(N)
    for i in range(1, N):
        t[i] = t[i-1] + np.linalg.norm(P[i] - P[i-1])
    if t[-1] < 1e-9:
        return P[:1]
    h = np.diff(t)   # segment lengths

    Mx = _natural_spline_second_derivs(t, P[:, 0])
    My = _natural_spline_second_derivs(t, P[:, 1])

    # First derivatives at knots
    sx = np.diff(P[:, 0]) / h
    sy = np.diff(P[:, 1]) / h
    mx = np.zeros(N); my = np.zeros(N)

    # Left endpoint
    mx[0] = sx[0] - h[0]*(2*Mx[0] + Mx[1])/6
    my[0] = sy[0] - h[0]*(2*My[0] + My[1])/6
    # Interior: average of left and right derivatives
    for i in range(1, N-1):
        mLx = sx[i-1] + h[i-1]*(Mx[i-1] + 2*Mx[i])/6
        mRx = sx[i]   - h[i]  *(2*Mx[i] + Mx[i+1])/6
        mx[i] = 0.5*(mLx + mRx)
        mLy = sy[i-1] + h[i-1]*(My[i-1] + 2*My[i])/6
        mRy = sy[i]   - h[i]  *(2*My[i] + My[i+1])/6
        my[i] = 0.5*(mLy + mRy)
    # Right endpoint
    mx[-1] = sx[-1] + h[-1]*(Mx[-2] + 2*Mx[-1])/6
    my[-1] = sy[-1] + h[-1]*(My[-2] + 2*My[-1])/6

    # Build Bézier segments
    Ps = [P[0]]
    for i in range(N-1):
        hi = h[i]
        b0 = P[i];   b3 = P[i+1]
        b1 = b0 + (hi/3.0) * np.array([mx[i],   my[i]])
        b2 = b3 - (hi/3.0) * np.array([mx[i+1], my[i+1]])
        tau = np.linspace(0, 1, n_per_seg).reshape(-1, 1)
        B = ((1-tau)**3 * b0
             + 3*(1-tau)**2*tau * b1
             + 3*(1-tau)*tau**2 * b2
             + tau**3 * b3)
        Ps.append(B[1:] if i > 0 else B)   # skip first point (already added)

    Ps = np.vstack(Ps)
    return remove_dups(Ps)


# ══════════════════════════════════════════════════════════════
#  2. Clearance guard (elastic band + local smoothing)
# ══════════════════════════════════════════════════════════════

def enforce_safe_clearance(P_in: np.ndarray,
                           obs: np.ndarray,
                           safe_dist: float,
                           max_iter: int   = 80,
                           gain: float     = 0.6,
                           max_step: float = 0.8,
                           lam: float      = 0.15,
                           lam_far: float  = 0.0,
                           infl_rad: float = 2.0,
                           ds: float       = 1.0,
                           pin_pts: Optional[np.ndarray] = None):
    """
    Push path points away from obstacles using an elastic-band approach.

    Parameters
    ----------
    P_in      : (N, 2) input path
    obs       : (K, 3) [cx, cy, radius]
    safe_dist : safety margin (m)
    max_iter  : maximum iterations
    gain      : repulsion gain
    max_step  : maximum per-iteration displacement (m)
    lam       : smoothing weight *near* obstacles
    lam_far   : smoothing weight *far* from obstacles (0 = none)
    infl_rad  : influence zone = infl_rad * safe_dist
    ds        : arc-length resampling step (m)
    pin_pts   : (M, 2) points that must not be moved (S, WP, G)

    Returns
    -------
    P_out : (N, 2) guarded path
    info  : dict with 'min_clearance' and 'iterations'
    """
    rad_inf = infl_rad * safe_dist
    P = resample_by_arclength(P_in, ds)
    N = P.shape[0]
    if N <= 2:
        return P, {'min_clearance': np.inf, 'iterations': 0}

    # Find indices of pin points after resampling and force-set them
    pin_indices = set()
    if pin_pts is not None:
        for j in range(pin_pts.shape[0]):
            dists = np.linalg.norm(P - pin_pts[j], axis=1)
            idx = int(np.argmin(dists))
            P[idx] = pin_pts[j].copy()
            pin_indices.add(idx)

    for it in range(1, max_iter+1):
        dP  = np.zeros_like(P)
        vio = np.zeros(N, dtype=bool)

        for i in range(1, N-1):
            if i in pin_indices:
                continue  # never move pinned points

            pi   = P[i]
            push = np.zeros(2)
            clr_min = np.inf

            for k in range(obs.shape[0]):
                cx, cy, R = obs[k]
                r_eff = R + safe_dist
                v = pi - np.array([cx, cy])
                d = np.linalg.norm(v) + 1e-9
                clr = d - r_eff
                clr_min = min(clr_min, clr)
                if clr < 0:
                    push += gain * (-clr) * (v / d)
                    vio[i] = True

            # adaptive smoothing weight
            if clr_min <= 0:
                lam_i = lam
            elif clr_min >= rad_inf:
                lam_i = lam_far
            else:
                w = (rad_inf - clr_min) / rad_inf
                lam_i = lam_far + w*(lam - lam_far)

            smooth = lam_i * ((P[i-1] + P[i+1])/2 - P[i])
            dP[i] = push + smooth

        # clip step size
        norms = np.linalg.norm(dP, axis=1, keepdims=True)
        too_big = (norms > max_step).flatten()
        dP[too_big] = dP[too_big] / norms[too_big] * max_step

        P[1:N-1] += dP[1:N-1]

        if not vio.any():
            break

    P_out = remove_dups(P)
    info = {
        'iterations':    it,
        'min_clearance': min_clearance_poly(P_out, obs, safe_dist),
    }
    return P_out, info


# ══════════════════════════════════════════════════════════════
#  3. Re-smooth with pinned points (preserving clearance)
# ══════════════════════════════════════════════════════════════

def resmooth_keep_clearance(P_in: np.ndarray,
                            obs: np.ndarray,
                            safe_dist: float,
                            n_per_seg: int = 70,
                            alpha: float = 0.30,
                            n_iter: int = 8,
                            pin_pts: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Iteratively smooth the path while keeping it collision-free
    and pinning specific points (S, WP, G) exactly.

    Parameters
    ----------
    P_in      : (N, 2) input path (after guard)
    obs       : (K, 3) obstacles
    safe_dist : planning safety margin
    n_per_seg : samples per Bézier segment during re-smooth
    alpha     : blend weight toward original
    n_iter    : number of blend iterations
    pin_pts   : (M, 2) points that must remain fixed

    Returns
    -------
    P_out : (N, 2) re-smoothed path
    """

    P_cur = P_in.copy()
    best = P_in.copy()
    best_clr = min_clearance_poly(P_in, obs, safe_dist)

    # Find indices of pin points in P_cur
    pin_map = {}
    if pin_pts is not None:
        for j in range(pin_pts.shape[0]):
            dists = np.linalg.norm(P_cur - pin_pts[j], axis=1)
            idx = int(np.argmin(dists))
            pin_map[idx] = pin_pts[j].copy()
            P_cur[idx] = pin_pts[j].copy()

    for _ in range(n_iter):
        # Smooth current path
        S_raw = smooth_path_g2cbs_c2(P_cur, n_per_seg, 0.0)

        # Re-interpolate onto same arc-length grid
        s_ref = cumulative_arc(P_cur)
        s_S = cumulative_arc(S_raw)
        s_ref_clipped = np.clip(s_ref, s_S[0], s_S[-1])

        fx = interp1d(s_S, S_raw[:, 0], kind='linear')
        fy = interp1d(s_S, S_raw[:, 1], kind='linear')

        S = np.column_stack([
            fx(s_ref_clipped),
            fy(s_ref_clipped)
        ])

        # Restore pinned points
        if pin_pts is not None:
            for idx, pt in pin_map.items():
                S[idx] = pt.copy()
                P_cur[idx] = pt.copy()

        # Blend
        P_try = (1 - alpha) * S + alpha * P_cur

        if pin_pts is not None:
            for idx, pt in pin_map.items():
                P_try[idx] = pt.copy()

        clr = min_clearance_poly(P_try, obs, safe_dist)

        if clr >= 0:

            P_cur = P_try

            best = P_cur.copy()

            best_clr = clr

            alpha = max(0.3, alpha * 0.85)

        else:

            alpha = alpha * 0.5

        if alpha < 1e-3:
            break

    print(f"Final re-smooth clearance = {best_clr:.4f}")

    return best