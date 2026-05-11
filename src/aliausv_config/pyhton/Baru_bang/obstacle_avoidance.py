"""
obstacle_avoidance.py
---------------------
AVO (Adaptive Velocity Obstacle) untuk penghindaran obstacle DINAMIS.

Konsep:
  - Bangun "forbidden cone" di velocity space berdasarkan posisi & kecepatan
    relatif antara kapal (A) dan obstacle dinamis (B).
  - Jika kecepatan preferensi v_pref masuk ke dalam kerucut terlarang,
    pilih kecepatan alternatif di tepi kerucut dengan bias boundary.
  - Scale kecepatan agar melambat saat dekat obstacle.

Reference: van den Berg et al., "Reciprocal Velocity Obstacles for
           real-time multi-agent navigation", ICRA 2008.
           Adaptasi untuk USV: Fossen & Breivik.
"""

import numpy as np
from typing import Tuple


# ══════════════════════════════════════════════════════════════
#  Default AVO parameters
# ══════════════════════════════════════════════════════════════

def default_avo(u_ref: float, L_ship: float) -> dict:
    return {
        'gamma':        3.0,    # gain inflasi adaptif
        'lambda':       1.2,    # eksponen jarak
        'detect_R':     2.5,    # radius deteksi (m)
        'safe_dist':    0.8,    # clearance permukaan-ke-permukaan (m)
        'margin':       0.1,
        'R_robot':      L_ship / 2.0,   # radius efektif kapal (m)
        'min_speed':    0.3,    # kecepatan minimum saat menghindar (m/s)
        'max_speed':    u_ref,  # kecepatan maksimum = u_ref
        'soft_alpha':   0.25,   # zona soft boundary ~14 deg (rad)
        'bias_boundary':0.15,   # bias menuju batas kerucut (rad ~6 deg)
    }


# ══════════════════════════════════════════════════════════════
#  Helper functions
# ══════════════════════════════════════════════════════════════

def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _smoothstep(u: float) -> float:
    """Smooth Hermite interpolation 0→1 for u ∈ [0,1]."""
    u = _clamp(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0*u)


def _wrap_to_pi(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


# ══════════════════════════════════════════════════════════════
#  Core AVO velocity selector (planar XY)
# ══════════════════════════════════════════════════════════════

def avo_select_velocity(pA: np.ndarray,
                        vA: np.ndarray,
                        v_pref: np.ndarray,
                        pB: np.ndarray,
                        vB: np.ndarray,
                        R_obs: float,
                        R_bot: float,
                        avo: dict,
                        d_cc: float) -> np.ndarray:
    """
    Pilih kecepatan (world-frame) yang menghindari obstacle dinamis.

    Parameters
    ----------
    pA     : (2,) posisi kapal (world frame)
    vA     : (2,) kecepatan kapal saat ini (world frame)
    v_pref : (2,) kecepatan preferensi dari ALOS + static guard
    pB     : (2,) posisi obstacle
    vB     : (2,) kecepatan obstacle
    R_obs  : float  radius obstacle (m)
    R_bot  : float  radius efektif kapal (m)
    avo    : dict   parameter AVO
    d_cc   : float  jarak center-to-center saat ini (m)

    Returns
    -------
    v_xy : (2,) kecepatan world-frame yang aman
    """
    # Vektor dari A ke B
    r = pB - pA
    d = float(np.linalg.norm(r))
    if d < 1e-6:
        r     = np.array([1.0, 0.0])
        d     = 1e-6
    r_hat = r / d

    # Kecepatan relatif preferensi (A relatif terhadap B)
    v_rel_pref  = v_pref - vB
    vmag_pref   = float(np.linalg.norm(v_rel_pref))
    if vmag_pref < 1e-9:
        return v_pref.copy()

    # Kecepatan relatif saat ini
    v_rel_now = vA - vB
    proj_rel  = max(0.0, float(np.dot(v_rel_now, r_hat)))

    # Radius "clear" (obstacle + kapal + safety margin)
    R_clear = R_obs + R_bot + avo['safe_dist']

    # Radius expanded (memperbesar kerucut terlarang berdasarkan closing speed)
    R_exp = R_clear + avo['gamma'] * proj_rel / max(d**avo['lambda'], 1e-6)

    ratio  = _clamp(R_exp / d, 0.0, 0.999)
    alpha  = float(np.arcsin(ratio))        # half-angle kerucut forbidden

    phi_r    = float(np.arctan2(r_hat[1],        r_hat[0]))
    phi_pref = float(np.arctan2(v_rel_pref[1],   v_rel_pref[0]))

    # Sudut antara v_rel_pref dan r_hat
    dot_val = _clamp(float(np.dot(v_rel_pref / vmag_pref, r_hat)), -1.0, 1.0)
    ang     = float(np.arccos(dot_val))

    # Tanda: di sisi mana v_rel_pref berada terhadap r_hat
    cross = r_hat[0]*v_rel_pref[1] - r_hat[1]*v_rel_pref[0]
    sgn   = np.sign(cross) if abs(cross) > 1e-9 else 1.0

    # Batas kerucut yang paling dekat dengan v_rel_pref
    phi_bd = phi_r + sgn * alpha

    # ── Apakah v_rel_pref masuk kerucut terlarang? ──────────────
    in_cone = (ang <= alpha) and (float(np.dot(v_rel_pref, r_hat)) > 0)

    if in_cone:
        # Seberapa dalam di dalam kerucut
        depth = _clamp((alpha - ang) / max(alpha, 1e-6), 0.0, 1.0)
        w     = depth ** 2
        dphi  = _wrap_to_pi(phi_bd - phi_pref) + sgn * avo['bias_boundary']
        phi_cmd = phi_pref + w * dphi

    else:
        # Dekat boundary → kasih sedikit bias agar tidak "nempel" tepi kerucut
        slack = ang - alpha
        if slack < avo['soft_alpha'] and float(np.dot(v_rel_pref, r_hat)) > 0:
            w = _smoothstep(1.0 - slack / avo['soft_alpha'])
            phi_cmd = phi_pref + sgn * (avo['bias_boundary'] * w)
        else:
            phi_cmd = phi_pref

    # ── Skala kecepatan: melambat saat dekat obstacle ───────────
    vmag  = _clamp(float(np.linalg.norm(v_pref)), avo['min_speed'], avo['max_speed'])
    R_clear_safe = max(R_clear, 1e-6)
    far   = max(avo['detect_R'] - R_clear_safe, 1e-6)
    scale = _clamp(0.55 + 0.45 * ((d_cc - R_clear_safe) / far), 0.55, 1.0)
    vmag  *= scale

    # ── Rekonstruksi kecepatan di world frame ───────────────────
    v_rel_new = vmag * np.array([np.cos(phi_cmd), np.sin(phi_cmd)])
    v_xy      = vB + v_rel_new

    # safety: pastikan hasilnya finite
    if not np.all(np.isfinite(v_xy)):
        v_xy = v_pref.copy()

    return v_xy


# ══════════════════════════════════════════════════════════════
#  Wrapper: pilih obstacle dinamis terdekat lalu panggil AVO
# ══════════════════════════════════════════════════════════════

def avo_step(x: float, y: float,
             psi: float,
             u: float, v_sway: float,
             v_pref: np.ndarray,
             dyn_obs_list: list,
             avo: dict) -> Tuple[float, float, float, bool, float]:
    """
    Satu langkah AVO: cari obstacle dinamis terdekat, hitung v_cmd.

    Parameters
    ----------
    x, y        : posisi kapal (m)
    psi         : yaw (rad)
    u, v_sway   : surge dan sway (body frame)
    v_pref      : (2,) preferred velocity (world frame)
    dyn_obs_list: list of dict  {x, y, vx, vy, R}
                  posisi & kecepatan obstacle dinamis (world frame)
    avo         : dict parameter AVO

    Returns
    -------
    psi_des_avo : float  desired heading dari AVO (rad)
    u_cmd_nom   : float  commanded speed (m/s)
    d_cc        : float  jarak center-to-center ke obs terdekat (m)
    use_avo     : bool   apakah AVO aktif
    clr         : float  clearance permukaan-ke-permukaan (m)
    """
    pA = np.array([x, y])

    # Kecepatan kapal dalam world frame
    R2 = np.array([[np.cos(psi), -np.sin(psi)],
                   [np.sin(psi),  np.cos(psi)]])
    vA_world = R2 @ np.array([u, v_sway])

    # Obstacle dinamis terdekat
    best_d   = np.inf
    best_obs = None
    for obs in dyn_obs_list:
        pB = np.array([obs['x'], obs['y']])
        d  = float(np.linalg.norm(pA - pB))
        if d < best_d:
            best_d   = d
            best_obs = obs

    if best_obs is None:
        # Tidak ada obstacle dinamis → kembalikan v_pref apa adanya
        psi_des = float(np.arctan2(v_pref[1], v_pref[0]))
        return psi_des, float(np.linalg.norm(v_pref)), np.inf, False, np.inf

    pB    = np.array([best_obs['x'], best_obs['y']])
    vB    = np.array([best_obs.get('vx', 0.0), best_obs.get('vy', 0.0)])
    R_obs = best_obs['R']
    d_cc  = best_d
    clr   = d_cc - (R_obs + avo['R_robot'])

    use_avo = (d_cc <= avo['detect_R'])

    if use_avo:
        v_cmd = avo_select_velocity(pA, vA_world, v_pref,
                                    pB, vB,
                                    R_obs, avo['R_robot'],
                                    avo, d_cc)
        psi_des_avo = float(np.arctan2(v_cmd[1], v_cmd[0]))
        u_cmd_nom   = float(np.linalg.norm(v_cmd))
    else:
        psi_des_avo = float(np.arctan2(v_pref[1], v_pref[0]))
        u_cmd_nom   = float(np.linalg.norm(v_pref))

    return psi_des_avo, u_cmd_nom, d_cc, use_avo, clr