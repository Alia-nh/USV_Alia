"""
controller.py
-------------
Controller modul untuk USV 4-DOF:
  1. ALOS (Adaptive Line-of-Sight) guidance – Fossen formulation
  2. Static clearance guard (yaw repulsion dari obstacle statis)
  3. PID controller untuk surge (u), yaw (psi), roll (phi)
  4. Bank-angle law untuk phi_des
  5. Heading smoother (low-pass filter)
"""

import numpy as np
from typing import Tuple
from utils import wrap_to_pi


# ══════════════════════════════════════════════════════════════
#  Default parameter presets
# ══════════════════════════════════════════════════════════════

def default_gains() -> dict:
    return {
        'Ku_p':   50.0,   'Ku_i':   2.0,   'Ku_d':   4.0,
        'Kpsi_p': 35.0,   'Kpsi_i': 1.0,   'Kpsi_d': 10.0,
        'Kphi_p':  4.0,   'Kphi_i': 0.3,   'Kphi_d':  2.0,
    }

def default_alos() -> dict:
    return {'Delta': 2.0, 'gamma': 0.25}

def default_guard() -> dict:
    return {
        'buffer':       1.4,
        'yaw_gain':     1.2,
        'target_shift': 1.0,
        'minLdScale':   0.45,
        'slowdownMin':  0.15,
    }

def default_bank() -> dict:
    return {
        'k_bank':      0.9,
        'phi_max':     np.deg2rad(5.0),
    }

def default_align() -> dict:
    return {
        'e_align_deg': 20.0,
        'Kpsi_align':  1.0,
        'r_max_cmd':   0.50,
    }


# ══════════════════════════════════════════════════════════════
#  Controller state (integrators + smoothers)
# ══════════════════════════════════════════════════════════════

class ControllerState:
    """Holds all mutable controller state across time steps."""

    def __init__(self):
        # PID integrators
        self.eInt_u   = 0.0
        self.eInt_psi = 0.0
        self.eInt_phi = 0.0

        # Anti-windup limits
        self.intMax_u   = 40.0
        self.intMax_psi = 10.0
        self.intMax_phi =  5.0

        # ALOS sideslip estimate
        self.beta_hat = 0.0

        # smoothers
        self.psi_des_prev = 0.0
        self.phi_des_prev = 0.0

    def reset(self, psi0: float = 0.0):
        self.__init__()
        self.psi_des_prev = psi0
        self.phi_des_prev = 0.0


# ══════════════════════════════════════════════════════════════
#  ALOS guidance
# ══════════════════════════════════════════════════════════════

def alos_guidance(y_e: float,
                  psi_id: float,
                  U: float,
                  s_on: float,
                  s_wp: float,
                  wp_zone: float,
                  dt: float,
                  state: ControllerState,
                  alos: dict) -> Tuple[float, float]:
    """
    Adaptive LOS guidance law (Fossen 2014).

    Parameters
    ----------
    y_e      : signed cross-track error (m)
    psi_id   : path tangent angle at projection (rad)
    U        : vessel speed (m/s)
    s_on     : current arc-length along path
    s_wp     : arc-length of waypoint on path
    wp_zone  : half-width of waypoint precision zone (m)
    dt       : time step (s)
    state    : ControllerState (beta_hat updated in-place)
    alos     : dict with 'Delta' and 'gamma'

    Returns
    -------
    psi_los  : LOS desired heading (rad)
    Delta_eff: effective lookahead used (m)
    """
    dist_wp_abs = abs(s_wp - s_on)

    # Clamp beta_hat first (before it is used), in case of prior divergence
    state.beta_hat = float(np.clip(state.beta_hat, -np.pi/2, np.pi/2))

    # Clamp y_e defensively to prevent numerical overflow
    y_e = float(np.clip(y_e, -1e3, 1e3))

    # Adaptive lookahead: shrinks near waypoint
    Delta_eff = max(0.6, alos['Delta'] + 0.2*abs(U))
    if dist_wp_abs < wp_zone:
        Delta_eff = 0.6 + 0.7*(dist_wp_abs / wp_zone)

    denom = Delta_eff**2 + (y_e + Delta_eff*state.beta_hat)**2
    denom = max(denom, 1e-6)
    if U > 1e-3:   # only update when vessel is actually moving
        beta_hat_dot = alos['gamma'] * np.sqrt(U * Delta_eff / denom) * y_e
        state.beta_hat += beta_hat_dot * dt
        state.beta_hat = float(np.clip(state.beta_hat, -np.pi/2, np.pi/2))

    k_cte    = 1.2
    psi_los  = psi_id + np.arctan2(-k_cte * y_e, Delta_eff)
    return wrap_to_pi(psi_los), Delta_eff


# ══════════════════════════════════════════════════════════════
#  Static obstacle guard
# ══════════════════════════════════════════════════════════════

def static_guard(x: float, y: float,
                 psi: float,
                 obstacles: np.ndarray,
                 safe_dist: float,
                 u_ref: float,
                 dist_wp_abs: float,
                 wp_zone: float,
                 guard: dict) -> Tuple[float, float]:
    """
    Compute yaw-avoidance correction and speed reduction
    due to nearby static obstacles.

    Parameters
    ----------
    x, y       : current vessel position (m)
    psi        : current yaw (rad)
    obstacles  : (K, 3) [cx, cy, radius]
    safe_dist  : safety margin (m)
    u_ref      : nominal surge speed reference (m/s)
    dist_wp_abs: |arc-dist| to waypoint (m)
    wp_zone    : waypoint precision zone radius (m)
    guard      : dict (buffer, yaw_gain, slowdownMin)

    Returns
    -------
    yaw_avoid  : float  additive yaw correction (rad)
    u_ref_eff  : float  possibly reduced speed reference (m/s)
    """
    d_min = np.inf
    avoid_dir = np.zeros(2)
    r0_nearest = 0.0

    for k in range(obstacles.shape[0]):
        cx, cy, rr = obstacles[k]
        v_ob = np.array([x - cx, y - cy])
        d = np.linalg.norm(v_ob)
        if d < d_min:
            d_min = d
            avoid_dir = v_ob / d if d > 1e-9 else np.zeros(2)
            r0_nearest = rr

    clr_stat  = d_min - r0_nearest
    u_ref_eff = u_ref
    yaw_avoid = 0.0

    if clr_stat < guard['buffer'] * safe_dist:
        if np.linalg.norm(avoid_dir) > 0:
            psi_away  = np.arctan2(avoid_dir[1], avoid_dir[0])
            dpsi_away = np.arctan2(np.sin(psi_away - psi),
                                   np.cos(psi_away - psi))
            yaw_avoid = guard['yaw_gain'] * dpsi_away

        if (clr_stat - safe_dist) < 0:
            scale     = max(guard['slowdownMin'], clr_stat / max(safe_dist, 1e-6))
            u_ref_eff = u_ref * max(0.05, min(1.0, scale))

    # Disable near waypoint: focus on path/WP
    if dist_wp_abs < wp_zone:
        yaw_avoid = 0.0

    return yaw_avoid, u_ref_eff


# ══════════════════════════════════════════════════════════════
#  Desired heading assembly + smoother
# ══════════════════════════════════════════════════════════════

def compute_psi_des(psi_los: float,
                    yaw_avoid_stat: float,
                    psi_des_avo: float,
                    y_e: float,
                    use_avo: bool,
                    state: ControllerState,
                    alpha_psi: float = 0.4) -> float:
    """
    Merge LOS + static guard + AVO into a smoothed desired heading.

    The 'recovery mode' kicks in when |y_e| is large:
    it aggressively pulls heading back toward the path.
    """
    # ALOS sudah memasukkan koreksi CTE di psi_los; cukup tambah static guard
    psi_base = wrap_to_pi(psi_los + yaw_avoid_stat)

    psi_raw = psi_des_avo if use_avo else psi_base

    # Low-pass filter on desired heading
    psi_des = wrap_to_pi(
        (1 - alpha_psi) * state.psi_des_prev + alpha_psi * psi_raw
    )
    state.psi_des_prev = psi_des
    return psi_des


# ══════════════════════════════════════════════════════════════
#  Bank-angle (roll) reference law
# ══════════════════════════════════════════════════════════════

def bank_angle_ref(e_psi: float,
                   Delta_eff: float,
                   U: float,
                   dt: float,
                   state: ControllerState,
                   bank: dict,
                   tau_phi: float = 0.8) -> float:
    """
    Compute desired roll angle via centripetal acceleration coupling.

    phi_des = k_bank * atan(a_y_cmd / g), clamped to phi_max,
    then low-pass filtered.

    Parameters
    ----------
    e_psi     : heading error (rad)
    Delta_eff : effective lookahead (m)
    U         : vessel speed (m/s)
    dt        : time step (s)
    state     : ControllerState (phi_des_prev updated in-place)
    bank      : dict (k_bank, phi_max)
    tau_phi   : roll filter time constant (s)

    Returns
    -------
    phi_des : float  desired roll angle (rad)
    """
    Ld   = max(0.5, Delta_eff)
    kappa = 2.0 * np.sin(e_psi) / Ld          # approximate curvature
    U_eff = max(0.3, U)
    a_y   = U_eff**2 * kappa

    g = 9.81
    phi_cmd = bank['k_bank'] * np.arctan(a_y / g)
    phi_cmd = float(np.clip(phi_cmd, -bank['phi_max'], bank['phi_max']))

    # First-order low-pass filter
    alpha_phi  = dt / (tau_phi + dt)
    phi_des    = state.phi_des_prev + alpha_phi*(phi_cmd - state.phi_des_prev)
    state.phi_des_prev = phi_des
    return phi_des


# ══════════════════════════════════════════════════════════════
#  PID controller  →  generalised forces [TX, TY, TN, TK]
# ══════════════════════════════════════════════════════════════

def pid_control(u_cmd: float,
                u: float,
                psi_des: float,
                psi: float,
                phi_des: float,
                phi: float,
                r: float,
                p: float,
                dt: float,
                state: ControllerState,
                gains: dict,
                align: dict) -> Tuple[np.ndarray, float]:
    """
    PID feedback for surge, yaw, and roll DOFs.

    Parameters
    ----------
    u_cmd    : desired surge speed (m/s)
    u        : actual surge speed (m/s)
    psi_des  : desired yaw (rad)
    psi      : actual yaw (rad)
    phi_des  : desired roll (rad)
    phi      : actual roll (rad)
    r        : yaw rate (rad/s)
    p        : roll rate (rad/s)
    dt       : time step (s)
    state    : ControllerState (integrators updated in-place)
    gains    : dict (PID gains)
    align    : dict (alignment gate parameters)

    Returns
    -------
    T       : (4,) generalised forces [TX, TY, TN, TK]
    e_psi   : heading error (rad)   – used by bank law
    """
    e_psi = float(np.arctan2(np.sin(psi_des - psi), np.cos(psi_des - psi)))
    e_u   = u_cmd - u
    e_phi = phi_des - phi

    # ── Integrators with anti-windup ────────────────────────────
    state.eInt_u   = float(np.clip(state.eInt_u   + e_u   * dt,
                                   -state.intMax_u,   state.intMax_u))
    state.eInt_psi = float(np.clip(state.eInt_psi + e_psi * dt,
                                   -state.intMax_psi, state.intMax_psi))
    state.eInt_phi = float(np.clip(state.eInt_phi + e_phi * dt,
                                   -state.intMax_phi, state.intMax_phi))

    # ── PID outputs ──────────────────────────────────────────────
    TX = (gains['Ku_p']   * e_u   + gains['Ku_i']   * state.eInt_u
          - gains['Ku_d']  * u)

    TN = (gains['Kpsi_p'] * e_psi + gains['Kpsi_i'] * state.eInt_psi
          - gains['Kpsi_d'] * r)

    TK = (gains['Kphi_p'] * e_phi + gains['Kphi_i'] * state.eInt_phi
          - gains['Kphi_d'] * p)

    TY = 0.0   # sway force not commanded

    T = np.array([TX, TY, TN, TK])
    return T, e_psi


# ══════════════════════════════════════════════════════════════
#  Align gate: throttle reduction when heading error is large
# ══════════════════════════════════════════════════════════════

def align_gate(u_cmd_nom: float,
               e_psi: float,
               align: dict) -> float:
    """
    Reduce commanded surge speed when heading error exceeds threshold.
    Prevents running full speed while still turning.
    """
    if abs(np.rad2deg(e_psi)) > align['e_align_deg']:
        return max(0.3, u_cmd_nom)   # keep minimum forward motion
    return u_cmd_nom