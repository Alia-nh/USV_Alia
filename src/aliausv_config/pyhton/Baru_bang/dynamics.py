"""
dynamics.py
-----------
4-DOF USV (Unmanned Surface Vehicle) dynamics model.

Degrees of freedom modelled:
  u  – surge  (forward speed)
  v  – sway   (lateral speed)
  r  – yaw rate
  p  – roll rate

State vector (body frame):
  V = [u, v, r, p]

New Custom Mathematical Model & Parameters implemented.
"""

import numpy as np


# ══════════════════════════════════════════════════════════════
#  Custom USV parameters
# ══════════════════════════════════════════════════════════════

def default_params() -> dict:
    """Return the custom parameters for the 4-DOF empirical model."""
    p = {}
    
    # Surge, Sway, Yaw parameters (A)
    p['A1']  =  1.5066
    p['A2']  = -0.7405
    p['A3']  =  0.4219
    p['A4']  = -0.1397
    p['A5']  = -0.1464
    p['A6']  = -3.1952
    p['A7']  =  4.1189
    p['A8']  =  0.0
    p['A9']  =  0.0
    
    # Internal relations for A10 and A11 explicitly enforced to match exact floats provided
    p['A10'] =  0.0845  # Or (A1/A18)*A19
    p['A11'] =  0.0561  # Or (1/A18)*A19
    
    p['A12'] = -1.0495
    p['A13'] =  1.4038
    p['A14'] = -2.0764
    p['A15'] =  0.0010
    p['A16'] =  0.9671
    p['A17'] =  0.0021
    p['A18'] =  0.0178
    p['A19'] =  0.0010
    p['A20'] =  0.0
    p['A21'] =  0.0
    p['A22'] =  0.0
    
    # Roll parameters (K)
    p['KpLin']  =  0.0000
    p['KpAbs']  =  0.0000
    p['KpCub']  =  0.0000
    p['Kphi']   = 13.5523
    p['Kfy']    = -0.0175
    p['Kv']     = -3.3096
    p['Kr']     = -2.7576
    p['Kdelta'] =  0.1738
    p['Kbias']  = -0.3631

    return p


# ══════════════════════════════════════════════════════════════
#  Actuator limits
# ══════════════════════════════════════════════════════════════

def default_lims() -> dict:
    return {'TX': 200.0, 'TY': 60.0, 'TN': 40.0, 'TK': 30.0}


# ══════════════════════════════════════════════════════════════
#  4-DOF equations of motion (Custom Empirical Model)
# ══════════════════════════════════════════════════════════════

def usv4dof(V: np.ndarray,
            T: np.ndarray,
            psi: float,
            phi: float,
            P: dict):
    """
    Compute [V_dot, eta_dot] for the custom 4-DOF USV empirical model.

    Parameters
    ----------
    V   : (4,) body-frame velocities [u, v, r, p_roll]
    T   : (4,) generalised forces/moments [TX, TY, TN, TK]
    psi : float  yaw angle (rad)
    phi : float  roll angle (rad)
    P   : dict   ship parameters (from default_params())

    Returns
    -------
    V_dot    : (4,) body-frame acceleration
    eta_dot  : (4,) earth-frame rates [x_dot, y_dot, psi_dot, phi_dot]
    """
    u, v, r, p_roll = V

    # Mapping control outputs to empirical model inputs:
    # F_x = TX
    # F_y = TY
    # T_eR = TN
    # T_ePhi = TK
    F_x   = float(T[0])
    F_y   = float(T[1])
    T_eR  = float(T[2])
    T_ePhi= float(T[3])
    
    # Not used by PID currently
    T_eU  = 0.0
    T_eV  = 0.0
    delta = 0.0  
    
    # ── Surge Equation ────────────────────────────────────────────────────────
    u_dot = (P['A1'] * v * r 
           + P['A2'] * u 
           + P['A3'] * abs(u) * u 
           + P['A4'] * (abs(u)**2) * u 
           + P['A18'] * F_x 
           + T_eU)

    # ── Sway Equation ─────────────────────────────────────────────────────────
    # Protect against divide-by-zero if A1 is somehow 0
    invA1 = 1.0 / P['A1'] if P['A1'] != 0 else 0.0
    v_dot = (-invA1 * u * r 
           + P['A5'] * v 
           + P['A6'] * abs(v) * v 
           + P['A7'] * (abs(v)**2) * v 
           + P['A8'] * abs(r) * v 
           + P['A9'] * abs(v) * r 
           + T_eV)

    # ── Roll Equation ─────────────────────────────────────────────────────────
    p_dot = (-P['KpLin'] * p_roll 
           - P['KpAbs'] * abs(p_roll) * p_roll 
           - P['KpCub'] * (abs(p_roll)**2) * p_roll 
           - P['Kphi'] * np.sin(phi) 
           + P['Kfy'] * F_y 
           + P['Kv'] * v 
           + P['Kr'] * r 
           + P['Kdelta'] * delta 
           + P['Kbias'] 
           + T_ePhi)

    # ── Yaw Equation ──────────────────────────────────────────────────────────
    r_dot = (-P['A10'] * v * u 
           + P['A11'] * u * v 
           + P['A12'] * r 
           + P['A13'] * abs(r) * r 
           + P['A14'] * (abs(r)**2) * r 
           + P['A15'] * abs(r) * u 
           + P['A16'] * abs(u) * r 
           + P['A17'] * abs(u) * u 
           + P['A20'] * abs(r) * u 
           + P['A21'] * abs(u) * r 
           + P['A22'] * abs(u) * u 
           + P['A19'] * F_y 
           + T_eR)

    V_dot = np.array([u_dot, v_dot, r_dot, p_dot])

    # ── Earth-frame kinematics ────────────────────────────────────────────────
    R = np.array([
        [np.cos(psi), -np.sin(psi)*np.cos(phi),  0,  0],
        [np.sin(psi),  np.cos(psi)*np.cos(phi),  0,  0],
        [0,            0,                         np.cos(phi), 0],
        [0,            0,                         0,           1],
    ])
    eta_dot = R @ V   # [x_dot, y_dot, psi_dot, phi_dot]

    return V_dot, eta_dot


# ══════════════════════════════════════════════════════════════
#  Saturate actuator commands
# ══════════════════════════════════════════════════════════════

def saturate(T: np.ndarray, lims: dict) -> np.ndarray:
    """
    Clip thrust vector to actuator limits.
    """
    return np.array([
        np.clip(T[0], -lims['TX'], lims['TX']),
        np.clip(T[1], -lims['TY'], lims['TY']),
        np.clip(T[2], -lims['TN'], lims['TN']),
        np.clip(T[3], -lims['TK'], lims['TK']),
    ])