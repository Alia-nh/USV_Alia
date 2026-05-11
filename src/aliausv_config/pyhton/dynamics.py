import numpy as np
import math

class USVParams:
    def __init__(self):
        self.m, self.mx, self.my = 11.8, 27.4193, 39.2354
        self.alphay, self.lx, self.ly = 0.20, 0.15, 0.10
        self.Iz, self.Ix, self.Jz, self.Jx = 2.20, 1.00, 0.5, 0.5
        self.g, self.W, self.GMT, self.hCG = 9.81, 11.8 * 9.81, 0.0962, 0.05
        self.Xu, self.Xuu = -42.5207, 16.2592
        self.Yv, self.Yvv = -11.0785, -178.2183
        self.Nr, self.Nrr = 27.0824, -84.9857
        self.Kp, self.Kpp = -0.8998, -0.8018

def usv4dof(V, T, psi, phi, P: USVParams):
    u, v, r, p = V[0], V[1], V[2], V[3]
    
    M = np.array([
        [P.m + P.mx, 0, 0, 0],
        [0, P.m + P.my, P.my * P.alphay - P.my * P.ly, 0],
        [0, P.my * P.alphay, P.Iz + P.Jz, 0],
        [0, -P.my * P.ly, 0, P.Ix + P.Jx]
    ])
    
    C = np.array([
        [0,              -(P.m + P.my) * r,  0,                0],
        [(P.m + P.mx) * r, 0,               0,                0],
        [-P.my * P.alphay * v, P.mx * u,    0,                0],
        [0,               0,                0,                0]
    ])
    
    Xd = P.Xu * u + P.Xuu * abs(u) * u
    Yd = P.Yv * v + P.Yvv * abs(v) * v
    Nd = P.Nr * r + P.Nrr * abs(r) * r
    Kd = P.Kp * p + P.Kpp * abs(p) * p
    tau_damp = np.array([Xd, Yd, Nd, Kd])
    
    tau_rest = np.array([0, 0, 0, -P.W * P.GMT * phi])
    tau_cen = np.array([0, 0, 0, P.m * P.hCG * (u * r)])
    
    tau = T + tau_damp + tau_rest + tau_cen
    rhs = tau - np.dot(C, V)
    
    Vdot = np.linalg.solve(M, rhs)
    
    R = np.array([
        [math.cos(psi), -math.sin(psi)*math.cos(phi), 0, 0],
        [math.sin(psi),  math.cos(psi)*math.cos(phi), 0, 0],
        [0,              0,                            1, 0],
        [0,              0,                            0, 1],
    ])
    eta_dot = np.dot(R, V)
    
    return Vdot, eta_dot