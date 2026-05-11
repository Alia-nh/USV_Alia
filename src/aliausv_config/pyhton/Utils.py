import numpy as np
import math


def wrapToPi(ang):
    return math.atan2(math.sin(ang), math.cos(ang))


def cumulativeArc(P):
    P = np.array(P)

    if len(P) < 2:
        return np.array([0.0])

    diffs = np.diff(P, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(dists)))

    return cum


def projectArc_alos(P, cum, p):
    # ===== PASTIKAN FORMAT =====
    P = np.array(P)
    p = np.array(p).reshape(2,)  # wajib 1D

    N = len(P)

    best_dist = float('inf')
    s_on = 0.0
    best_proj = P[0]
    best_i = 0

    # ===== CARI PROYEKSI TERDEKAT =====
    for i in range(N - 1):
        A = P[i]
        B = P[i + 1]

        AB = B - A

        L2 = max(1e-12, np.dot(AB, AB))

        t = np.dot(p - A, AB) / L2
        t = np.clip(t, 0.0, 1.0)

        proj = A + t * AB
        d = np.linalg.norm(p - proj)

        if d < best_dist:
            best_dist = d
            best_i = i
            best_proj = proj
            s_on = cum[i] + t * np.sqrt(L2)

    remaining = cum[-1] - s_on

    # ===== ARAH PATH =====
    AB = P[best_i + 1] - P[best_i]

    if np.linalg.norm(AB) < 1e-9:
        AB = np.array([1.0, 0.0])

    psi_id = math.atan2(AB[1], AB[0])

    # ===== ROTASI KE FRAME PATH =====
    R = np.array([
        [np.cos(psi_id), np.sin(psi_id)],
        [-np.sin(psi_id), np.cos(psi_id)]
    ])

    rel = (p - best_proj).reshape(2,)
    rel_s = np.dot(R, rel)

    # ===== CROSS TRACK ERROR (SCALAR!) =====
    y_e = float(rel_s[1])

    return s_on, remaining, best_proj, psi_id, y_e