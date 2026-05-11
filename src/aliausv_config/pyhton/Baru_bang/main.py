"""
main.py
-------
USV 4-DOF Simulation – entry point.

Pipeline:
  1. Bangun occupancy grid & obstacle map
  2. A* via-WP → raw path (S → WP → G)
  3. G2-CBS C² smoothing
  4. Clearance guard (elastic band)
  5. Re-smooth dengan pin S/WP/G
  6. Loop simulasi: ALOS + Static Guard + AVO + PID 4-DOF
  7. Plot: Figure 1 (global plan), Figure 2 (tracking 2D),
           Figure 3 (state vs time), Figure 4 (CTE & dist)
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')          # ganti ke 'Qt5Agg' jika TkAgg tidak tersedia
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
from matplotlib.gridspec import GridSpec

# ── modul lokal ───────────────────────────────────────────────
from utils           import (cumulative_arc, cte_by_projection,
                              project_arc_alos, wrap_to_pi)
from path_planning   import (weighted_astar_via,
                              insert_support_points_around_wp)
from path_smoothing  import (smooth_path_g2cbs_c2,
                              enforce_safe_clearance,
                              resmooth_keep_clearance)
from dynamics        import usv4dof, default_params, default_lims, saturate
from controller      import (ControllerState,
                              default_gains, default_alos,
                              default_guard, default_bank, default_align,
                              alos_guidance, static_guard,
                              compute_psi_des, bank_angle_ref,
                              pid_control, align_gate)
from obstacle_avoidance import default_avo, avo_step


# ══════════════════════════════════════════════════════════════════════
#  1.  PARAMETER ARENA & GRID
# ══════════════════════════════════════════════════════════════════════

MAP_W    = 50.0    # lebar arena fisik (X, meter)
MAP_H    = 33.0    # tinggi arena fisik (Y, meter)
CELL     = 1.5     # 1 sel grid = 1.5 m
L_SHIP   = 1.6     # panjang kapal (m)

NX = int(np.ceil(MAP_W / CELL))   # jumlah kolom
NY = int(np.ceil(MAP_H / CELL))   # jumlah baris

# ── Obstacles statis [cx, cy, radius] (meter) ──────────────────
OBSTACLES = np.array([
    [20.0, 20.0, 0.25],
    [40.0, 20.0, 0.25],
    [10.0, 10.0, 0.25],
    [30.0, 10.0, 0.25],
    [17.0, 16.5, 0.25],
    [41.0, 16.0, 0.25],
])

MARGIN        = 0.4    # margin visual (bukan radius fisik kapal)
SAFE_DIST     = 0.5    # jarak aman runtime (m)
SAFE_DIST_PLAN= 2.0 * SAFE_DIST   # jarak aman saat planning (m)

# ── Waypoint routing ───────────────────────────────────────────
START    = np.array([ 1.0,  8.0])
WAYPOINT = np.array([25.0, 20.0])
GOAL     = np.array([48.0, 13.0])

# ── Simulasi ───────────────────────────────────────────────────
DT     = 0.05    # time step (s)
U_REF  = 1.5     # kecepatan referensi surge (m/s)
GOAL_TOL = 2.0   # toleransi goal (m) – diperbesar agar tidak terlewat
T_MAX    = 300.0  # batas waktu simulasi (s)

# ── Obstacle dinamis ───────────────────────────────────────────
DYN_R = 0.25
DYN1  = {'x': 15.0, 'y0':  8.0, 'vy':  0.5, 'R': DYN_R}
DYN2  = {'x': 37.0, 'y0': 22.0, 'vy': -0.1, 'R': DYN_R}


# ══════════════════════════════════════════════════════════════════════
#  2.  BANGUN OCCUPANCY GRID
# ══════════════════════════════════════════════════════════════════════

def build_occ_map() -> np.ndarray:
    """
    Buat binary occupancy grid (NY × NX).
    Sel = 1 jika pusat sel berada di dalam radius obstacle + margin.
    """
    occ = np.zeros((NY, NX), dtype=np.float32)
    # Koordinat pusat sel dalam meter
    cols = (np.arange(NX) + 0.5) * CELL
    rows = (np.arange(NY) + 0.5) * CELL
    Xg, Yg = np.meshgrid(cols, rows)
    for obs in OBSTACLES:
        cx, cy, r = obs
        mask = (Xg - cx)**2 + (Yg - cy)**2 <= (r + MARGIN)**2
        occ[mask] = 1
    return occ


# ══════════════════════════════════════════════════════════════════════
#  3.  PATH PLANNING & SMOOTHING
# ══════════════════════════════════════════════════════════════════════

def plan_path(occ_map: np.ndarray):
    """
    Jalankan full pipeline planning:
    A* → insert support points → G2-CBS smooth → guard → re-smooth.
    """
    # ── A* via waypoint ────────────────────────────────────────
    print("Running Weighted A* (S → WP → G) ...")
    raw_path = weighted_astar_via(
        occ_map, START, WAYPOINT, GOAL,
        epsilon=1.2,
        safe_dist_plan=SAFE_DIST_PLAN,
        cell_size=CELL,
    )
    if raw_path is None:
        raise RuntimeError("A* tidak menemukan jalur S → WP → G.")
    print(f"  A* selesai: {raw_path.shape[0]} titik")

    # ── Support points di sekitar WP ───────────────────────────
    path_wp = insert_support_points_around_wp(raw_path, WAYPOINT, beta=0.30)

    # ── G2-CBS C² smoothing awal ───────────────────────────────
    print("Smoothing G2-CBS C² ...")
    p_smooth0 = smooth_path_g2cbs_c2(path_wp, n_per_seg=90, eps_rdp=0.9)

    # ── Clearance guard (elastic band) ─────────────────────────
    print("Enforcing clearance guard ...")
    pin_pts = np.array([START, WAYPOINT, GOAL])
    p_guard, info_guard = enforce_safe_clearance(
        p_smooth0, OBSTACLES, SAFE_DIST_PLAN,
        max_iter=90, gain=0.6, max_step=0.8,
        lam=0.14, lam_far=0.0, infl_rad=2.0, ds=0.80,
        pin_pts=pin_pts,
    )
    print(f"  Min clearance setelah guard = {info_guard['min_clearance']:.3f}")

    # ── Re-smooth + pin S/WP/G ─────────────────────────────────
    print("Re-smoothing dengan pin S/WP/G ...")
    p_final = resmooth_keep_clearance(
        p_guard, OBSTACLES, SAFE_DIST_PLAN,
        n_per_seg=70, alpha=0.30, n_iter=8,
        pin_pts=pin_pts,
    )

    # Force-pin WP tepat ke jalur akhir (jaga-jaga jika smoothing menggeser)
    idx_wp_final = int(np.argmin(np.linalg.norm(p_final - WAYPOINT, axis=1)))
    p_final[idx_wp_final] = WAYPOINT.copy()

    # Verifikasi jarak ke WP
    d_wp = float(np.min(np.linalg.norm(p_final - WAYPOINT, axis=1)))
    print(f"  Jarak pFinal ke WP = {d_wp:.6f} m")

    return raw_path, p_smooth0, p_final


# ══════════════════════════════════════════════════════════════════════
#  4.  SIMULASI UTAMA
# ══════════════════════════════════════════════════════════════════════

def run_simulation(p_final: np.ndarray):
    """
    Loop simulasi 4-DOF ALOS + AVO.
    Mengembalikan semua log array untuk plotting.
    """
    cum_m   = cumulative_arc(p_final)

    # Arc-length ke waypoint
    dists_wp   = np.linalg.norm(p_final - WAYPOINT, axis=1)
    idx_wp_on  = int(np.argmin(dists_wp))
    s_wp       = float(cum_m[idx_wp_on])
    WP_ZONE    = 3.0    # m

    # ── Parameter & gains ──────────────────────────────────────
    params = default_params()
    lims   = default_lims()
    gains  = default_gains()
    alos   = default_alos()
    guard  = default_guard()
    bank   = default_bank()
    align  = default_align()
    avo    = default_avo(U_REF, L_SHIP)

    # ── Inisialisasi state ─────────────────────────────────────
    x, y = START.copy()
    psi0  = float(np.arctan2(
        p_final[min(1, p_final.shape[0]-1), 1] - START[1],
        p_final[min(1, p_final.shape[0]-1), 0] - START[0],
    ))
    psi, phi = psi0, 0.0
    Vb = np.zeros(4)   # [u, v, r, p]

    ctrl = ControllerState()
    ctrl.reset(psi0)

    # ── Log arrays ─────────────────────────────────────────────
    t = 0.0
    logs = {k: [] for k in [
        'time','x','y','psi','phi',
        'x_des','y_des','psi_des','phi_des',
        'u','v_sway','r','speed',
        'cte','dist_obs',
        'beta_hat','mode',
    ]}

    def _log(x_,y_,psi_,phi_,x_d,y_d,psi_d,phi_d,u_,v_,r_,spd,cte_,dobs,bhat,mode_):
        logs['time'].append(t)
        logs['x'].append(x_);      logs['y'].append(y_)
        logs['psi'].append(psi_);  logs['phi'].append(phi_)
        logs['x_des'].append(x_d); logs['y_des'].append(y_d)
        logs['psi_des'].append(psi_d); logs['phi_des'].append(phi_d)
        logs['u'].append(u_);      logs['v_sway'].append(v_)
        logs['r'].append(r_);      logs['speed'].append(spd)
        logs['cte'].append(cte_);  logs['dist_obs'].append(dobs)
        logs['beta_hat'].append(bhat); logs['mode'].append(mode_)

    # Seed awal
    _, e_ct0 = cte_by_projection(p_final, np.array([x, y]))
    dobs0 = _min_dist_to_obs(x, y, OBSTACLES)
    _log(x,y,psi,phi,x,y,psi,0.0,
         Vb[0],Vb[1],Vb[2], np.hypot(Vb[0],Vb[1]),
         e_ct0, dobs0, ctrl.beta_hat, 'INIT')

    theta = np.linspace(0, 2*np.pi, 80)
    traj  = [[x, y]]

    print("\n=== Simulasi 4-DOF Mulai ===")
    step = 0
    while True:
        # ── Cek batas waktu ────────────────────────────────────
        if t > T_MAX:
            print(f"Batas waktu {T_MAX}s tercapai. Simulasi dihentikan.")
            break

        # ── Cek goal ───────────────────────────────────────────
        if np.hypot(GOAL[0]-x, GOAL[1]-y) < GOAL_TOL:
            print(f"Goal reached at t = {t:.2f} s")
            break

        # ── Posisi obstacle dinamis ────────────────────────────
        y_d1 = float(np.clip(DYN1['y0'] + DYN1['vy']*t, 0, MAP_H))
        y_d2 = float(np.clip(DYN2['y0'] + DYN2['vy']*t, 0, MAP_H))

        dyn_obs = [
            {'x': DYN1['x'], 'y': y_d1, 'vx': 0.0, 'vy':  DYN1['vy'], 'R': DYN_R},
            {'x': DYN2['x'], 'y': y_d2, 'vx': 0.0, 'vy':  DYN2['vy'], 'R': DYN_R},
        ]

        # ── Proyeksi path & ALOS ────────────────────────────────
        pos = np.array([x, y])
        s_on, remaining, proj_pt, psi_id, y_e = \
            project_arc_alos(p_final, cum_m, pos)

        u_bdy, v_bdy, r_bdy, p_bdy = Vb
        U = float(np.hypot(u_bdy, v_bdy))

        psi_los, Delta_eff = alos_guidance(
            y_e, psi_id, U, s_on, s_wp, WP_ZONE,
            DT, ctrl, alos,
        )

        # ── Static guard ────────────────────────────────────────
        dist_wp_abs = abs(s_wp - s_on)
        yaw_avoid, u_ref_eff = static_guard(
            x, y, psi, OBSTACLES, SAFE_DIST,
            U_REF, dist_wp_abs, WP_ZONE, guard,
        )

        # ── Kecepatan preferensi (untuk AVO) ───────────────────
        # ALOS sudah memasukkan koreksi CTE di psi_los; cukup tambah static guard
        psi_base = wrap_to_pi(psi_los + yaw_avoid)
        v_pref = u_ref_eff * np.array([np.cos(psi_base), np.sin(psi_base)])

        # ── AVO (obstacle dinamis) ──────────────────────────────
        psi_des_avo, u_cmd_nom, d_cc, use_avo, clr = avo_step(
            x, y, psi, u_bdy, v_bdy,
            v_pref, dyn_obs, avo,
        )

        mode_str = 'AVO' if use_avo else 'ALOS'

        # ── Align gate ─────────────────────────────────────────
        psi_des = compute_psi_des(
            psi_los, yaw_avoid, psi_des_avo, y_e, use_avo, ctrl,
        )
        e_psi_align = float(np.arctan2(
            np.sin(psi_des_avo - psi), np.cos(psi_des_avo - psi)
        ))
        u_cmd = align_gate(u_cmd_nom, e_psi_align, align)

        # ── Bank-angle reference ───────────────────────────────
        e_psi_pid = float(np.arctan2(np.sin(psi_des-psi), np.cos(psi_des-psi)))
        phi_des   = bank_angle_ref(e_psi_pid, Delta_eff, U, DT, ctrl, bank)

        # ── PID → forces ────────────────────────────────────────
        T, _ = pid_control(
            u_cmd, u_bdy,
            psi_des, psi,
            phi_des, phi,
            r_bdy, p_bdy,
            DT, ctrl, gains, align,
        )
        T = saturate(T, lims)

        # ── Dinamika 4-DOF ─────────────────────────────────────
        V_dot, eta_dot = usv4dof(Vb, T, psi, phi, params)
        Vb  = Vb  + V_dot * DT
        # Velocity clamping – physical safety guard
        Vb[0] = float(np.clip(Vb[0], -10.0,  10.0))   # surge u
        Vb[1] = float(np.clip(Vb[1],  -5.0,   5.0))   # sway  v
        Vb[2] = float(np.clip(Vb[2],  -5.0,   5.0))   # yaw rate r
        Vb[3] = float(np.clip(Vb[3],  -3.0,   3.0))   # roll rate p
        x   = x   + float(eta_dot[0]) * DT
        y   = y   + float(eta_dot[1]) * DT
        psi = wrap_to_pi(psi + float(eta_dot[2]) * DT)
        phi = wrap_to_pi(phi + float(eta_dot[3]) * DT)

        traj.append([x, y])
        t += DT
        step += 1

        # ── Log ─────────────────────────────────────────────────
        _, e_ct = cte_by_projection(p_final, np.array([x, y]))
        obs_all = np.vstack([
            OBSTACLES,
            [DYN1['x'], y_d1, DYN_R],
            [DYN2['x'], y_d2, DYN_R],
        ])
        dobs = _min_dist_to_obs(x, y, obs_all)

        _log(x, y, psi, phi,
             float(proj_pt[0]), float(proj_pt[1]),
             psi_des, phi_des,
             Vb[0], Vb[1], Vb[2], float(np.hypot(Vb[0],Vb[1])),
             e_ct, dobs, ctrl.beta_hat, mode_str)

        # Cetak status setiap 5 detik
        if step % int(5.0/DT) == 0:
            print(f"  t={t:6.1f}s  pos=({x:.1f},{y:.1f})  "
                  f"u={Vb[0]:.2f}  |CTE|={abs(e_ct):.3f}  mode={mode_str}")

    # Konversi ke numpy
    traj = np.array(traj)
    for k in logs:
        logs[k] = np.array(logs[k])

    # Jarak traj ke WP
    d_traj_wp = float(np.min(np.hypot(
        traj[:,0] - WAYPOINT[0], traj[:,1] - WAYPOINT[1]
    )))
    print(f"Jarak minimum trajektori ke WP = {d_traj_wp:.3f} m")

    return traj, logs


# ══════════════════════════════════════════════════════════════════════
#  5.  HELPER
# ══════════════════════════════════════════════════════════════════════

def _min_dist_to_obs(x: float, y: float, obs: np.ndarray) -> float:
    """Minimum clearance dari titik (x,y) ke semua obstacle (bukan signed)."""
    d = np.inf
    for k in range(obs.shape[0]):
        cx, cy, r = obs[k]
        d = min(d, float(np.hypot(x-cx, y-cy)) - r)
    return d


# ══════════════════════════════════════════════════════════════════════
#  6.  VISUALISASI
# ══════════════════════════════════════════════════════════════════════

def _draw_obstacles(ax, obs, safe_dist, theta, color='red'):
    for k in range(obs.shape[0]):
        cx, cy, r = obs[k]
        circle = plt.Circle((cx, cy), r, color=color, alpha=0.25)
        ax.add_patch(circle)
        ring_x = cx + (r + safe_dist)*np.cos(theta)
        ring_y = cy + (r + safe_dist)*np.sin(theta)
        ax.plot(ring_x, ring_y, '--', color=color, linewidth=0.8)


def plot_global_plan(raw_path, p_smooth0, p_final):
    """Figure 1: Global path planning overview."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title('Weighted A* Global Plan', fontsize=14)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.set_xlim(0, MAP_W); ax.set_ylim(0, MAP_H)
    ax.set_aspect('equal'); ax.grid(True)

    theta = np.linspace(0, 2*np.pi, 80)
    _draw_obstacles(ax, OBSTACLES, SAFE_DIST, theta)

    ax.plot(*START,    'yo', ms=8, label='Start',    zorder=5)
    ax.plot(*WAYPOINT, 'mo', ms=8, label='Waypoint', zorder=5)
    ax.plot(*GOAL,     'ro', ms=8, label='Goal',     zorder=5)

    ax.plot(raw_path[:,0], raw_path[:,1], 'm-.', lw=1.2, label='A* raw')
    ax.plot(p_smooth0[:,0], p_smooth0[:,1], 'c--', lw=1.5, label='G2-CBS smooth')
    ax.plot(p_final[:,0], p_final[:,1], 'k-', lw=2.2, label='Final (PIN S/WP/G)')

    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig


def plot_tracking_2d(p_final, traj, logs):
    """Figure 2: 2D trajectory + animasi posisi akhir."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_title('USV Dynamic 4-DOF – Tracking 2D', fontsize=14)
    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
    ax.set_xlim(0, MAP_W); ax.set_ylim(0, MAP_H)
    ax.set_aspect('equal'); ax.grid(True)

    theta = np.linspace(0, 2*np.pi, 80)
    _draw_obstacles(ax, OBSTACLES, SAFE_DIST, theta)

    # Obstacle dinamis – gambar posisi akhir
    t_end = float(logs['time'][-1])
    y_d1_end = float(np.clip(DYN1['y0'] + DYN1['vy']*t_end, 0, MAP_H))
    y_d2_end = float(np.clip(DYN2['y0'] + DYN2['vy']*t_end, 0, MAP_H))
    for (cx, cy_) in [(DYN1['x'], y_d1_end), (DYN2['x'], y_d2_end)]:
        c = plt.Circle((cx, cy_), DYN_R, color='orange', alpha=0.5)
        ax.add_patch(c)
        ax.plot(cx+(DYN_R+SAFE_DIST)*np.cos(theta),
                cy_+(DYN_R+SAFE_DIST)*np.sin(theta),
                '--', color='orange', lw=0.8)

    ax.plot(*START,    'yo', ms=8, label='Start')
    ax.plot(*WAYPOINT, 'mo', ms=8, label='Waypoint')
    ax.plot(*GOAL,     'ro', ms=8, label='Goal')
    ax.plot(p_final[:,0], p_final[:,1], 'k-', lw=1.2, label='Planned path')
    ax.plot(traj[:,0], traj[:,1], 'g-', lw=2.0, label='Actual trajectory')

    # Kapal di posisi akhir (ikon segitiga)
    x_end = float(logs['x'][-1])
    y_end = float(logs['y'][-1])
    psi_end = float(logs['psi'][-1])
    _draw_ship_icon(ax, x_end, y_end, psi_end, scale=1.2, color='green')

    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig


def _draw_ship_icon(ax, x, y, psi, scale=1.0, color='green'):
    """Gambar ikon kapal sederhana (haluan runcing) di (x,y) dengan yaw psi."""
    pts = scale * np.array([
        [ 1.00,  0.00],
        [-0.80,  0.45],
        [-0.40,  0.00],
        [-0.80, -0.45],
    ])
    c, s = np.cos(psi), np.sin(psi)
    R = np.array([[c,-s],[s,c]])
    pts_rot = (R @ pts.T).T + np.array([x, y])
    poly = plt.Polygon(pts_rot, closed=True,
                       facecolor=color, edgecolor='k', linewidth=0.8, zorder=6)
    ax.add_patch(poly)


def plot_states(logs):
    """Figure 3: X, Y, heading ψ, roll φ — actual vs desired."""
    t  = logs['time']
    fig = plt.figure(figsize=(12, 10))
    fig.suptitle('States vs Time (Actual vs Desired)', fontsize=14, fontweight='bold')
    gs = GridSpec(4, 1, figure=fig, hspace=0.35)

    state_pairs = [
        ('x',   'x_des',   'X [m]'),
        ('y',   'y_des',   'Y [m]'),
        ('psi', 'psi_des', 'ψ [deg]'),
        ('phi', 'phi_des', 'φ [deg]'),
    ]
    axes = []
    ax0 = None
    for i, (key_a, key_d, ylabel) in enumerate(state_pairs):
        # pass sharex at creation time for compatibility with older matplotlib
        ax = fig.add_subplot(gs[i], sharex=ax0) if ax0 is not None else fig.add_subplot(gs[i])
        if ax0 is None:
            ax0 = ax
        ya = logs[key_a].copy()
        yd = logs[key_d].copy()
        if 'psi' in key_a or 'phi' in key_a:
            ya = np.unwrap(ya) * 180/np.pi
            yd = np.unwrap(yd) * 180/np.pi
        ax.plot(t, ya, lw=1.8, label='Actual')
        ax.plot(t, yd, '--', lw=1.4, label='Desired')
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(True)
        if i == 0:
            ax.legend(loc='upper right', ncol=2)
        axes.append(ax)
    axes[-1].set_xlabel('Time [s]', fontsize=11)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_diagnostics(logs):
    """Figure 4: CTE + distance to obstacles + body velocities."""
    t = logs['time']

    fig = plt.figure(figsize=(12, 10))
    fig.suptitle('Diagnostics', fontsize=14, fontweight='bold')
    gs = GridSpec(4, 1, figure=fig, hspace=0.38)

    # ── CTE ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, np.abs(logs['cte']), 'm-', lw=1.5)
    ax1.set_ylabel('|CTE| [m]', fontsize=11)
    ax1.set_title('Cross-Track Error')
    ax1.grid(True)

    # ── Distance to obstacles ───────────────────────────────────
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(t, logs['dist_obs'], 'b-', lw=1.5, label='Min dist to obs')
    ax2.axhline(SAFE_DIST, color='r', linestyle='--', label='Safe dist')
    ax2.set_ylabel('Min dist [m]', fontsize=11)
    ax2.set_title('Distance to (Static + Dynamic) Obstacles')
    ax2.legend(loc='upper right')
    ax2.grid(True)

    # ── Surge u ─────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.plot(t, logs['u'],     lw=1.5, label='u (surge)')
    ax3.plot(t, logs['speed'], lw=1.2, linestyle='--', label='|v| (speed)')
    ax3.axhline(U_REF, color='r', linestyle=':', label='u_ref')
    ax3.set_ylabel('Speed [m/s]', fontsize=11)
    ax3.legend(loc='upper right')
    ax3.grid(True)

    # ── Yaw rate r ──────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.plot(t, np.rad2deg(logs['r']), 'g-', lw=1.5)
    ax4.set_ylabel('r [deg/s]', fontsize=11)
    ax4.set_xlabel('Time [s]', fontsize=11)
    ax4.set_title('Yaw Rate')
    ax4.grid(True)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ══════════════════════════════════════════════════════════════════════
#  7.  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  USV 4-DOF Simulation (Python port)")
    print("=" * 60)

    # ── Build map ─────────────────────────────────────────────
    print("\n[1/3] Building occupancy map ...")
    occ_map = build_occ_map()

    # ── Path planning ─────────────────────────────────────────
    print("\n[2/3] Path planning & smoothing ...")
    raw_path, p_smooth0, p_final = plan_path(occ_map)

    # ── Figure 1: global plan ─────────────────────────────────
    fig1 = plot_global_plan(raw_path, p_smooth0, p_final)
    plt.pause(0.1)

    # ── Simulation ───────────────────────────────────────────
    print("\n[3/3] Running simulation ...")
    traj, logs = run_simulation(p_final)

    # ── Figures 2-4 ──────────────────────────────────────────
    print("\nGenerating plots ...")
    fig2 = plot_tracking_2d(p_final, traj, logs)
    fig3 = plot_states(logs)
    fig4 = plot_diagnostics(logs)

    # ── Summary stats ────────────────────────────────────────
    phi_max = float(np.max(np.abs(np.rad2deg(logs['phi']))))
    print(f"\nMaksimum |roll| = {phi_max:.3f} deg")
    print(f"Simulasi selesai  T = {float(logs['time'][-1]):.2f} s")
    print(f"Total steps       = {len(logs['time'])}")

    plt.show()


if __name__ == '__main__':
    main()