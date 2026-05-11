#!/usr/bin/env python3
"""
usv_node.py
-----------
ROS1 Node for USV 4-DOF Simulation with RViz Visualization.
"""

import sys
import rospy
import numpy as np
import tf

from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Point, Quaternion, Vector3
from visualization_msgs.msg import Marker, MarkerArray

# Import from local modules
from utils import cumulative_arc, cte_by_projection, project_arc_alos, wrap_to_pi
from path_planning import weighted_astar_via, insert_support_points_around_wp
from path_smoothing import smooth_path_g2cbs_c2, enforce_safe_clearance, resmooth_keep_clearance
from dynamics import usv4dof, default_params, default_lims, saturate
from controller import (ControllerState, default_gains, default_alos,
                        default_guard, default_bank, default_align,
                        alos_guidance, static_guard, compute_psi_des,
                        bank_angle_ref, pid_control, align_gate)
from obstacle_avoidance import default_avo, avo_step

# ══════════════════════════════════════════════════════════════════════
#  PARAMETER ARENA & GRID (Dari main.py)
# ══════════════════════════════════════════════════════════════════════
MAP_W    = 50.0
MAP_H    = 33.0
CELL     = 1.5
L_SHIP   = 1.6

NX = int(np.ceil(MAP_W / CELL))
NY = int(np.ceil(MAP_H / CELL))

OBSTACLES = np.array([
    [20.0, 20.0, 0.25],
    [40.0, 20.0, 0.25],
    [10.0, 10.0, 0.25],
    [30.0, 10.0, 0.25],
    [17.0, 16.5, 0.25],
    [41.0, 16.0, 0.25],
])

MARGIN        = 0.4
SAFE_DIST     = 0.5
SAFE_DIST_PLAN= 2.0 * SAFE_DIST

START    = np.array([ 1.0,  8.0])
WAYPOINT = np.array([25.0, 20.0])
GOAL     = np.array([48.0, 13.0])

DT       = 0.05
U_REF    = 1.5
GOAL_TOL = 2.0
T_MAX    = 300.0

DYN_R = 0.25
DYN1  = {'x': 15.0, 'y0':  8.0, 'vy':  0.5, 'R': DYN_R}
DYN2  = {'x': 37.0, 'y0': 22.0, 'vy': -0.1, 'R': DYN_R}


# ══════════════════════════════════════════════════════════════════════
#  FUNGSI PATH PLANNING
# ══════════════════════════════════════════════════════════════════════
def build_occ_map() -> np.ndarray:
    occ = np.zeros((NY, NX), dtype=np.float32)
    cols = (np.arange(NX) + 0.5) * CELL
    rows = (np.arange(NY) + 0.5) * CELL
    Xg, Yg = np.meshgrid(cols, rows)
    for obs in OBSTACLES:
        cx, cy, r = obs
        mask = (Xg - cx)**2 + (Yg - cy)**2 <= (r + MARGIN)**2
        occ[mask] = 1
    return occ

def plan_path(occ_map: np.ndarray):
    rospy.loginfo("Running Weighted A* (S → WP → G) ...")
    raw_path = weighted_astar_via(
        occ_map, START, WAYPOINT, GOAL,
        epsilon=1.2, safe_dist_plan=SAFE_DIST_PLAN, cell_size=CELL,
    )
    if raw_path is None:
        raise RuntimeError("A* tidak menemukan jalur S → WP → G.")
    
    path_wp = insert_support_points_around_wp(raw_path, WAYPOINT, beta=0.30)
    rospy.loginfo("Smoothing G2-CBS C² ...")
    p_smooth0 = smooth_path_g2cbs_c2(path_wp, n_per_seg=90, eps_rdp=0.9)
    
    rospy.loginfo("Enforcing clearance guard ...")
    p_guard, _ = enforce_safe_clearance(
        p_smooth0, OBSTACLES, SAFE_DIST_PLAN,
        max_iter=90, gain=0.6, max_step=0.8,
        lam=0.14, lam_far=0.0, infl_rad=2.0, ds=0.80,
    )
    
    rospy.loginfo("Re-smoothing dengan pin S/WP/G ...")
    pin_pts = np.array([START, WAYPOINT, GOAL])
    p_final = resmooth_keep_clearance(
        p_guard, OBSTACLES, SAFE_DIST_PLAN,
        n_per_seg=70, alpha=0.30, n_iter=8,
        pin_pts=pin_pts,
    )
    return p_final


# ══════════════════════════════════════════════════════════════════════
#  RVIZ HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
def create_path_msg(path_pts, frame_id="map"):
    msg = Path()
    msg.header.frame_id = frame_id
    msg.header.stamp = rospy.Time.now()
    for pt in path_pts:
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose.position.x = float(pt[0])
        pose.pose.position.y = float(pt[1])
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)
    return msg

def create_sphere_marker(marker_id, x, y, radius, r, g, b, a=1.0):
    m = Marker()
    m.header.frame_id = "map"
    m.header.stamp = rospy.Time.now()
    m.ns = "obstacles"
    m.id = marker_id
    m.type = Marker.SPHERE
    m.action = Marker.ADD
    m.pose.position.x = x
    m.pose.position.y = y
    m.pose.position.z = 0.0
    m.pose.orientation.w = 1.0
    m.scale.x = radius * 2.0
    m.scale.y = radius * 2.0
    m.scale.z = radius * 2.0
    m.color.r = r
    m.color.g = g
    m.color.b = b
    m.color.a = a
    return m

def create_text_marker(marker_id, x, y, text, r=1.0, g=1.0, b=1.0):
    m = Marker()
    m.header.frame_id = "map"
    m.header.stamp = rospy.Time.now()
    m.ns = "labels"
    m.id = marker_id
    m.type = Marker.TEXT_VIEW_FACING
    m.action = Marker.ADD
    m.pose.position.x = x
    m.pose.position.y = y
    m.pose.position.z = 1.5
    m.pose.orientation.w = 1.0
    m.scale.z = 1.0
    m.color.r = r
    m.color.g = g
    m.color.b = b
    m.color.a = 1.0
    m.text = text
    return m

def create_ship_marker(x, y, psi):
    m = Marker()
    m.header.frame_id = "map"
    m.header.stamp = rospy.Time.now()
    m.ns = "ship"
    m.id = 0
    m.type = Marker.ARROW
    m.action = Marker.ADD
    m.pose.position.x = x
    m.pose.position.y = y
    m.pose.position.z = 0.0
    
    q = tf.transformations.quaternion_from_euler(0, 0, psi)
    m.pose.orientation.x = q[0]
    m.pose.orientation.y = q[1]
    m.pose.orientation.z = q[2]
    m.pose.orientation.w = q[3]
    
    m.scale.x = L_SHIP        # Length
    m.scale.y = L_SHIP * 0.4  # Width
    m.scale.z = L_SHIP * 0.4  # Height
    
    m.color.r = 0.0
    m.color.g = 1.0
    m.color.b = 0.0
    m.color.a = 1.0
    return m

def create_boundary_marker(w, h):
    m = Marker()
    m.header.frame_id = "map"
    m.header.stamp = rospy.Time.now()
    m.ns = "boundary"
    m.id = 500
    m.type = Marker.LINE_STRIP
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = 0.2  # line width
    m.color.r = 1.0
    m.color.g = 1.0
    m.color.b = 1.0
    m.color.a = 0.8
    
    # 4 corners of the field
    p1, p2, p3, p4, p5 = Point(), Point(), Point(), Point(), Point()
    p1.x, p1.y = 0.0, 0.0
    p2.x, p2.y = w, 0.0
    p3.x, p3.y = w, h
    p4.x, p4.y = 0.0, h
    p5.x, p5.y = 0.0, 0.0  # close the loop
    m.points = [p1, p2, p3, p4, p5]
    return m


# ══════════════════════════════════════════════════════════════════════
#  MAIN NODE
# ══════════════════════════════════════════════════════════════════════
def main():
    rospy.init_node('usv_simulator', anonymous=True)
    
    # Publishers
    pub_path_plan = rospy.Publisher('/usv/path_planned', Path, queue_size=1, latch=True)
    pub_path_traj = rospy.Publisher('/usv/trajectory', Path, queue_size=10)
    pub_markers   = rospy.Publisher('/usv/markers', MarkerArray, queue_size=10)
    
    br = tf.TransformBroadcaster()

    # 1. Planning
    rospy.loginfo("[1/2] Map & Planning...")
    occ_map = build_occ_map()
    p_final = plan_path(occ_map)
    
    # Publish planned path
    msg_path_plan = create_path_msg(p_final)
    pub_path_plan.publish(msg_path_plan)
    
    # 2. Setup Simulation
    rospy.loginfo("[2/2] Setup Simulation...")
    cum_m = cumulative_arc(p_final)
    dists_wp = np.linalg.norm(p_final - WAYPOINT, axis=1)
    idx_wp_on = int(np.argmin(dists_wp))
    s_wp = float(cum_m[idx_wp_on])
    WP_ZONE = 3.0

    params = default_params()
    lims   = default_lims()
    gains  = default_gains()
    alos   = default_alos()
    guard  = default_guard()
    bank   = default_bank()
    align  = default_align()
    avo    = default_avo(U_REF, L_SHIP)

    x, y = START.copy()
    psi0 = float(np.arctan2(
        p_final[min(1, p_final.shape[0]-1), 1] - START[1],
        p_final[min(1, p_final.shape[0]-1), 0] - START[0],
    ))
    psi, phi = psi0, 0.0
    Vb = np.zeros(4)   # [u, v, r, p]

    ctrl = ControllerState()
    ctrl.reset(psi0)

    t = 0.0
    traj_pts = [[x, y]]
    
    rate = rospy.Rate(1.0 / DT)
    
    rospy.loginfo("=== Simulasi 4-DOF Mulai ===")
    
    while not rospy.is_shutdown():
        # Goal check
        if np.hypot(GOAL[0]-x, GOAL[1]-y) < GOAL_TOL:
            rospy.loginfo(f"Goal reached at t = {t:.2f} s")
            break
            
        if t > T_MAX:
            rospy.logwarn(f"Batas waktu {T_MAX}s tercapai. Simulasi dihentikan.")
            break

        # Dynamic obstacles
        y_d1 = float(np.clip(DYN1['y0'] + DYN1['vy']*t, 0, MAP_H))
        y_d2 = float(np.clip(DYN2['y0'] + DYN2['vy']*t, 0, MAP_H))
        dyn_obs = [
            {'x': DYN1['x'], 'y': y_d1, 'vx': 0.0, 'vy':  DYN1['vy'], 'R': DYN_R},
            {'x': DYN2['x'], 'y': y_d2, 'vx': 0.0, 'vy':  DYN2['vy'], 'R': DYN_R},
        ]

        # ALOS & Control
        pos = np.array([x, y])
        s_on, remaining, proj_pt, psi_id, y_e = project_arc_alos(p_final, cum_m, pos)

        u_bdy, v_bdy, r_bdy, p_bdy = Vb
        U = float(np.hypot(u_bdy, v_bdy))

        psi_los, Delta_eff = alos_guidance(y_e, psi_id, U, s_on, s_wp, WP_ZONE, DT, ctrl, alos)

        dist_wp_abs = abs(s_wp - s_on)
        yaw_avoid, u_ref_eff = static_guard(x, y, psi, OBSTACLES, SAFE_DIST, U_REF, dist_wp_abs, WP_ZONE, guard)

        if abs(y_e) > 0.4:
            psi_base = wrap_to_pi(psi_los + 0.8*np.arctan2(-y_e, 1.0))
        else:
            psi_base = wrap_to_pi(psi_los + yaw_avoid)

        v_pref = u_ref_eff * np.array([np.cos(psi_base), np.sin(psi_base)])
        psi_des_avo, u_cmd_nom, d_cc, use_avo, clr = avo_step(x, y, psi, u_bdy, v_bdy, v_pref, dyn_obs, avo)

        mode_str = 'AVO' if use_avo else 'ALOS'

        psi_des = compute_psi_des(psi_los, yaw_avoid, psi_des_avo, y_e, use_avo, ctrl)
        e_psi_align = float(np.arctan2(np.sin(psi_des_avo - psi), np.cos(psi_des_avo - psi)))
        u_cmd = align_gate(u_cmd_nom, e_psi_align, align)

        e_psi_pid = float(np.arctan2(np.sin(psi_des-psi), np.cos(psi_des-psi)))
        phi_des   = bank_angle_ref(e_psi_pid, Delta_eff, U, DT, ctrl, bank)

        T, _ = pid_control(u_cmd, u_bdy, psi_des, psi, phi_des, phi, r_bdy, p_bdy, DT, ctrl, gains, align)
        T = saturate(T, lims)

        V_dot, eta_dot = usv4dof(Vb, T, psi, phi, params)
        Vb  = Vb  + V_dot * DT
        
        # Velocity clamping
        Vb[0] = float(np.clip(Vb[0], -10.0,  10.0))
        Vb[1] = float(np.clip(Vb[1],  -5.0,   5.0))
        Vb[2] = float(np.clip(Vb[2],  -5.0,   5.0))
        Vb[3] = float(np.clip(Vb[3],  -3.0,   3.0))
        
        x   = x   + float(eta_dot[0]) * DT
        y   = y   + float(eta_dot[1]) * DT
        psi = wrap_to_pi(psi + float(eta_dot[2]) * DT)
        phi = wrap_to_pi(phi + float(eta_dot[3]) * DT)

        traj_pts.append([x, y])
        t += DT

        # ── Visualisasi RViz ─────────────────────────────────────
        
        # 1. Update Trajectory
        msg_traj = create_path_msg(traj_pts)
        pub_path_traj.publish(msg_traj)
        
        # Republish Planned Path so it doesn't timeout in RViz
        msg_path_plan.header.stamp = rospy.Time.now()
        pub_path_plan.publish(msg_path_plan)
        
        # 2. Update Markers
        marker_array = MarkerArray()
        
        # Ship
        marker_array.markers.append(create_ship_marker(x, y, psi))
        
        # Static Obstacles
        for i, obs in enumerate(OBSTACLES):
            marker_array.markers.append(create_sphere_marker(100+i, obs[0], obs[1], obs[2], 1.0, 0.0, 0.0, 0.5))
            
        # Dynamic Obstacles
        marker_array.markers.append(create_sphere_marker(200, DYN1['x'], y_d1, DYN_R, 1.0, 0.5, 0.0, 0.8))
        marker_array.markers.append(create_sphere_marker(201, DYN2['x'], y_d2, DYN_R, 1.0, 0.5, 0.0, 0.8))
        
        # Waypoints
        marker_array.markers.append(create_sphere_marker(300, START[0], START[1], 0.3, 1.0, 1.0, 0.0, 1.0))
        marker_array.markers.append(create_sphere_marker(301, WAYPOINT[0], WAYPOINT[1], 0.3, 1.0, 0.0, 1.0, 1.0))
        marker_array.markers.append(create_sphere_marker(302, GOAL[0], GOAL[1], 0.3, 0.0, 1.0, 1.0, 1.0))
        
        # Labels
        marker_array.markers.append(create_text_marker(400, START[0], START[1], "Start"))
        marker_array.markers.append(create_text_marker(401, WAYPOINT[0], WAYPOINT[1], "WP"))
        marker_array.markers.append(create_text_marker(402, GOAL[0], GOAL[1], "Goal"))
        
        # Mode label near ship
        marker_array.markers.append(create_text_marker(403, x, y, mode_str, r=1.0 if mode_str=='AVO' else 0.5))
        
        # Field Boundary
        marker_array.markers.append(create_boundary_marker(MAP_W, MAP_H))
        
        pub_markers.publish(marker_array)
        
        # 3. Publish TF
        q = tf.transformations.quaternion_from_euler(0, 0, psi)
        br.sendTransform((x, y, 0), q, rospy.Time.now(), "base_link", "map")

        rate.sleep()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass