#!/usr/bin/env python3
import rospy
import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from visualization_msgs.msg import Marker, MarkerArray

from Utils import wrapToPi, cumulativeArc, projectArc_alos
from dynamics import USVParams, usv4dof


def publish_obstacles(obs_pub):
    marker_array = MarkerArray()
    obstacles = [
        (20.0, 20.0, 0.25), (40.0, 20.0, 0.25),
        (10.0, 10.0, 0.25), (30.0, 10.0, 0.25),
        (17.0, 16.5, 0.25), (41.0, 16.0, 0.25)
    ]

    for i, obs in enumerate(obstacles):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "static_obstacles"
        marker.id = i
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD

        marker.pose.position.x = obs[0]
        marker.pose.position.y = obs[1]
        marker.pose.position.z = 0.0

        marker.pose.orientation.w = 1.0

        marker.scale.x = obs[2] * 2.0
        marker.scale.y = obs[2] * 2.0
        marker.scale.z = 0.1

        marker.color.r = 1.0
        marker.color.a = 0.8

        marker_array.markers.append(marker)

    obs_pub.publish(marker_array)


def main():
    rospy.init_node('usv_simulator')
    rate = rospy.Rate(20)
    dt = 0.05

    path_pub = rospy.Publisher('/usv_path', Path, queue_size=1)
    pose_pub = rospy.Publisher('/usv_pose', PoseStamped, queue_size=1)
    obs_pub = rospy.Publisher('/obstacles', MarkerArray, queue_size=1)

    params = USVParams()

    x, y, psi, phi = 1.0, 8.0, 0.0, 0.0
    Vb = np.array([0.0, 0.0, 0.0, 0.0])

    pFinal = np.array([[1.0, 8.0], [15.0, 10.0], [25.0, 20.0], [48.0, 13.0]])
    cumM = cumulativeArc(pFinal)

    eInt_u, eInt_psi, eInt_phi = 0.0, 0.0, 0.0

    lims = {'TX': 150, 'TY': 50, 'TN': 60, 'TK': 40}

    Ku_p, Ku_i, Ku_d = 40, 1.0, 3
    Kpsi_p, Kpsi_i, Kpsi_d = 50, 1.5, 10
    Kphi_p, Kphi_i, Kphi_d = 5, 0.3, 2

    beta_hat = 0.0

    rospy.loginfo("USV Simulation Started...")

    while not rospy.is_shutdown():

        # ===== POSITION =====
        p_now = np.array([x, y]).reshape(2,)

        # ===== ALOS =====
        s_on, remaining, projPoint, psi_id, y_e = projectArc_alos(
            pFinal, cumM, p_now
        )

        # 🔥 FIX SCALAR (WAJIB)
        y_e = float(np.squeeze(y_e))
        psi_id = float(np.squeeze(psi_id))

        # ===== STATE =====
        u, v, r, p = Vb

        # CLAMP
        u = np.clip(u, -3, 3)
        v = np.clip(v, -3, 3)
        r = np.clip(r, -2, 2)
        p = np.clip(p, -2, 2)

        U = np.hypot(u, v)

        Delta_eff = max(0.6, 0.5 + 0.2 * U)

        # 🔥 SAFE DENOM
        denom = Delta_eff**2 + (y_e + Delta_eff * beta_hat)**2
        denom = max(1e-6, float(denom))

        # 🔥 SAFE SQRT
        val = U * Delta_eff / denom
        val = max(0.0, float(val))

        beta_hat_dot = 0.25 * np.sqrt(val) * y_e

        beta_hat += beta_hat_dot * dt
        beta_hat = np.clip(beta_hat, -2.0, 2.0)

        psi_los = psi_id + np.arctan2(-1.2 * y_e, Delta_eff)
        psi_des = wrapToPi(psi_los)

        u_cmd = 1.2

        # ===== PID =====
        e_u = u_cmd - u
        e_psi = wrapToPi(psi_des - psi)
        e_phi = -phi

        eInt_u += e_u * dt
        eInt_psi += e_psi * dt
        eInt_phi += e_phi * dt

        TX = np.clip(Ku_p * e_u + Ku_i * eInt_u - Ku_d * u, -lims['TX'], lims['TX'])
        TN = np.clip(Kpsi_p * e_psi + Kpsi_i * eInt_psi - Kpsi_d * r, -lims['TN'], lims['TN'])
        TK = np.clip(Kphi_p * e_phi + Kphi_i * eInt_phi - Kphi_d * p, -lims['TK'], lims['TK'])

        Tcmd = np.array([TX, 0.0, TN, TK])

        # ===== DYNAMICS =====
        Vdot, eta_dot = usv4dof(Vb, Tcmd, psi, phi, params)
        Vb = Vb + (Vdot * dt).flatten()

        # 🔥 LIMIT STATE
        Vb = np.clip(Vb, -5.0, 5.0)

        # ===== UPDATE =====
        x += eta_dot[0] * dt
        y += eta_dot[1] * dt
        psi = wrapToPi(psi + eta_dot[2] * dt)
        phi = wrapToPi(phi + eta_dot[3] * dt)

        # ===== PUBLISH POSE =====
        pose_msg = PoseStamped()
        pose_msg.header.frame_id = "map"
        pose_msg.header.stamp = rospy.Time.now()

        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y

        cy, sy = np.cos(psi * 0.5), np.sin(psi * 0.5)
        cr, sr = np.cos(phi * 0.5), np.sin(phi * 0.5)

        pose_msg.pose.orientation.w = cr * cy
        pose_msg.pose.orientation.x = sr * cy
        pose_msg.pose.orientation.y = -sr * sy
        pose_msg.pose.orientation.z = cr * sy

        pose_pub.publish(pose_msg)

        # ===== PATH =====
        path_msg = Path()
        path_msg.header.frame_id = "map"

        for pt in pFinal:
            ps = PoseStamped()
            ps.pose.position.x = pt[0]
            ps.pose.position.y = pt[1]
            path_msg.poses.append(ps)

        path_pub.publish(path_msg)

        # ===== OBSTACLES =====
        publish_obstacles(obs_pub)

        rate.sleep()


if __name__ == '__main__':
    main()