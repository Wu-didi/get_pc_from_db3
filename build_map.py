#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 仅能合成pcd

import os
import csv
import glob
import math
import bisect
import numpy as np


# ---------- PCD 读写（你的 ASCII 格式） ----------
def read_pcd_ascii(path: str):
    with open(path, 'r') as f:
        lines = f.readlines()
    data_idx = 0
    for i, line in enumerate(lines):
        if line.startswith('DATA'):
            data_idx = i + 1
            break
    pts = []
    for line in lines[data_idx:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        x = float(parts[0]); y = float(parts[1]); z = float(parts[2])
        intensity = float(parts[3]) if len(parts) > 3 else 0.0
        pts.append([x, y, z, intensity])
    return np.array(pts, dtype=np.float32)


def write_pcd_ascii(path: str, points: np.ndarray):
    n = points.shape[0]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA ascii\n"
    )
    with open(path, 'w') as f:
        f.write(header)
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]} {p[3]}\n")


# ---------- 四元数、欧拉 ----------
def quat_to_euler(qx, qy, qz, qw):
    # roll
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch
    sinp = 2 * (qw * qy - qz * qx)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    # yaw (这是你节点里还原出来的，0 北、东为正)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    yaw_north = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw_north


def euler_to_R(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [0,    0, 1]], float)
    Ry = np.array([[cp, 0, sp],
                   [0,  1, 0],
                   [-sp,0, cp]], float)
    Rx = np.array([[1, 0,  0],
                   [0, cr, -sr],
                   [0, sr,  cr]], float)
    return Rz @ Ry @ Rx


# ---------- 经纬度 → 局部平面 ----------
def latlonalt_to_local(lat, lon, alt, lat0, lon0, alt0):
    # 小范围够用的近似
    k = 111320.0
    x = (lon - lon0) * k * math.cos(math.radians(lat0))
    y = (lat - lat0) * k
    z = alt - alt0
    return np.array([x, y, z], float)


# ---------- 读 CSV ----------
def load_imu_csv(path: str):
    ts_list = []
    q_list = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row['timestamp_ns'])
            qx = float(row['ori_x']); qy = float(row['ori_y'])
            qz = float(row['ori_z']); qw = float(row['ori_w'])
            ts_list.append(ts)
            q_list.append((qx, qy, qz, qw))
    return ts_list, q_list  # 已经是写入顺序，一般就是时间升序


def load_gps_csv(path: str):
    ts_list = []
    llh_list = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row['timestamp_ns'])
            lat = float(row['latitude'])
            lon = float(row['longitude'])
            alt = float(row['altitude'])
            ts_list.append(ts)
            llh_list.append((lat, lon, alt))
    return ts_list, llh_list


def find_closest_by_bisect(ts, ts_list, data_list):
    pos = bisect.bisect_left(ts_list, ts)
    candidates = []
    if pos > 0:
        candidates.append(pos - 1)
    if pos < len(ts_list):
        candidates.append(pos)
    best_i = None
    best_dt = None
    for i in candidates:
        dt = abs(ts_list[i] - ts)
        if best_i is None or dt < best_dt:
            best_i = i
            best_dt = dt
    return data_list[best_i]


def main():
    # 目录配置
    # 你可以改成参数形式；这里写死一下
    pcd_dir = '/home/wudi/slam/get_pc_from_db3/all_topic_lidar'  # 当前目录放两帧 pcd
    imu_csv = '/home/wudi/slam/pcd2scan_slam_toolbox/logs/imu.csv'
    gps_csv = '/home/wudi/slam/pcd2scan_slam_toolbox/logs/gps.csv'
    out_pcd = './map.pcd'


    imu_ts, imu_data = load_imu_csv(imu_csv)
    gps_ts, gps_data = load_gps_csv(gps_csv)

    if not gps_ts:
        raise RuntimeError("gps.csv 里面没有数据")

    # 用第一条 GPS 当原点
    lat0, lon0, alt0 = gps_data[0]

    all_points = []

    pcd_files = sorted(glob.glob(os.path.join(pcd_dir, '*.pcd')))
    for pcd_path in pcd_files:
        name = os.path.basename(pcd_path)
        ts_str = os.path.splitext(name)[0].split('_')[-1]
        try:
            ts_ns = int(ts_str)
        except ValueError:
            # 不是按时间戳命名的跳过
            continue

        pts = read_pcd_ascii(pcd_path)  # [N,4]

        # 找最近的 imu / gps
        qx, qy, qz, qw = find_closest_by_bisect(ts_ns, imu_ts, imu_data)
        lat, lon, alt = find_closest_by_bisect(ts_ns, gps_ts, gps_data)

        # 四元数 -> roll, pitch, yaw(北为0)
        roll, pitch, yaw_north = quat_to_euler(qx, qy, qz, qw)

        # 重点：把“北为0”转成 ENU “东为0，逆时针为正”
        yaw_ros = math.pi / 2.0 - yaw_north

        R = euler_to_R(roll, pitch, yaw_ros)
        t = latlonalt_to_local(lat, lon, alt, lat0, lon0, alt0)

        xyz = pts[:, :3]
        xyz_world = (R @ xyz.T).T + t
        inten = pts[:, 3:4]
        world_pts = np.hstack([xyz_world, inten])
        all_points.append(world_pts)

        print(f"done {name}, {xyz.shape[0]} pts")

    if not all_points:
        print("no pcd processed")
        return

    big = np.vstack(all_points)
    write_pcd_ascii(out_pcd, big)
    print(f"saved {out_pcd}, total {big.shape[0]} points")


if __name__ == '__main__':
    main()
