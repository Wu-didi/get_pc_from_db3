#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多帧 PCD + IMU + GPS → UTM 坐标系下全局点云 + 2D 栅格 PNG + map.yaml

步骤：
1. 从 pcd_dir 读取多帧点云（文件名中包含纳秒时间戳）
2. 从 imu.csv / gps.csv 读取对应姿态和经纬度
3. 经纬度 → UTM (E, N)，再减去第一帧 UTM 作为局部原点 (UTM-local)
4. 用 IMU 姿态 + UTM-local 位姿，把每帧点云变换到统一世界系，拼成 map 点云
5. 去地面 → 投影 XY 平面 → 生成 2D 栅格，输出 PNG + NPY
6. 生成 map.yaml（ROS nav/map_server 可直接用）
"""

import os
import csv
import glob
import math
import bisect
import argparse

import numpy as np
import cv2
import pyproj


# ------------------------ PCD 读写（ASCII） ------------------------

def read_pcd_ascii(path: str) -> np.ndarray:
    """读取 ASCII PCD，返回 (N,4): x,y,z,intensity"""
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
        x = float(parts[0])
        y = float(parts[1])
        z = float(parts[2])
        intensity = float(parts[3]) if len(parts) > 3 else 0.0
        pts.append([x, y, z, intensity])
    if not pts:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(pts, dtype=np.float32)


def write_pcd_ascii(path: str, points: np.ndarray):
    """将 (N,4) 点云写为 ASCII PCD"""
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


# ------------------------ 四元数 / 欧拉 / 旋转 ------------------------

def quat_to_euler(qx, qy, qz, qw):
    """四元数 -> (roll, pitch, yaw_north)，yaw_north: 北为0，东为正"""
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

    # yaw (北为0、东为正)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    yaw_north = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw_north


def euler_to_R(roll, pitch, yaw):
    """Z-Y-X 欧拉角 -> 旋转矩阵"""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [0,    0, 1]], float)
    Ry = np.array([[cp, 0, sp],
                   [0,  1, 0],
                   [-sp, 0, cp]], float)
    Rx = np.array([[1, 0,  0],
                   [0, cr, -sr],
                   [0, sr,  cr]], float)
    return Rz @ Ry @ Rx


# ------------------------ IMU / GPS CSV 读取 ------------------------

def load_imu_csv(path: str):
    ts_list = []
    q_list = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts = int(row['timestamp_ns'])
            qx = float(row['ori_x'])
            qy = float(row['ori_y'])
            qz = float(row['ori_z'])
            qw = float(row['ori_w'])
            ts_list.append(ts)
            q_list.append((qx, qy, qz, qw))
    return ts_list, q_list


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
    """在 ts_list 中找到与 ts 最接近的项，返回对应 data_list 元素"""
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


# ------------------------ 经纬度 <-> UTM ------------------------

def make_utm_transformers(lat0, lon0):
    """
    根据参考点经纬度选择 UTM 分区，创建正向 / 反向 Transformer。
    正向: WGS84(lat,lon) -> UTM(E,N)
    反向: UTM(E,N) -> WGS84(lat,lon)
    """
    zone = int((lon0 + 180.0) // 6) + 1  # 1..60
    print(f"[UTM] 参考点经度 lon0={lon0:.6f}，使用 UTM zone {zone}")
    if lat0 >= 0:
        epsg_code = 32600 + zone  # 北半球
    else:
        epsg_code = 32700 + zone  # 南半球

    # 正向：经纬度 -> UTM
    fwd = pyproj.Transformer.from_crs(
        "EPSG:4326",         # WGS84
        f"EPSG:{epsg_code}", # UTM
        always_xy=True       # (lon, lat)
    )
    # 反向：UTM -> 经纬度
    inv = pyproj.Transformer.from_crs(
        f"EPSG:{epsg_code}",
        "EPSG:4326",
        always_xy=True
    )
    return fwd, inv, zone, epsg_code


def latlonalt_to_utm_local(lat, lon, alt,
                           lat0, lon0, alt0,
                           utm_fwd,
                           origin_E, origin_N):
    """
    经纬度 -> UTM -> 局部坐标系 (以 origin_E, origin_N 为原点)
    """
    E, N = utm_fwd.transform(lon, lat)
    x = E - origin_E  # UTM-local
    y = N - origin_N
    z = alt - alt0
    return np.array([x, y, z], float)


# ------------------------ 2D 栅格相关 ------------------------

# def remove_ground_by_height(pts: np.ndarray,
#                             ground_percentile: float = 15.0,
#                             ground_thresh: float = 0.9):
#     """
#     用 z 分布粗略估计地面：
#     - ground_z = z 的 ground_percentile 分位数
#     - z > ground_z + ground_thresh 视为非地面
#     """
#     z = pts[:, 2]
#     ground_z = np.percentile(z, ground_percentile)
#     non_ground_mask = z > (ground_z + ground_thresh)
#     nonground_pts = pts[non_ground_mask]

#     print(f"[Ground] 总点数: {pts.shape[0]}")
#     print(f"[Ground] 估计地面高度 ground_z ≈ {ground_z:.3f} m")
#     print(f"[Ground] 非地面点数: {nonground_pts.shape[0]}")
#     return nonground_pts, ground_z


def remove_ground_by_height(
    pts: np.ndarray,
    ground_percentile: float = 5.0,
    ground_thresh: float = 0.2,
):
    """
    用高度统计粗略估计地面：
    - 取 z 的 low-percentile 作为地面参考高度
    - z > ground_z + ground_thresh 的认为是非地面
    """
    z = pts[:, 2]
    ground_z = np.percentile(z, ground_percentile)
    non_ground_mask = z > (ground_z + ground_thresh)
    nonground_pts = pts[non_ground_mask]

    print(f"总点数: {pts.shape[0]}")
    print(f"估计地面高度 ground_z ≈ {ground_z:.3f} m")
    print(f"非地面点数: {nonground_pts.shape[0]}")
    return nonground_pts, ground_z





def points_to_grid(pts_xy: np.ndarray,
                   resolution: float = 0.1,
                   padding: float = 1.0,
                   max_radius: float = 200.0,
                   use_percentile_clip: bool = True):
    """
    XY 平面点 -> 栅格
    返回: grid(int8), origin_x, origin_y, resolution
    """
    if pts_xy.shape[0] == 0:
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution

    # 过滤 NaN
    valid = np.isfinite(pts_xy).all(axis=1)
    pts_xy = pts_xy[valid]
    if pts_xy.shape[0] == 0:
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution

    xs = pts_xy[:, 0]
    ys = pts_xy[:, 1]

    # debug 原始范围
    print(f"[Grid] 原始 X 范围: [{xs.min():.3f}, {xs.max():.3f}] m")
    print(f"[Grid] 原始 Y 范围: [{ys.min():.3f}, {ys.max():.3f}] m")

    # 半径裁剪，防止特别远的离群点
    r = np.sqrt(xs * xs + ys * ys)
    radius_mask = r <= max_radius
    if not radius_mask.any():
        print("[Grid] 警告：半径裁剪后无点，返回 1x1 栅格。")
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution
    xs = xs[radius_mask]
    ys = ys[radius_mask]

    # 百分位裁剪 X/Y 离群点
    if use_percentile_clip:
        x1, x99 = np.percentile(xs, [1, 99])
        y1, y99 = np.percentile(ys, [1, 99])
        clip_mask = (xs >= x1) & (xs <= x99) & (ys >= y1) & (ys <= y99)
        xs = xs[clip_mask]
        ys = ys[clip_mask]
        print(f"[Grid] 百分位裁剪后 X:[{xs.min():.3f},{xs.max():.3f}], "
              f"Y:[{ys.min():.3f},{ys.max():.3f}]")

    xmin = xs.min() - padding
    xmax = xs.max() + padding
    ymin = ys.min() - padding
    ymax = ys.max() + padding

    width = int(math.ceil((xmax - xmin) / resolution))
    height = int(math.ceil((ymax - ymin) / resolution))
    print(f"[Grid] 栅格范围 X:[{xmin:.2f},{xmax:.2f}] Y:[{ymin:.2f},{ymax:.2f}]")
    print(f"[Grid] 栅格尺寸: width={width}, height={height}, res={resolution}m")

    max_dim = 20000
    if width <= 0 or height <= 0 or width > max_dim or height > max_dim:
        print("[Grid] 警告：栅格尺寸异常或过大，返回 1x1。")
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, xmin, ymin, resolution

    grid = np.zeros((height, width), dtype=np.int8)

    cols = ((xs - xmin) / resolution).astype(np.int32)
    rows = ((ys - ymin) / resolution).astype(np.int32)

    mask = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    cols = cols[mask]
    rows = rows[mask]

    # 图像坐标系：y 向下
    rows_img = (height - 1) - rows
    grid[rows_img, cols] = 100  # occupied

    return grid, xmin, ymin, resolution


def grid_to_png(grid: np.ndarray, out_png: str):
    """OccupancyGrid -> PNG: free=255, occupied=0"""
    img = np.full(grid.shape, 255, dtype=np.uint8)
    img[grid == 100] = 0
    cv2.imwrite(out_png, img)
    print(f"[Grid] 已保存 PNG: {out_png}")


def write_map_yaml(out_yaml: str,
                   image_path: str,
                   resolution: float,
                   origin_x: float,
                   origin_y: float,
                   origin_yaw: float,
                   utm_zone: int,
                   utm_epsg: int,
                   lat_origin: float,
                   lon_origin: float,
                   E_origin: float,
                   N_origin: float):
    """
    写出 ROS 标准 map.yaml
    origin: [origin_x, origin_y, origin_yaw]
    并附带 UTM / 经纬度信息作为注释
    """
    # 为了 ROS 方便，yaml 里 image 一般用相对路径
    image_rel = os.path.basename(image_path)

    content = []
    content.append(f"image: {image_rel}")
    content.append(f"resolution: {resolution:.6f}")
    content.append(f"origin: [{origin_x:.6f}, {origin_y:.6f}, {origin_yaw:.6f}]")
    content.append("negate: 0")
    content.append("occupied_thresh: 0.65")
    content.append("free_thresh: 0.196")
    # 一些额外注释信息，方便以后查
    content.append(f"# UTM zone: {utm_zone}, EPSG:{utm_epsg}")
    content.append(f"# PNG origin UTM: E={E_origin:.3f}, N={N_origin:.3f}")
    content.append(f"# PNG origin GPS: lat={lat_origin:.8f}, lon={lon_origin:.8f}")

    with open(out_yaml, 'w') as f:
        f.write("\n".join(content) + "\n")

    print(f"[YAML] 已生成 map.yaml: {out_yaml}")


# ------------------------ 主流程 ------------------------

def main():
    parser = argparse.ArgumentParser("多帧 PCD + IMU + GPS → UTM 地图 + 2D 栅格 + map.yaml")
    parser.add_argument("--pcd-dir", type=str,
                        default="/home/wudi/slam/get_pc_from_db3/all_topic_lidar",
                        help="单帧 PCD 文件目录，文件名中需包含纳秒时间戳")
    parser.add_argument("--imu-csv", type=str,
                        default="/home/wudi/slam/Box_AD/logs/imu.csv",
                        help="IMU CSV 路径")
    parser.add_argument("--gps-csv", type=str,
                        default="/home/wudi/slam/Box_AD/logs/gps.csv",
                        help="GPS CSV 路径")
    parser.add_argument("--out-map-pcd", type=str,
                        default="./map.pcd",
                        help="输出合成全局点云路径")
    parser.add_argument("--no-save-map-pcd", action="store_true",
                        help="不保存合成 map.pcd，只生成 2D 栅格")

    parser.add_argument("--out-png", type=str,
                        default="./map_2d.png",
                        help="输出 2D 栅格 PNG")
    parser.add_argument("--out-grid", type=str,
                        default="./map_grid.npy",
                        help="输出 2D 栅格 numpy 数组")
    parser.add_argument("--out-yaml", type=str,
                        default="./map.yaml",
                        help="输出 map.yaml 路径 (ROS map_server / nav2 可用)")

    parser.add_argument("--res", type=float, default=0.1,
                        help="2D 栅格分辨率 (m/cell)")
    parser.add_argument("--ground-percentile", type=float, default=15.0,
                        help="估计地面高度的 z 分位数，默认 15")
    parser.add_argument("--ground-thresh", type=float, default=0.9,
                        help="z 高于 ground_z+thresh 视为非地面")
    parser.add_argument("--padding", type=float, default=1.0,
                        help="栅格边界外扩 (m)")
    parser.add_argument("--max-radius", type=float, default=200.0,
                        help="以 (0,0) 为中心的最大半径，超出丢弃")
    parser.add_argument("--no-percentile-clip", action="store_true",
                        help="关闭 1%-99% 百分位裁剪离群点")

    args = parser.parse_args()

    # 1) 读取 IMU / GPS
    imu_ts, imu_data = load_imu_csv(args.imu_csv)
    gps_ts, gps_data = load_gps_csv(args.gps_csv)
    if not gps_ts:
        raise RuntimeError("gps.csv 中没有数据")

    # 参考原点：第一条 GPS
    lat0, lon0, alt0 = gps_data[0]
    utm_fwd, utm_inv, utm_zone, utm_epsg = make_utm_transformers(lat0, lon0)
    origin_E, origin_N = utm_fwd.transform(lon0, lat0)
    print(f"[UTM] 使用 UTM zone {utm_zone}, EPSG:{utm_epsg}")
    print(f"[UTM] 原点 GPS: lat0={lat0:.8f}, lon0={lon0:.8f}, alt0={alt0:.2f}")
    print(f"[UTM] 原点 UTM: E0={origin_E:.3f}, N0={origin_N:.3f}")

    # 2) 读取多帧 PCD 并拼接
    pcd_files = sorted(glob.glob(os.path.join(args.pcd_dir, '*.pcd')))
    if not pcd_files:
        print(f"[PCD] 目录中没有 pcd 文件: {args.pcd_dir}")
        return

    all_points = []
    for pcd_path in pcd_files:
        name = os.path.basename(pcd_path)
        # 假设文件名形如: something_1234567890123456789.pcd
        ts_str = os.path.splitext(name)[0].split('_')[-1]
        try:
            ts_ns = int(ts_str)
        except ValueError:
            print(f"[PCD] 跳过无法解析时间戳的文件: {name}")
            continue

        pts = read_pcd_ascii(pcd_path)  # (N,4)
        if pts.shape[0] == 0:
            print(f"[PCD] 文件无点，跳过: {name}")
            continue

        # 最近的 IMU / GPS
        qx, qy, qz, qw = find_closest_by_bisect(ts_ns, imu_ts, imu_data)
        lat, lon, alt = find_closest_by_bisect(ts_ns, gps_ts, gps_data)

        # 四元数 -> roll, pitch, yaw(北为0)
        roll, pitch, yaw_north = quat_to_euler(qx, qy, qz, qw)
        # 北为0 -> ENU: 东为0、逆时针为正
        yaw_ros = math.pi / 2.0 - yaw_north
        R = euler_to_R(roll, pitch, yaw_ros)

        # 经纬度 -> UTM-local 平移向量
        t = latlonalt_to_utm_local(
            lat, lon, alt,
            lat0, lon0, alt0,
            utm_fwd,
            origin_E, origin_N
        )

        xyz = pts[:, :3]
        inten = pts[:, 3:4]
        xyz_world = (R @ xyz.T).T + t
        world_pts = np.hstack([xyz_world, inten])
        all_points.append(world_pts)

        print(f"[PCD] 处理 {name}, 点数 {xyz.shape[0]}")

    if not all_points:
        print("[PCD] 没有成功处理的点云帧")
        return

    big = np.vstack(all_points)
    print(f"[PCD] 合成点云总点数: {big.shape[0]}")

    # 可选：保存 map.pcd
    if not args.no_save_map_pcd:
        write_pcd_ascii(args.out_map_pcd, big)
        print(f"[PCD] 已保存合成点云: {args.out_map_pcd}")




        # 3) 生成 2D 栅格
    #    先用合成点云 big 的 xyz
    xyz_all = big[:, :3]

    # (1) 先过滤 NaN / Inf，避免 ground_z 变成 NaN
    finite_mask = np.isfinite(xyz_all).all(axis=1)
    xyz_all = xyz_all[finite_mask]
    print(f"[Grid] 过滤 NaN 后用于栅格化的点数: {xyz_all.shape[0]}")

    if xyz_all.shape[0] == 0:
        print("[Grid] 警告：过滤 NaN 后无点，终止。")
        return

    # (2) 去地面 —— 先用你原来分开脚本的参数（5%, 0.2m）
    nonground_pts, ground_z = remove_ground_by_height(
        xyz_all,
        ground_percentile=args.ground_percentile,
        ground_thresh=args.ground_thresh,
    )
    
    # 如果去地面后点数太少，就直接用全部点
    if nonground_pts.shape[0] < 1000:
        print(f"[Grid] 去地面后点数过少 ({nonground_pts.shape[0]}), "
            f"直接使用全部点投影。")
        xy = xyz_all[:, :2]
    else:
        xy = nonground_pts[:, :2]

    # (3) 投影到 2D 栅格（先用最简单可靠的调用方式）
    grid, origin_x, origin_y, res = points_to_grid(
        xy,
        resolution=args.res,
        padding=1.0,      # 和你原来 pcd_to_2d_map.py 保持一致
        max_radius=1e9,   # 暂时不做半径裁剪，避免截断
        use_percentile_clip=True
    )

    # 输出 PNG + NPY
    grid_to_png(grid, args.out_png)
    np.save(args.out_grid, grid)
    print(f"[Grid] 已保存 numpy 栅格: {args.out_grid}")
    print(f"[Grid] origin_x={origin_x:.3f}, origin_y={origin_y:.3f}, res={res:.3f}")


    # # 3) 生成 2D 栅格
    #     # 3.1 ) 去地面
    # nonground_pts, ground_z = remove_ground_by_height(
    #     pts,
    #     ground_percentile=args.ground_percentile,
    #     ground_thresh=args.ground_thresh,
    # )

    # xy = nonground_pts[:, :2]

    # grid, origin_x, origin_y, res = points_to_grid(
    #     xy,
    #     resolution=args.res,
    #     padding=args.padding,
    #     max_radius=args.max_radius,
    #     use_percentile_clip=not args.no_percentile_clip
    # )

    # # 输出 PNG + NPY
    # grid_to_png(grid, args.out_png)
    # np.save(args.out_grid, grid)
    # print(f"[Grid] 已保存 numpy 栅格: {args.out_grid}")
    # print(f"[Grid] origin_x={origin_x:.3f}, origin_y={origin_y:.3f}, res={res:.3f}")

    # 4) 计算 PNG 左下角的 UTM / 经纬度
    # UTM-local: x = E - E0, y = N - N0
    E_origin = origin_E + origin_x
    N_origin = origin_N + origin_y
    lon_origin, lat_origin = utm_inv.transform(E_origin, N_origin)

    print(f"[UTM] PNG 左下角 UTM: E={E_origin:.3f}, N={N_origin:.3f}")
    print(f"[GPS] PNG 左下角经纬度: lat={lat_origin:.8f}, lon={lon_origin:.8f}")

    # 5) 写 map.yaml
    # yaw 先设为 0（地图未整体旋转）
    origin_yaw = 0.0
    write_map_yaml(
        args.out_yaml,
        args.out_png,
        res,
        origin_x,
        origin_y,
        origin_yaw,
        utm_zone,
        utm_epsg,
        lat_origin,
        lon_origin,
        E_origin,
        N_origin
    )


if __name__ == "__main__":
    main()
