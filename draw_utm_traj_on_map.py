#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
在 2D 栅格地图 (map_2d.png) 上绘制 UTM 轨迹 (cx, cy).

依赖:
    pip install opencv-python pyyaml pandas numpy

使用示例:
    python draw_utm_traj_on_map.py \
        --map-yaml ./map.yaml \
        --traj-csv ./processed_shiyanzhongxin_0327_with_yaw_ck.csv \
        --out-img ./map_with_traj.png
"""

import os
import re
import argparse

import cv2
import yaml
import numpy as np
import pandas as pd


def load_map_info(map_yaml_path):
    """
    从 map.yaml 中读取:
        - image: 地图 PNG 文件名
        - resolution: 栅格分辨率 (m/像素)
        - origin: [origin_x, origin_y, origin_yaw]  (可用于调试)
    并从注释 "# PNG origin UTM: E=..., N=..." 中解析 PNG 左下角对应的 UTM 坐标
    """
    with open(map_yaml_path, "r") as f:
        text = f.read()

    data = yaml.safe_load(text)
    image_name = data["image"]
    resolution = float(data["resolution"])
    origin_x, origin_y, origin_yaw = data["origin"]

    E_png = None
    N_png = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# PNG origin UTM"):
            # 形如 "# PNG origin UTM: E=671847.961, N=3529971.503"
            m = re.search(r"E\s*=\s*([0-9.+\-eE]+).*N\s*=\s*([0-9.+\-eE]+)", line)
            if m:
                E_png = float(m.group(1))
                N_png = float(m.group(2))
                break

    if E_png is None or N_png is None:
        raise RuntimeError(
            "在 map.yaml 中未找到 '# PNG origin UTM: E=..., N=...' 注释，无法从 UTM 转像素。"
        )

    return image_name, resolution, origin_x, origin_y, origin_yaw, E_png, N_png


def utm_to_pixel(E, N, E_png, N_png, res, img_h, img_w):
    """
    正确的 UTM 绝对坐标 (E, N) -> 地图图像像素 (u, v)

    已知:
        - PNG 左下角 UTM 坐标为 (E_png, N_png)
        - 分辨率 res (m/px)
        - 图像尺寸 (img_w, img_h), v=0 在顶部

    对应关系:
        col = (E - E_png) / res
        row = (N - N_png) / res
        u = col
        v = (img_h - 1) - row
    """
    col = (E - E_png) / res
    row = (N - N_png) / res

    u = col
    v = (img_h - 1) - row

    return u, v


def draw_trajectory_on_map(map_yaml_path, traj_csv_path, out_img_path,
                           cx_col="cx", cy_col="cy"):
    # 1) 读取 map.yaml 信息
    (image_name,
     res,
     origin_x, origin_y, origin_yaw,
     E_png, N_png) = load_map_info(map_yaml_path)

    map_dir = os.path.dirname(map_yaml_path)
    map_img_path = os.path.join(map_dir, image_name)

    # 2) 读取地图 PNG
    img = cv2.imread(map_img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取地图图像: {map_img_path}")
    img_h, img_w = img.shape[:2]
    print(f"[Map] image={map_img_path}, size=({img_w}x{img_h}), res={res} m/px")
    print(f"[Map] origin (map frame) = ({origin_x:.3f}, {origin_y:.3f}), yaw={origin_yaw:.3f}")
    print(f"[Map] PNG origin UTM = ({E_png:.3f}, {N_png:.3f})")

    # 3) 读取轨迹 CSV (假设有 cx, cy 列为 UTM E, N)
    df = pd.read_csv(traj_csv_path)
    if cx_col not in df.columns or cy_col not in df.columns:
        raise KeyError(
            f"轨迹文件中找不到列 '{cx_col}' 或 '{cy_col}'，实际列为: {list(df.columns)}"
        )

    Es = df[cx_col].to_numpy(dtype=float)
    Ns = df[cy_col].to_numpy(dtype=float)

    # 4) UTM -> 像素坐标
    us = []
    vs = []
    for E, N in zip(Es, Ns):
        u, v = utm_to_pixel(E, N, E_png, N_png, res, img_h, img_w)
        us.append(u)
        vs.append(v)

    pts = np.stack([us, vs], axis=1)

    # 过滤掉图像范围外的点，避免越界
    mask = (
        (pts[:, 0] >= 0) & (pts[:, 0] < img_w) &
        (pts[:, 1] >= 0) & (pts[:, 1] < img_h)
    )
    pts_in = pts[mask]
    print(f"[Traj] 原始轨迹点数: {len(pts)}, 投影到图像范围内的点数: {len(pts_in)}")

    if len(pts_in) >= 2:
        # OpenCV 需要 int32
        pts_int = pts_in.astype(np.int32).reshape(-1, 1, 2)

        # 画轨迹折线（红色，线宽 2）
        cv2.polylines(img, [pts_int], isClosed=False, color=(0, 0, 255), thickness=2)

        # 标记起点 / 终点
        start = tuple(pts_int[0, 0])
        end = tuple(pts_int[-1, 0])
        cv2.circle(img, start, 4, (0, 255, 0), thickness=-1)  # 起点: 绿点
        cv2.circle(img, end, 4, (255, 0, 0), thickness=-1)    # 终点: 蓝点

        print(f"[Traj] 起点像素: {start}, 终点像素: {end}")
    else:
        print("[Traj] 有效轨迹点不足 2 个，无法绘制折线。")

    # 5) 保存结果图
    cv2.imwrite(out_img_path, img)
    print(f"[Out] 已保存轨迹叠加图: {out_img_path}")


def main():
    parser = argparse.ArgumentParser("在 2D 地图 PNG 上绘制 UTM 轨迹")
    parser.add_argument("--map-yaml", type=str, default="./map.yaml",
                        help="map.yaml 路径")
    parser.add_argument("--traj-csv", type=str,
                        default="./processed_shiyanzhongxin_0327_with_yaw_ck.csv",
                        help="含 UTM 轨迹的 CSV 文件路径")
    parser.add_argument("--out-img", type=str, default="./map_with_traj.png",
                        help="输出带轨迹的地图 PNG")
    parser.add_argument("--cx-col", type=str, default="cx",
                        help="CSV 中 UTM Easting 列名")
    parser.add_argument("--cy-col", type=str, default="cy",
                        help="CSV 中 UTM Northing 列名")
    args = parser.parse_args()

    draw_trajectory_on_map(
        map_yaml_path=args.map_yaml,
        traj_csv_path=args.traj_csv,
        out_img_path=args.out_img,
        cx_col=args.cx_col,
        cy_col=args.cy_col
    )


if __name__ == "__main__":
    main()
