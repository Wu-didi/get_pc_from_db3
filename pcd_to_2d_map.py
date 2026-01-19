#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pcd_to_2d_map.py

用途：
- 针对 SLAM 后生成的全局点云地图（.pcd）
- 去掉地面点，只保留障碍物/结构物点
- 将剩余点云压缩为二维栅格，并输出：
  - PNG 图 (白色 = 占用)
  - Numpy 栅格 (0 = 空闲, 100 = 占用)

依赖：
  pip install open3d numpy opencv-python
"""

import os
import math
import argparse

import numpy as np
import open3d as o3d
import cv2


def load_pcd(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    pc = o3d.io.read_point_cloud(path)
    if pc.is_empty():
        raise RuntimeError("点云为空")
    pts = np.asarray(pc.points)  # (N, 3)
    # 过滤 NaN / Inf
    finite_mask = np.isfinite(pts).all(axis=1)
    pts = pts[finite_mask]
    return pts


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


def points_to_grid(
    pts_xy: np.ndarray,
    resolution: float = 0.1,
    padding: float = 1.0,
    max_radius: float = 200.0,
    use_percentile_clip: bool = True,
):
    """
    将 (N,2) xy 点投到 2D 栅格

    - 先过滤 NaN/Inf
    - 再按 max_radius 限制在半径范围内（单位: 米）
    - 可选：按百分位裁掉离群点，避免少数极端值把范围撑爆

    返回：
      grid: (H, W) int8, 0=free, 100=occupied
      origin_x, origin_y, resolution
    """
    if pts_xy.shape[0] == 0:
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution

    # 1) 去掉 NaN / Inf
    valid = np.isfinite(pts_xy).all(axis=1)
    pts_xy = pts_xy[valid]
    if pts_xy.shape[0] == 0:
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution

    xs = pts_xy[:, 0]
    ys = pts_xy[:, 1]

    # 2) 先看一下原始范围（debug）
    raw_xmin, raw_xmax = xs.min(), xs.max()
    raw_ymin, raw_ymax = ys.min(), ys.max()
    print(f"[DEBUG] 原始坐标范围 x:[{raw_xmin:.3e}, {raw_xmax:.3e}], "
          f"y:[{raw_ymin:.3e}, {raw_ymax:.3e}]")

    # 3) 用半径限制一个最大范围（例如 200m 以内）
    r = np.sqrt(xs * xs + ys * ys)
    radius_mask = r <= max_radius
    if not np.any(radius_mask):
        print("[WARN] 按 max_radius 限制后没有点，放宽范围或检查数据")
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, 0.0, 0.0, resolution

    xs = xs[radius_mask]
    ys = ys[radius_mask]

    # 4) 可选：按百分位裁掉残余离群点（比如 1%~99%）
    if use_percentile_clip:
        x1, x99 = np.percentile(xs, [1, 99])
        y1, y99 = np.percentile(ys, [1, 99])
        clip_mask = (xs >= x1) & (xs <= x99) & (ys >= y1) & (ys <= y99)
        xs = xs[clip_mask]
        ys = ys[clip_mask]

    # 5) 根据处理后的坐标确定最终栅格范围
    xmin = xs.min() - padding
    xmax = xs.max() + padding
    ymin = ys.min() - padding
    ymax = ys.max() + padding

    width = int(math.ceil((xmax - xmin) / resolution))
    height = int(math.ceil((ymax - ymin) / resolution))

    print(f"栅格范围(裁剪后) x:[{xmin:.2f}, {xmax:.2f}], y:[{ymin:.2f}, {ymax:.2f}]")
    print(f"栅格大小: width={width}, height={height}, res={resolution} m")

    # 再做一层安全检查，防止不小心又爆内存
    max_dim = 20000  # 你可以根据内存再调大一点
    if width <= 0 or height <= 0:
        print("[WARN] 栅格宽或高 <= 0，返回空栅格")
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, xmin, ymin, resolution
    if width > max_dim or height > max_dim:
        print(f"[WARN] 栅格尺寸过大 (width={width}, height={height})，"
              f"超过 max_dim={max_dim}，请减小 max_radius 或提高 resolution")
        # 这里先直接返回一个空栅格，避免 OOM
        grid = np.zeros((1, 1), dtype=np.int8)
        return grid, xmin, ymin, resolution

    grid = np.zeros((height, width), dtype=np.int8)  # 全部 free=0

    cols = ((xs - xmin) / resolution).astype(np.int32)
    rows = ((ys - ymin) / resolution).astype(np.int32)

    # 限制到有效范围
    mask = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
    cols = cols[mask]
    rows = rows[mask]

    # 注意：图像坐标原点在左上角，这里做一个 y 翻转，方便直接 imwrite
    rows_img = (height - 1) - rows

    grid[rows_img, cols] = 100  # 100 = occupied

    return grid, xmin, ymin, resolution


def grid_to_png(grid: np.ndarray, out_png: str):
    """
    OccupancyGrid -> PNG 图像
      0   (free)     -> 白色 (255)
      100 (occupied) -> 黑色 (0)
    """
    img = np.full(grid.shape, 255, dtype=np.uint8)  # 默认为 free=白色
    img[grid == 100] = 0                            # 占用=黑色

    cv2.imwrite(out_png, img)
    print(f"保存 2D 栅格图到: {out_png}")


def main():
    parser = argparse.ArgumentParser("PCD -> 2D grid map")
    parser.add_argument(
        "--pcd",
        default='/home/wudi/slam/fast-lio-ros2/test.pcd',
        help="SLAM 后的全局地图 .pcd 文件路径",
    )
    parser.add_argument(
        "--out-png",
        default="map_2d.png",
        help="输出 2D 图片路径 (png)",
    )
    parser.add_argument(
        "--out-grid",
        default="map_grid.npy",
        help="输出栅格 numpy 文件路径",
    )
    parser.add_argument(
        "--res",
        type=float,
        default=0.1,
        help="栅格分辨率 (米/格)，默认 0.1 m",
    )
    parser.add_argument(
        "--ground-percentile",
        type=float,
        default=15.0,
        help="用于估计地面高度的 z 分位数 (默认 5%%)",
    )
    parser.add_argument(
        "--ground-thresh",
        type=float,
        default=0.9,
        help="高于地面多少米认为是障碍 (默认 0.2 m)",
    )
    args = parser.parse_args()

    # 1) 读取点云
    pts = load_pcd(args.pcd)

    # 2) 去地面
    nonground_pts, ground_z = remove_ground_by_height(
        pts,
        ground_percentile=args.ground_percentile,
        ground_thresh=args.ground_thresh,
    )

    # 3) 投影到 2D 栅格
    xy = nonground_pts[:, :2]
    grid, origin_x, origin_y, res = points_to_grid(
        xy,
        resolution=args.res,
        padding=1.0,
    )

    # 4) 保存 PNG
    grid_to_png(grid, args.out_png)

    # 5) 保存栅格数组（方便后续再处理/加载）
    np.save(args.out_grid, grid)
    print(f"保存栅格 numpy 到: {args.out_grid}")
    print(f"origin_x={origin_x:.3f}, origin_y={origin_y:.3f}, resolution={res:.3f}")


if __name__ == "__main__":
    main()
