记录这个仓库的作用是什么

get_pc_images****,这三个文件是从bag包里面离线save pcd

build map 构建pcd地图，主要输入离线的pcd 点云，还有imu gps 的csv file , output is pcd map file

```
python build_map_and_2d.py \
  --pcd-dir /home/wudi/slam/get_pc_from_db3/all_topic_lidar \
  --imu-csv /home/wudi/slam/pcd2scan_slam_toolbox/logs/imu.csv \
  --gps-csv /home/wudi/slam/pcd2scan_slam_toolbox/logs/gps.csv \
  --out-map-pcd ./map.pcd \
  --out-png ./map_2d.png \
  --out-grid ./map_grid.npy \
  --out-yaml ./map.yaml \
  --res 0.1
```

ros2 bag play /home/wudi/slam/get_pc_from_db3/slam_bag_bag --loop
