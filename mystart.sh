
# g构建map和2D栅格地图
python build_map_and_2d.py \
  --pcd-dir /home/wudi/slam/get_pc_from_db3/all_topic_lidar \
  --imu-csv /home/wudi/slam/Box_AD/Box_AD/logs/imu.csv \
  --gps-csv /home/wudi/slam/Box_AD/Box_AD/logs/gps.csv \
  --out-map-pcd ./shiyanzhongxin_wd.pcd \
  --out-png ./shiyanzhongxin_wd_2d.png \
  --out-grid ./shiyanzhongxin_wd_grid.npy \
  --out-yaml ./shiyanzhongxin_wd.yaml \
  --res 0.1

# ros2 bag play  /media/wudi/f/wudi/slam_bag_bag/lidar_bag/meiyuan_bag_3


# ros2 bag play /home/wudi/slam/get_pc_from_db3/slam_bag_bag_1112 --loop
# ros2 bag play /media/wudi/f/wudi/slam_bag_bag/lidar_bag/meiyuan_bag_3
# python draw_utm_traj_on_map.py \
#   --map-yaml ./map.yaml \
#   --traj-csv ./processed_shiyanzhongxin_0327_with_yaw_ck.csv \
#   --out-img ./map_with_traj.png
