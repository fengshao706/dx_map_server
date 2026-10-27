# ESDF 距离场（欧氏符号距离场）
# distance 为行主序，索引 = y * width + x，与 OccupancyGrid / costmap_2d / rviz 的读法一致
# 每格的值为该格中心到最近障碍的欧氏距离，单位米
# 未初始化、无障碍物、以及超过 max_distance 的格子统一饱和为 max_distance

std_msgs/Header header

float32 resolution # 米/格
float32 origin_x # 栅格 (0,0) 角在 map 系中的 x
float32 origin_y # 栅格 (0,0) 角在 map 系中的 y
uint32 width
uint32 height
float32 max_distance # 距离饱和值，单位米
float32[] distance # 长度 = width * height
