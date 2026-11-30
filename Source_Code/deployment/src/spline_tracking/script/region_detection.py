#!/usr/bin/env python3
import rospy
import rospkg
import os
from typing import List
import numpy as np
import pandas as pd
from visualization_msgs.msg import Marker
import colorsys
from geometry_msgs.msg import Point
import tf
import csv
from std_msgs.msg import Int32
from doggy_msgs.msg import DoggyMove


def point_in_polygon_signed(point: np.ndarray, points: np.ndarray) -> float:
    """
    判断一个2D点是否在一个按顺序围成的2D多边形内，并返回符号距离。
    
    参数:
        point: np.ndarray, 形状 (2,)
        points: np.ndarray, 形状 (N, 2)，按顺序围成闭合多边形（首尾不必相同）
    返回:
        signed_distance: float
            < 0 表示点在多边形内
            = 0 表示点在边界上
            > 0 表示点在多边形外
    """
    if points.shape[1] != 2 or point.shape != (2,):
        raise ValueError("points 必须是 (N,2)，point 必须是 (2,)")

    # 闭合多边形（若首尾不同）
    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])

    # 1️⃣ 计算点是否在多边形内部（射线法）
    x, y = point
    inside = False
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        # 判断是否跨越水平射线
        if (y1 > y) != (y2 > y):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_intersect:
                inside = not inside

    # 2️⃣ 计算点到多边形各边的最小距离
    min_dist = np.inf
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        # 投影法计算点到线段距离
        ab = b - a
        t = np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0.0, 1.0)
        proj = a + t * ab
        dist = np.linalg.norm(point - proj)
        min_dist = min(min_dist, dist)

    # 3️⃣ 内部为负，外部为正
    signed_distance = -min_dist if inside else min_dist
    return signed_distance

def load_points_from_csv(filename: str) -> List[np.ndarray]:
    """
    从 CSV 文件中读取数据，并将其恢复为 List[np.ndarray] (形状为 (N, 2))。

    CSV 格式要求：
    - 每对相邻的列 (X_i, Y_i) 存储一个原始的 np.ndarray。
    - 缺失值必须用 NaN 填充。

    Args:
        filename (str): 要读取的 CSV 文件名。

    Returns:
        List[np.ndarray]: 恢复后的 NumPy 数组列表。
    """
    try:
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path("spline_tracking")
    except rospkg.ResourceNotFound:
        # 如果不是在 ROS 环境中运行，使用当前目录作为保存目录
        print("警告: 无法找到 'spline_tracking' ROS 包，使用当前工作目录加载文件。")
        pkg_path = os.getcwd()
        
    save_dir = os.path.join(pkg_path, "region/points")
    load_path = os.path.join(save_dir, filename + ".csv")

    if not os.path.exists(load_path):
        print(f"错误: 文件未找到: {load_path}")
        return []

    # 1. 使用 pandas 读取 CSV 文件
    # header=0 默认读取第一行作为列名
    # na_values='NaN' 确保文件中的 'NaN' 字符串被正确识别为 NumPy 的 np.nan
    try:
        df = pd.read_csv(load_path, header=0, na_values='NaN')
    except pd.errors.EmptyDataError:
        print(f"警告: CSV 文件 {load_path} 为空，返回空列表。")
        return []

    points_list = []
    
    # 2. 识别 X 和 Y 列并重组数据
    # 假设列名格式为 X_i, Y_i, X_{i+1}, Y_{i+1}, ...
    i = 0
    while True:
        x_col = f'X_{i}'
        y_col = f'Y_{i}'
        
        # 检查 X_i 和 Y_i 列是否存在
        if x_col in df.columns and y_col in df.columns:
            # 提取 X 和 Y 坐标序列
            x_data = df[x_col].values
            y_data = df[y_col].values
            
            # 3. 清理 NaN 值并重建 (N, 2) 数组
            
            # 使用 np.isnan 识别 NaN 值，并用逻辑非 (~) 筛选出非 NaN 的行
            # 由于 NaN 应该总是成对出现，我们只需要检查其中一列（例如 X_i）
            valid_mask = ~np.isnan(x_data)
            
            if np.any(valid_mask):
                # 筛选出有效数据
                valid_x = x_data[valid_mask]
                valid_y = y_data[valid_mask]
                
                # 将 X 和 Y 堆叠成 (N, 2) 数组
                point_array = np.vstack((valid_x, valid_y)).T
                points_list.append(point_array)
            else:
                # 即使列存在但所有数据都是 NaN，也跳过，不添加空数组
                pass 
                
            i += 1
        else:
            # 如果找不到下一对 X_i, Y_i 列，则停止循环
            break

    print(f"成功从 {load_path} 中读取了 {len(points_list)} 组点数据。")
    return points_list


def load_model_settings(filename: str):
    try:
        rospack = rospkg.RosPack()
        pkg_path = rospack.get_path("spline_tracking")
    except rospkg.ResourceNotFound:
        print("警告: 无法找到 'spline_tracking' ROS 包，使用当前工作目录加载文件。")
        pkg_path = os.getcwd()
        
    save_dir = os.path.join(pkg_path, "region/model_settings")
    load_path = os.path.join(save_dir, filename + ".csv")

    if not os.path.exists(load_path):
        print(f"错误: 文件未找到: {load_path}")
        return np.empty((0, 2), dtype=int)

    try:
        data_list = []
        with open(load_path, 'r', newline='') as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                if len(row) >= 2:  # 确保至少有两列
                    try:
                        numbers = [int(row[0]), int(row[1])]
                        data_list.append(numbers)
                    except ValueError:
                        print(f"警告：跳过非数字项: {row}")
                else:
                    print(f"警告：行列数不足，跳过: {row}")

        data_array = np.array(data_list, dtype=int)
        print("loaded model setting: ", data_array)
        return data_array

    except Exception as e:
        print(f"发生错误: {e}")
        return np.empty((0, 2), dtype=int)

    
    
    
    
class RegionDetection:
    def __init__(self, file_name):
        self.region_points = load_points_from_csv(file_name)
        self.model_settings = load_model_settings(file_name)
        if not self.region_points:
            raise ValueError("No terrain regions were loaded")
        assert len(self.region_points) == len(self.model_settings), \
    f"长度不匹配错误！region_points 长度为 {len(self.region_points)}，但 model_settings 长度为 {len(self.model_settings)}。"
        self.pos = None
        self.map_frame = rospy.get_param("~map_frame", "map")
        self.base_frame = rospy.get_param("~base_frame", "base")
        self.tf_timeout = float(rospy.get_param("~tf_timeout", 0.5))
        if self.tf_timeout <= 0:
            raise ValueError("tf_timeout must be positive")
        self.region_dist = [100 for i in range(len(self.region_points))]
        self.region_bool = [False for i in range(len(self.region_points))]
        self.region_pub = rospy.Publisher("region", Marker, queue_size=10)
        self.rl_mode_pub = rospy.Publisher('rl_model', Int32, queue_size=10)
        self.track_dir_pub = rospy.Publisher('track_dir', Int32, queue_size=10)
        self.tflistener = tf.TransformListener()
        self.min_index = 0
        self.doggy_move = DoggyMove()
        self.doggy_cmd_sub = rospy.Subscriber('/doggy_cmd', DoggyMove, self.doggy_callback)
    
    def doggy_callback(self, msg:DoggyMove):
        self.doggy_move = msg
        
    def publish_polygons(self, polygons: List[np.ndarray], frame_id: str = "map", spacing: float = 0.05):
        """
        发布多个多边形，用点显示顶点，并在顶点之间插入点形成虚线。
        
        参数:
            polygons: [np.ndarray(N,2), np.ndarray(M,2), ...]
            frame_id: 坐标系
            spacing: 虚线点之间的距离 (米)
        """

        assert isinstance(polygons, (list, tuple)), "polygons 必须是包含多个 numpy 数组的列表"
        if len(polygons) == 0:
            rospy.logwarn("polygons 列表为空，未发布任何 marker。")
            return

        num_polygons = len(polygons)
        colors = [colorsys.hsv_to_rgb(i / num_polygons, 0.8, 1.0) for i in range(num_polygons)]

        for idx, points in enumerate(polygons):
            assert points.ndim == 2 and points.shape[1] == 2, f"第 {idx} 个 points 必须是形状为 (N,2) 的 numpy 数组"

            marker = Marker()
            marker.header.frame_id = frame_id
            marker.header.stamp = rospy.Time.now()
            marker.ns = "polygon"
            marker.id = idx
            marker.type = Marker.POINTS
            marker.action = Marker.ADD
            marker.scale.x = 0.03  # 点大小
            marker.scale.y = 0.03
            if idx == self.min_index:
                marker.scale.x = 0.08  # 点大小
                marker.scale.y = 0.08


            r, g, b = colors[idx]
            marker.color.r = r
            marker.color.g = g
            marker.color.b = b
            marker.color.a = 1.0

            N = points.shape[0]
            for i in range(N):
                p1 = points[i]
                p2 = points[(i + 1) % N]  # 闭合到第一个顶点

                # 添加顶点
                marker.points.append(Point(x=float(p1[0]), y=float(p1[1]), z=0.0))

                # 生成虚线点
                vec = p2 - p1
                dist = np.linalg.norm(vec)
                if dist < 1e-6:
                    continue
                num_steps = int(dist / spacing)
                if num_steps > 1:
                    for s in range(1, num_steps):
                        inter = p1 + vec * (s / num_steps)
                        marker.points.append(Point(x=float(inter[0]), y=float(inter[1]), z=0.0))
            self.region_pub.publish(marker)
            
    def update_tf(self):
        try:
            stamp = self.tflistener.getLatestCommonTime(self.map_frame, self.base_frame)
            if (rospy.Time.now() - stamp).to_sec() > self.tf_timeout:
                raise ValueError("localization TF is older than tf_timeout")
            (trans, rot) = self.tflistener.lookupTransform(self.map_frame, self.base_frame, stamp)
            self.pos = np.array([trans[0],trans[1]])
            # print(self.pos)
        except Exception as e:
            # Do not continue selecting a policy from the previous location.
            self.pos = None
            rospy.logwarn_throttle(5.0, "Region selection paused: %s" % e)
    
    def update_rl_mode(self):
        min_value = min(self.region_dist)
        self.min_index = self.region_dist.index(min_value)
        # if(min_value > 0):
        #     print("region detection: not in any region!!")
        
        rl_mode = self.model_settings[:,0][self.min_index]
        
        # print("region detection: in region ", min_index, ", using model ", rl_mode)
        rl_mode_msg = Int32()
        rl_mode_msg.data = rl_mode  + 1  # 将计数器的值赋给消息的data字段
        self.rl_mode_pub.publish(rl_mode_msg)
        
        track_dir = 0 # forward
        if min_value < 0:
            track_dir = self.model_settings[:,1][self.min_index]
        
        track_dir_msg = Int32()
        track_dir_msg.data = track_dir  # 将计数器的值赋给消息的data字段
        self.track_dir_pub.publish(track_dir_msg)
        

    def spin_once(self):
        self.update_tf()
        self.publish_polygons(self.region_points, frame_id=self.map_frame)
        if self.pos is None or self.doggy_move.ctrl_mode != DoggyMove.CTRL_MODE_AUTO:
            return
        self.region_detect()
        self.update_rl_mode()
        
    
    def region_detect(self):
        if self.pos is None:
            return
        self.region_dist = [point_in_polygon_signed(self.pos, self.region_points[i]) for i in range(len(self.region_points))]
        self.region_bool = [self.region_dist[i] < 0 for i in range(len(self.region_points))]
        # print(self.region_bool)

if __name__ == '__main__':
    rospy.init_node('region_detection', anonymous=True)
    region_points = rospy.get_param("region_points")
    # region_points = "test"
    rd = RegionDetection(region_points)
    
    
    rate = rospy.Rate(20)
    while not rospy.is_shutdown():
        rd.spin_once()
        rate.sleep()
