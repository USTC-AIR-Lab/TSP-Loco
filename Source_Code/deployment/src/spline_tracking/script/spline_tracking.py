#!/usr/bin/env python3
import rospy
from scipy import interpolate
import numpy as np
from visualization_msgs.msg import Marker
import os
import rospkg
from geometry_msgs.msg import Point, Twist
import tf
from nav_msgs.msg import Odometry
from pid_controller import PIDController
from std_msgs.msg import Bool, Int32, String
from doggy_msgs.msg import DoggyMove

def world_to_robot(lin_vel_w: np.ndarray, yaw: float) -> np.ndarray:
    """
    将世界坐标系下的二维速度向量转换到机器人坐标系
    
    Args:
        lin_vel_w (np.ndarray): shape (2,), 世界坐标系下的速度向量 [vx, vy]
        yaw (float): 机器人朝向角 (弧度)
    
    Returns:
        np.ndarray: shape (2,), 机器人坐标系下的速度向量
    """
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[ c,  s],
                  [-s,  c]])
    return R @ lin_vel_w

def robot_to_world(lin_vel: np.ndarray, yaw: float) -> np.ndarray:
    """
    将世界坐标系下的二维速度向量转换到机器人坐标系
    
    Args:
        lin_vel_w (np.ndarray): shape (2,), 世界坐标系下的速度向量 [vx, vy]
        yaw (float): 机器人朝向角 (弧度)
    
    Returns:
        np.ndarray: shape (2,), 机器人坐标系下的速度向量
    """
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[ c,  s],
                  [-s,  c]])
    return R.transpose() @ lin_vel

def angle_diff(yaw1: float, yaw2: float) -> float:
    """
    计算两个yaw角度的差值，并限制在[-pi, pi]范围内

    Args:
        yaw1 (float): 第一个角度（弧度）
        yaw2 (float): 第二个角度（弧度）

    Returns:
        float: 差值 (yaw2 - yaw1)，范围 [-pi, pi]
    """
    diff = yaw1 - yaw2 
    # 使用 atan2 保证结果落在 [-pi, pi]
    return np.arctan2(np.sin(diff), np.cos(diff))


def read_csv_to_numpy(filename):
    """
    从指定的CSV文件中读取数据，并返回一个二维的NumPy数组。
    
    参数:
    filename (str): CSV文件的完整路径。
    
    返回:
    numpy.ndarray: 包含CSV数据的二维NumPy数组。
                   如果文件不存在或读取失败，则返回 None。
    """
    # 检查文件路径是否存在
    rospack = rospkg.RosPack()
    pkg_path = rospack.get_path("spline_tracking")

    save_dir = os.path.join(pkg_path, "way_points")

    file_path = os.path.join(save_dir, filename + ".csv")
    if not os.path.exists(file_path):
        print(f"not found '{file_path}'")
        return None

    try:
        # 使用 np.genfromtxt 读取文件
        # delimiter=',' 指定了列与列之间使用逗号分隔
        # dtype=float 指定了数据类型为浮点数
        data_array = np.genfromtxt(file_path, delimiter=',', dtype=float)
        
        print(f"read '{file_path}' size: {data_array.shape}")
        return data_array

    except Exception as e:
        print(f"读取文件时发生错误：{e}")
        return None

def bspline_interpolate(points: np.ndarray, num_points: int = 400, smooth: float = 0.0, degree: int = 2):
        """
        根据二维点列生成 B 样条插值点

        Args:
            points (np.ndarray): 输入点，形状 (N,2)
            num_points (int): 输出插值点数量
            smooth (float): 平滑参数 0 表示严格过点
            degree (int): B 样条阶数，常用 1,2,3

        Returns:
            np.ndarray: 插值后的点，形状 (num_points, 2)
        """
        if points.shape[0] < degree + 1:
            return points
        x = points[:, 0]
        y = points[:, 1]

        # 计算 B 样条参数
        tck, u = interpolate.splprep([x, y], s=smooth, k=degree)

        # 均匀采样
        u_new = np.linspace(0, 1, num_points)
        x_new, y_new = interpolate.splev(u_new, tck)

        return np.vstack((x_new, y_new)).T

def find_closest_point_row(points: np.ndarray, target_point: np.ndarray) -> int:
    """
    在一个二维点集中找到距离目标点最近的点的行索引。

    参数:
    points (np.ndarray): 一个二维 NumPy 数组，形状为 (n, 2)，其中 n 是点的数量。
    target_point (np.ndarray): 一个包含两个元素的 NumPy 数组，形状为 (2,)，表示目标点的 (x, y) 坐标。

    返回:
    int: 距离目标点最近的点的行索引（从0开始）。
    """
    # 1. 计算所有点与目标点之间的欧几里得距离
    # NumPy 的广播功能会自动将 target_point 扩展，与 points 数组的每一行相减
    distances = np.linalg.norm(points - target_point, axis=1)

    # 2. 找到距离数组中最小值的索引
    closest_point_index = np.argmin(distances)

    return closest_point_index


def tangent_unit_vector(points: np.ndarray, index: int, degree: int = 1) -> np.ndarray:
    """
    Compute the tangent unit vector at a given point in a 2D point sequence,
    using multiple neighbors for smoothing.

    Args:
        points (np.ndarray): shape (N, 2), sequence of 2D points
        index (int): index of the current point
        degree (int): number of neighbor points to use on each side, default = 1

    Returns:
        np.ndarray: shape (2,), tangent unit vector at the given point
    """
    n = len(points)
    if not (0 <= index < n):
        raise IndexError("Index out of range.")
    if degree < 1:
        raise ValueError("Degree must be >= 1.")

    # Left neighbors
    left_indices = [i for i in range(max(0, index - degree), index)]
    # Right neighbors
    right_indices = [i for i in range(index + 1, min(n, index + degree + 1))]
    
    if not left_indices or not right_indices:
        # Fall back to one-sided difference if one side has no neighbors
        if index == 0:
            tangent = points[min(n - 1, index + degree)] - points[index]
        else:
            tangent = points[index] - points[max(0, index - degree)]
    else:
        left_mean = np.mean(points[left_indices], axis=0)
        right_mean = np.mean(points[right_indices], axis=0)
        tangent = right_mean - left_mean

    norm = np.linalg.norm(tangent)
    if norm == 0:
        raise ValueError("Degenerate tangent: neighboring points are identical or symmetric.")

    return tangent / norm

class SplineTracking:
    def __init__(self, file_name, max_vel, max_yaw_rate, yaw_kp, position_kp, alpha, beta, tracking_type=2):
        self.track = read_csv_to_numpy(file_name)
        if self.track is None or self.track.ndim != 2 or self.track.shape[1] != 2 or len(self.track) < 2:
            raise ValueError("The waypoint CSV must contain at least two (x,y) rows")
        self.tracking_type = tracking_type
        # 0 one-way forward
        # 1 one-way backward
        # 2 loop forward
        # 3 loop forward
        self.repeat = False
        if self.tracking_type == 1 or self.tracking_type == 3 or self.tracking_type == 5:
            self.track = self.track[::-1]
            print("reverse tracking!")
        if self.tracking_type == 0 or self.tracking_type == 2 or self.tracking_type == 4 or self.tracking_type == 5:
            self.repeat = True
        
        self.trackpub = rospy.Publisher("track_spline", Marker, queue_size=10)
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        # Optional integration behavior for a one-shot simulation route.
        self.stop_at_end = bool(rospy.get_param("~stop_at_end", False))
        self.stuck_recovery_enabled = bool(rospy.get_param("~stuck_recovery_enabled", True))
        self.route_complete = False
        self.route_complete_pub = rospy.Publisher("~route_complete", Bool, queue_size=1, latch=True)
        self.route_complete_pub.publish(Bool(data=False))
        self.track_dir_sub = rospy.Subscriber('/track_dir', Int32, self.track_dir_callback)
        self.tflistener = tf.TransformListener()
        self.map_frame = rospy.get_param("~map_frame", "map")
        self.base_frame = rospy.get_param("~base_frame", "base")
        self.tf_timeout = float(rospy.get_param("~tf_timeout", 0.5))
        if self.tf_timeout <= 0:
            raise ValueError("tf_timeout must be positive")
        self.pos = None
        self.set_vel = np.zeros(3)
        self.cmd = np.zeros(3)
        self.max_yaw_rate = max_yaw_rate
        self.yaw_kp = yaw_kp
        self.position_kp = position_kp
        self.alpha = alpha
        self.beta = beta
        self.arrived_checkpoint = 0
        self.arrive_threshold = 0.2
        self.odom_sub = rospy.Subscriber("/odom", Odometry, self.odom_callback)
        self.v_body = np.zeros(3)  # [vx_body, vy_body, yaw_rate]
        self.pos_last = None
        self.dt = 0.02
        self.filtered_k = 0.9
        self.track_dir = 0 # forward
        self.stuck_threshold_v_norm = 0.2
        self.stuck_threshold_value = 5
        self.stuck_count = 0
        self.stuck_value = 0
        param_namespace = "/pid_controller"
        self.end_reach_thres = 0.1
        self.backward_repeating = self.tracking_type == 1 or self.tracking_type == 3
        self.doggy_move = DoggyMove()
        self.doggy_cmd_sub = rospy.Subscriber('/doggy_cmd', DoggyMove, self.doggy_callback)
        if rospy.has_param(param_namespace):
            try:
                # 读取整个字典。如果参数不存在，rospy.get_param 会抛出 KeyError。
                params = rospy.get_param(param_namespace)
                
                rospy.loginfo(f"read: {param_namespace}")
                
                # --- 2. 解析参数 ---
                # 直接通过字典键值访问参数
                
                # 运动学参数
                self.max_vel_x = params.get('max_vel_x')
                self.max_vel_y = params.get('max_vel_y')
                max_yaw_rate = params.get('max_yaw_rate')
                
                # 跟踪/控制器一般参数
                yaw_kp = params.get('yaw_kp')
                position_kp = params.get('position_kp')
                alpha = params.get('alpha')
                beta = params.get('beta')
                
                # X 轴 PID 参数 (注意：这里直接从字典中获取)
                cmd_kp_x = params.get('cmd_kp_x')
                cmd_ki_x = params.get('cmd_ki_x')
                cmd_imax_x = params.get('cmd_imax_x')
                cmd_kd_x = params.get('cmd_kd_x')
                
                # Y 轴 PID 参数
                cmd_kp_y = params.get('cmd_kp_y')
                cmd_ki_y = params.get('cmd_ki_y')
                cmd_imax_y = params.get('cmd_imax_y')
                cmd_kd_y = params.get('cmd_kd_y')
                
                # 偏航 PID 参数
                cmd_kp_yaw = params.get('cmd_kp_yaw')
                cmd_ki_yaw = params.get('cmd_ki_yaw')
                cmd_imax_yaw = params.get('cmd_imax_yaw')
                cmd_kd_yaw = params.get('cmd_kd_yaw')
                
                
                # --- 3. 打印和使用参数 ---
                rospy.loginfo("--- spline_tracking param ---")
                rospy.loginfo(f"X PID Kp: {cmd_kp_x}, Ki: {cmd_ki_x}, Imax: {cmd_imax_x}")
                rospy.loginfo(f"Y PID Kp: {cmd_kp_y}, Ki: {cmd_ki_y}, Imax: {cmd_imax_y}")
                rospy.loginfo(f"yaw PID Kp: {cmd_kp_yaw}, Ki: {cmd_ki_yaw}, Imax: {cmd_imax_yaw}")
                rospy.loginfo(f"info:\n{params}")
            except KeyError as e:
                rospy.logerr(f"read errer: key {e} not exist")
        else:
            raise ValueError(f"Missing required parameter namespace {param_namespace}")
        self.pid_vel_x = PIDController(cmd_kp_x, cmd_ki_x,cmd_kd_x,0,cmd_imax_x)
        self.pid_vel_y = PIDController(cmd_kp_y, cmd_ki_y,cmd_kd_y,0,cmd_imax_y)
        self.pid_vel_yaw = PIDController(cmd_kp_yaw, cmd_ki_yaw,cmd_kd_yaw,0,cmd_imax_yaw)
        # Optional simulation-demo speeds; absent parameters preserve the old limits.
        self.base_reference_speed = self.max_vel_x
        self.base_command_limit = float(rospy.get_param("~longitudinal_command_limit", self.max_vel_x * 2))
        self.c_end_slow = rospy.get_param("~c_end_slow", {})
        self.c_end_slow_enabled = bool(self.c_end_slow.get("enabled", False))
        self.c_speed_active = False
        self.last_c_speed_active = False
        if not np.isfinite(self.base_command_limit) or self.base_command_limit <= 0:
            raise ValueError("longitudinal_command_limit must be finite and positive")
        if self.c_end_slow_enabled:
            self.c_end_y = float(self.c_end_slow["map_y_max"])
            self.c_end_reference_speed = float(self.c_end_slow["reference_speed"])
            self.c_end_command_limit = float(self.c_end_slow["command_limit"])
            if (not np.isfinite([self.c_end_y, self.c_end_reference_speed, self.c_end_command_limit]).all()
                    or self.c_end_reference_speed <= 0 or self.c_end_command_limit <= 0):
                raise ValueError("Invalid C-end simulation speed settings")
            self.controller_state_sub = rospy.Subscriber(
                "/net_controller_node/controller_state", String, self.controller_state_callback, queue_size=1)
    
    def doggy_callback(self, msg:DoggyMove):
        self.doggy_move = msg
            
    def stuck_detect(self):
        v_norm = np.linalg.norm(self.v_body)
        v_err_norm = np.linalg.norm(self.v_body - self.set_vel)
        self.stuck_value = self.stuck_value + v_norm - self.stuck_threshold_v_norm
        if self.stuck_value < -self.stuck_threshold_value:
            self.stuck_value = -self.stuck_threshold_value
            print("STUCK!!")
            self.stuck_count = 45
        
        if self.stuck_value > self.stuck_threshold_value:
            self.stuck_value = self.stuck_threshold_value
            
        # print("self.stuck_value=", self.stuck_value)
            
        
    def odom_callback(self, msg):
        # 从消息中取出线速度 (odom 坐标系)
        v_odom = np.array([
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y,
            msg.twist.twist.linear.z
        ])

        # 从四元数取出 base 在 odom 下的姿态
        q = msg.pose.pose.orientation
        quat = [q.x, q.y, q.z, q.w]

        # 四元数 -> 旋转矩阵
        yaw = tf.transformations.euler_from_quaternion(quat)[2]
        vx_odom = msg.twist.twist.linear.x
        vy_odom = msg.twist.twist.linear.y

        # odom -> base
        v_forward =  np.cos(yaw) * vx_odom + np.sin(yaw) * vy_odom
        v_side    = -np.sin(yaw) * vx_odom + np.cos(yaw) * vy_odom

        # self.v_body = np.array([v_forward, v_side, msg.twist.twist.angular.z])
        self.v_body[2] = msg.twist.twist.angular.z
        
        # print("self.v_body: ", self.v_body)
        
    def track_dir_callback(self, msg):
        self.track_dir = msg.data
    
    def get_refpoint(self, track: np.ndarray, position: np.ndarray) -> int:
        closest_index = find_closest_point_row(track, position)
        # print("closest_index: " , closest_index, "self.arrived_checkpoint: ",self.arrived_checkpoint)
        return closest_index
        return self.arrived_checkpoint 
        if closest_index > self.arrived_checkpoint:
            return self.arrived_checkpoint
        else:
            return closest_index
    
    def update_arrive_checkpoint(self):
        position_now = np.array([self.pos[0],self.pos[1]])
        dist = np.linalg.norm(position_now - self.track[self.arrived_checkpoint])
        # print("dist: ", dist)
        if dist < self.arrive_threshold and self.arrived_checkpoint < len(self.track) - 1 :
            self.arrived_checkpoint = self.arrived_checkpoint + 1
            
    
    def publish_track(self, track: np.ndarray, frame_id: str = "map"):
        """
        在 RViz 里发布折线 marker
        :param track: np.ndarray (N,2)，每行一个 [x, y]
        :param frame_id: 坐标系（默认 "map"）
        :param topic: 发布话题（默认 "visualization_marker"）
        """

        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = rospy.Time.now()
        marker.ns = "track"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0
        marker.pose.position.x = 0.0
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.2


        marker.scale.x = 0.1
        marker.scale.y = 0.1
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0   # 不透明

        # 转换点
        for i in range(track.shape[0]):
            pt = Point()
            pt.x = float(track[i, 0])
            pt.y = float(track[i, 1])
            pt.z = 0.0
            marker.points.append(pt)
        
        self.trackpub.publish(marker)
    
    def update_repeat(self):
        position = np.array([self.pos[0],self.pos[1]])
        end_position = self.track[-1]
        dist_to_end = np.linalg.norm(position - end_position)
        if dist_to_end < self.end_reach_thres:
            print("Reach end!")
            self.track = self.track[::-1]
            self.backward_repeating = not self.backward_repeating
        
    def update_tf(self):
        try:
            stamp = self.tflistener.getLatestCommonTime(self.map_frame, self.base_frame)
            if (rospy.Time.now() - stamp).to_sec() > self.tf_timeout:
                raise ValueError("localization TF is older than tf_timeout")
            (trans, rot) = self.tflistener.lookupTransform(self.map_frame, self.base_frame, stamp)
            (roll, pitch, yaw) = tf.transformations.euler_from_quaternion(rot)
            self.pos = np.array([trans[0],trans[1],yaw])
            if self.pos_last is None:
                self.pos_last = self.pos
            measured_v = world_to_robot((self.pos - self.pos_last)[0:2] / self.dt, self.pos[2])
            self.v_body[0:2] = self.filtered_k * self.v_body[0:2] + (1 - self.filtered_k ) * measured_v
            
            
            self.pos_last = self.pos
            # print(self.pos)
        except Exception as e:
            self.pos = None
            self.pos_last = None
            self.v_body[:] = 0.0
            rospy.logwarn_throttle(5.0, "Trajectory tracking paused: %s" % e)
        
    def controller_state_callback(self, msg):
        self.c_speed_active = msg.data == "LOCOMOTION:5"

    def compute_cmd(self):
        if self.pos is None:
            return
        slow_c = self.c_end_slow_enabled and self.c_speed_active and self.pos[1] <= self.c_end_y
        if slow_c != self.last_c_speed_active:
            self.pid_vel_x.reset()
            self.last_c_speed_active = slow_c
        self.max_vel_x = self.c_end_reference_speed if slow_c else self.base_reference_speed
        final_vx_limit = self.c_end_command_limit if slow_c else self.base_command_limit
        position = np.array([self.pos[0],self.pos[1]])
        # closest_index = find_closest_point_row(self.track, position)
        ref_index = self.get_refpoint(self.track, position)
        # print("ref_index: " , ref_index)
        unit_vec = tangent_unit_vector(self.track, ref_index, 6)
        if self.track_dir == 0:
            yaw_ref_track = np.arctan2(unit_vec[1], unit_vec[0])
        elif self.track_dir == 1:
            yaw_ref_track =np.arctan2(-unit_vec[1], -unit_vec[0])
        elif self.track_dir == 2:
            if self.backward_repeating:
                print("BBBB!")
                yaw_ref_track =np.arctan2(-unit_vec[1], -unit_vec[0])
            else:
                yaw_ref_track = np.arctan2(unit_vec[1], unit_vec[0])
        elif self.track_dir == 3:
            if not self.backward_repeating:
                yaw_ref_track =np.arctan2(-unit_vec[1], -unit_vec[0])
            else:
                yaw_ref_track = np.arctan2(unit_vec[1], unit_vec[0])
        ref_lin_vel = unit_vec * self.max_vel_x
        vel_cmd_w = robot_to_world(np.array([self.set_vel[0], self.set_vel[1]]), self.pos[2])
        
        yaw_ref_vel = np.arctan2(vel_cmd_w[1], vel_cmd_w[0])
        # yaw_ref = 0.5 * yaw_ref_track + 0.5 * yaw_ref_vel
        yaw_ref = yaw_ref_track 
        yaw_error = angle_diff(yaw_ref, self.pos[2])
        
        yaw_rate = self.yaw_kp * yaw_error
        pose_error = self.track[ref_index] - position
        
        pose_error_vel = self.position_kp * pose_error
        
        # print("pose_error: " , pose_error, "pose_error_vel: " , pose_error_vel)
        vel_ratio = np.exp(- self.beta * np.abs( self.v_body[2]))
        track_ratio = np.exp(- self.alpha * np.linalg.norm(pose_error))
        
        # print("track_ratio: " , track_ratio)
        # print("vel_ratio: " , vel_ratio)
        
        
        lin_vel_w = track_ratio * ref_lin_vel + (1 - track_ratio) * pose_error_vel
        # print("lin_vel_w raw = ", lin_vel_w)
        lin_vel_w = vel_ratio * lin_vel_w
        lin_vel = world_to_robot(lin_vel_w, self.pos[2])
        lin_vel[0] = np.clip(lin_vel[0], -self.max_vel_x, self.max_vel_x)
        lin_vel[1] = np.clip(lin_vel[1], -self.max_vel_y, self.max_vel_y)
        yaw_rate = np.clip(yaw_rate, -self.max_yaw_rate, self.max_yaw_rate)
        self.set_vel = np.array([lin_vel[0], lin_vel[1], yaw_rate])
        
        
        self.pid_vel_x.set_setpoint(self.set_vel[0])
        x_output = self.pid_vel_x.update(self.v_body[0]) + self.set_vel[0]
        self.pid_vel_y.set_setpoint(self.set_vel[1])
        y_output = self.pid_vel_y.update(self.v_body[1])  + self.set_vel[1]
        self.pid_vel_yaw.set_setpoint(self.set_vel[2])
        yaw_output = self.pid_vel_yaw.update(self.v_body[2])  + self.set_vel[2]
        
        
        self.cmd = self.filtered_k * self.cmd + (1 - self.filtered_k )* np.array([x_output, y_output, yaw_output])
        self.cmd[0] = np.clip(self.cmd[0], -final_vx_limit, final_vx_limit)
        self.cmd[1] = np.clip(self.cmd[1], -self.max_vel_y*2, self.max_vel_y*2)
        self.cmd[2] = np.clip(self.cmd[2], -self.max_yaw_rate*2, self.max_yaw_rate*2)
        # print("ref_lin_vel = ", ref_lin_vel, "pose_error_vel = ", pose_error_vel)
        # print("yaw_ref = ", yaw_ref)
        # print("self.pos = ", self.pos)
        # print("self.set_vel = ", self.set_vel)
        # print("self.cmd = ", self.cmd)
        # print("self.v_body = ", self.v_body)
        # print("x_p_term = ", self.pid_vel_x.P_term)
        # print("x_I_term = ", self.pid_vel_x.I_term)
        # print("x_term = ", self.pid_vel_x.output)
        
    def publish_cmd(self):
        if self.cmd is None:
            return
        twist_msg = Twist()
        if self.stuck_count > 0:
            twist_msg.linear.x = -0.5
            twist_msg.linear.y = 0.5
            twist_msg.angular.z = 0
            self.stuck_count = self.stuck_count - 1
        else:
            twist_msg.linear.x = self.cmd[0]
            twist_msg.linear.y = self.cmd[1]
            twist_msg.angular.z = self.cmd[2]

        # 8. 发布消息
        self.cmd_pub.publish(twist_msg)
        
    def spin_once(self):
        self.update_tf()
        self.publish_track(self.track, frame_id=self.map_frame)
        if self.pos is None or self.doggy_move.ctrl_mode != DoggyMove.CTRL_MODE_AUTO:
            self.pid_vel_x.reset()
            self.pid_vel_y.reset()
            self.pid_vel_yaw.reset()
            self.cmd[:] = 0.0
            self.set_vel[:] = 0.0
            self.stuck_count = 0
            self.stuck_value = 0
            if self.doggy_move.ctrl_mode == DoggyMove.CTRL_MODE_AUTO:
                # A missing/stale TF must not leave the last velocity active.
                self.cmd_pub.publish(Twist())
            return
        # Use the measured endpoint distance, not the global nearest-point index.
        if self.stop_at_end:
            distance_to_end = np.linalg.norm(self.pos[:2] - self.track[-1])
            if self.route_complete or distance_to_end < self.end_reach_thres:
                if not self.route_complete:
                    self.route_complete = True
                    self.route_complete_pub.publish(Bool(data=True))
                self.pid_vel_x.reset()
                self.pid_vel_y.reset()
                self.pid_vel_yaw.reset()
                self.cmd[:] = 0.0
                self.set_vel[:] = 0.0
                self.stuck_count = 0
                self.stuck_value = 0
                self.cmd_pub.publish(Twist())
                return
        else:
            self.update_repeat()
        self.update_arrive_checkpoint()
        if self.stuck_recovery_enabled:
            self.stuck_detect()
        self.compute_cmd()
        self.publish_cmd()
        


if __name__ == '__main__':
    rospy.init_node('spline_tracking', anonymous=True)
    way_points = rospy.get_param("way_points")
    tracking_type = rospy.get_param("tracking_type")
    
    ns = "/spline_tracking"
    max_vel = rospy.get_param(ns + "/max_vel")
    max_yaw_rate = rospy.get_param(ns + "/max_yaw_rate")
    yaw_kp = rospy.get_param(ns + "/yaw_kp")
    position_kp = rospy.get_param(ns + "/position_kp")
    alpha = rospy.get_param(ns + "/alpha")
    beta = rospy.get_param(ns + "/beta")
    
    st = SplineTracking(way_points, max_vel, max_yaw_rate, yaw_kp, position_kp, alpha, beta,tracking_type)
    
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
        st.spin_once()
        rate.sleep()
