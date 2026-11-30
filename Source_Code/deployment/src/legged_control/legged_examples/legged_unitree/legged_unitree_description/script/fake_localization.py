#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import tf
import sys
import tf.transformations as tft
from nav_msgs.msg import Odometry


class MapToOdomBroadcaster:
    def __init__(self, gt_topic, base_link_name, offsets):
        rospy.init_node('map_to_odom_broadcaster', anonymous=True)

        self.base_link = base_link_name
        self.gt_topic = gt_topic
        self.offsets = offsets  # (x, y, z, roll, pitch, yaw)

        self.br = tf.TransformBroadcaster()
        self.listener = tf.TransformListener()

        self.last_tf_time = None  # 记录上次发布TF的时间戳

        rospy.Subscriber(self.gt_topic, Odometry, self.gt_callback)

        rospy.loginfo("map_to_odom_broadcaster started.")
        rospy.loginfo("  ground truth topic: %s", self.gt_topic)
        rospy.loginfo("  base link frame:    %s", self.base_link)
        rospy.loginfo("  offset: translation=(%.3f, %.3f, %.3f), rotation=(%.3f, %.3f, %.3f rad)",
                      *self.offsets)

    def gt_callback(self, msg):
        """每次接收ground truth时，立即计算 map->odom 并发布"""
        try:
            # 获取 odom -> base_link 的当前tf
            (trans, rot) = self.listener.lookupTransform('/odom', '/' + self.base_link, rospy.Time(0))

            # ground truth: map -> base_link
            gt_pos = msg.pose.pose.position
            gt_ori = msg.pose.pose.orientation
            map_to_base_T = tft.concatenate_matrices(
                tft.translation_matrix((gt_pos.x, gt_pos.y, gt_pos.z)),
                tft.quaternion_matrix((gt_ori.x, gt_ori.y, gt_ori.z, gt_ori.w))
            )

            odom_to_base_T = tft.concatenate_matrices(
                tft.translation_matrix(trans),
                tft.quaternion_matrix(rot)
            )

            # map -> odom = map->base * inverse(odom->base)
            map_to_odom_T = tft.concatenate_matrices(map_to_base_T, tft.inverse_matrix(odom_to_base_T))

            # 应用偏移量（先旋转后平移）
            x_off, y_off, z_off, roll_off, pitch_off, yaw_off = self.offsets
            offset_T = tft.concatenate_matrices(
                tft.euler_matrix(roll_off, pitch_off, yaw_off),
                tft.translation_matrix((x_off, y_off, z_off))
            )
            map_to_odom_T = tft.concatenate_matrices(map_to_odom_T, offset_T)

            trans_out = tft.translation_from_matrix(map_to_odom_T)
            rot_out = tft.quaternion_from_matrix(map_to_odom_T)

            # 选择时间戳：优先用ground_truth自带时间，否则当前时间
            tf_time = msg.header.stamp if msg.header.stamp.to_sec() > 0 else rospy.Time.now()

            # 避免重复时间戳发布
            if self.last_tf_time is not None and abs((tf_time - self.last_tf_time).to_sec()) < 1e-9:
                return
            self.last_tf_time = tf_time

            # 发布 TF：map -> odom
            self.br.sendTransform(
                trans_out,
                rot_out,
                tf_time,
                "odom",
                "map"
            )

        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            rospy.logwarn_throttle(5.0, "TF lookup failed for odom -> %s", self.base_link)


if __name__ == '__main__':
    # 默认参数
    default_gt_topic = "/ground_truth/state"
    default_base_link = "base"
    default_offsets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # 命令行参数解析
    args = sys.argv
    gt_topic = args[1] if len(args) >= 2 else default_gt_topic
    base_link_name = args[2] if len(args) >= 3 else default_base_link

    # 读取偏移量参数
    if len(args) >= 9:
        offsets = tuple(float(x) for x in args[3:9])
    else:
        offsets = default_offsets

    rospy.loginfo("Using ground truth topic: %s", gt_topic)
    rospy.loginfo("Using base link frame:    %s", base_link_name)

    node = MapToOdomBroadcaster(gt_topic, base_link_name, offsets)
    rospy.spin()
