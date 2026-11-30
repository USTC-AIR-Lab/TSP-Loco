#!/usr/bin/env python3

import rospy
import tf
import numpy as np

from geometry_msgs.msg import TransformStamped
from tf.transformations import quaternion_matrix

class TFListener:
    def __init__(self):
        rospy.init_node('tf_listener')

        self.listener = tf.TransformListener()

        # Initialize variables to store transformations
        self.imu_to_lidar_translation = None
        self.imu_to_lidar_rotation_matrix = None

    def get_imu_to_lidar_transform(self):
        # Waiting for transformations to become available
        self.listener.waitForTransform("/imu_link", "/livox", rospy.Time(0), rospy.Duration(5.0))

        try:
            # Get the transformation from IMU to LIDAR
            (translation, rotation) = self.listener.lookupTransform("/imu_link", "/livox", rospy.Time(0))
            
            # Convert rotation quaternion to rotation matrix
            rotation_matrix = quaternion_matrix(rotation)[:3, :3]

            # Store transformation
            self.imu_to_lidar_translation = translation
            self.imu_to_lidar_rotation_matrix = rotation_matrix

        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            rospy.logerr("Failed to get transformation from IMU to LIDAR")

    def run(self):
        rate = rospy.Rate(1)  # 1 Hz
        while not rospy.is_shutdown():
            self.get_imu_to_lidar_transform()

            if self.imu_to_lidar_translation is not None and self.imu_to_lidar_rotation_matrix is not None:
                # Output the transformation
                print("LIDAR position in IMU frame: ", self.imu_to_lidar_translation)
                print("LIDAR rotation matrix in IMU frame:\n", self.imu_to_lidar_rotation_matrix)

            rate.sleep()

if __name__ == '__main__':
    tf_listener = TFListener()
    tf_listener.run()