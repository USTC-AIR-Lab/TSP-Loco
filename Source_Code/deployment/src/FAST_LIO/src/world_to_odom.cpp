#include <ros/ros.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <tf2_ros/transform_broadcaster.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/Transform.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

geometry_msgs::TransformStamped tf_odom;
geometry_msgs::TransformStamped tf_slam;
bool odom_received = false;
tf2_ros::TransformBroadcaster *tfBroadcaster;

geometry_msgs::TransformStamped computeTransformDifference(
    const geometry_msgs::TransformStamped &t1,
    const geometry_msgs::TransformStamped &t2);
void odomCallback(const nav_msgs::Odometry::ConstPtr &msg)
{
    odom_received = true;

    tf_odom.header.stamp = msg->header.stamp;
    tf_odom.header.frame_id = msg->header.frame_id;
    tf_odom.child_frame_id = msg->child_frame_id;

    tf_odom.transform.translation.x = msg->pose.pose.position.x;
    tf_odom.transform.translation.y = msg->pose.pose.position.y;
    tf_odom.transform.translation.z = msg->pose.pose.position.z;

    tf_odom.transform.rotation = msg->pose.pose.orientation;
}

void slamCallback(const nav_msgs::Odometry::ConstPtr &msg)
{

    tf_slam.header.stamp = msg->header.stamp;
    tf_slam.header.frame_id = msg->header.frame_id;
    tf_slam.child_frame_id = msg->child_frame_id;

    tf_slam.transform.translation.x = msg->pose.pose.position.x;
    tf_slam.transform.translation.y = msg->pose.pose.position.y;
    tf_slam.transform.translation.z = msg->pose.pose.position.z;

    tf_slam.transform.rotation = msg->pose.pose.orientation;
    
    if (odom_received)
    {
        geometry_msgs::TransformStamped transform_world_to_abs;
        transform_world_to_abs.header.frame_id = "world";
        transform_world_to_abs.header.stamp = msg->header.stamp;

        transform_world_to_abs.child_frame_id = "camera_init_abs";
        transform_world_to_abs.transform.translation.x = 0.0;
        transform_world_to_abs.transform.translation.y = 0.0;
        transform_world_to_abs.transform.translation.z = tf_odom.transform.translation.z - tf_slam.transform.translation.z;
        transform_world_to_abs.transform.rotation.x = 0.0;
        transform_world_to_abs.transform.rotation.y = 0.0;
        transform_world_to_abs.transform.rotation.z = 0.0;
        transform_world_to_abs.transform.rotation.w = 1.0;
        tfBroadcaster->sendTransform(transform_world_to_abs);

        tf2::Transform transform_world_to_abs_tf;
        tf2::fromMsg(transform_world_to_abs.transform, transform_world_to_abs_tf);

        tf2::Transform slam_tf;
        tf2::fromMsg(tf_slam.transform, slam_tf);
        slam_tf = slam_tf * transform_world_to_abs_tf;
        tf2::Transform odom_tf;
        tf2::fromMsg(tf_odom.transform, odom_tf);
        tf2::Transform world_to_odom_tf;
        world_to_odom_tf = slam_tf * odom_tf.inverse();
        // world_to_odom_tf = slam_tf;
        geometry_msgs::TransformStamped transform;
        // transform = computeTransformDifference(tf_slam, tf_odom);
        // tf2::Quaternion q;
        // tf2::fromMsg(transform.transform.rotation, q);
        // double roll, pitch, yaw;
        // tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
        // q.setRPY(0,0,yaw);
        // transform.transform.rotation = tf2::toMsg(q);
        transform.header.stamp = msg->header.stamp;
        transform.header.frame_id = "world";
        transform.child_frame_id = "odom";
        transform.transform = tf2::toMsg(world_to_odom_tf);
        // transform.transform.translation.z = 0.0;
        tfBroadcaster->sendTransform(transform);
        // std::cout <<"transform sent." << std::endl;
    }
}

// Function to compute the difference between two TransformStamped
geometry_msgs::TransformStamped computeTransformDifference(
    const geometry_msgs::TransformStamped &t1,
    const geometry_msgs::TransformStamped &t2)
{
    geometry_msgs::TransformStamped diff;

    // Setting the header of the resulting transform
    diff.header.stamp = ros::Time::now();
    diff.header.frame_id = t1.header.frame_id; // Assuming both transforms are in the same frame
    diff.child_frame_id = t1.child_frame_id;

    // Compute the difference in translation
    diff.transform.translation.x = t1.transform.translation.x - t2.transform.translation.x;
    diff.transform.translation.y = t1.transform.translation.y - t2.transform.translation.y;
    diff.transform.translation.z = t1.transform.translation.z - t2.transform.translation.z;

    // Compute the difference in rotation
    tf2::Quaternion q1, q2;
    tf2::fromMsg(t1.transform.rotation, q1);
    tf2::fromMsg(t2.transform.rotation, q2);

    tf2::Quaternion q_diff = q1 * q2.inverse();
    diff.transform.rotation = tf2::toMsg(q_diff);

    return diff;
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "world_to_odom");
    ros::NodeHandle nh;
    tfBroadcaster = new tf2_ros::TransformBroadcaster();
    ros::Rate rate(100.0);
    ros::Subscriber odom_sub_ = nh.subscribe("/odom", 1000, &odomCallback);
    ros::Subscriber slam_sub_ = nh.subscribe("/Odometry", 1000, &slamCallback);
    ros::spin();
}