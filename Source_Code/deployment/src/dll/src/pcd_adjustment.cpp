#include <ros/ros.h>
#include <octomap/octomap.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <sensor_msgs/PointCloud2.h>
#include <pcl/common/transforms.h>  // <- 关键头文件
#include <Eigen/Dense>
#include <iostream>
#include <dll/PcdPublisherConfig.h>
#include <dynamic_reconfigure/server.h>
using std::cout;
using std::endl;


pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>);
pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_original(new pcl::PointCloud<pcl::PointXYZ>);
sensor_msgs::PointCloud2 cloud_msg;

pcl::PointCloud<pcl::PointXYZ>::Ptr transformPointCloud(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    float tx, float ty, float tz,
    float roll, float pitch, float yaw)
{
    // 创建输出点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>);

    // 构造刚体变换矩阵
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.translation() << tx, ty, tz;
    transform.rotate(Eigen::AngleAxisf(roll,  Eigen::Vector3f::UnitX()));
    transform.rotate(Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY()));
    transform.rotate(Eigen::AngleAxisf(yaw,   Eigen::Vector3f::UnitZ()));

    // 对点云应用变换
    pcl::transformPointCloud(*cloud, *cloud_transformed, transform);

    return cloud_transformed;
}

void callback(dll::PcdPublisherConfig &config, uint32_t level) {
    cloud_transformed = transformPointCloud(cloud_original, config.tx, config.ty, config.tz,
                                            config.rx, config.ry, config.rz);
    std::cout << config.tx << " " << config.ty << " " << config.tz << " " << config.rx << " " << config.ry << " " << config.rz << std::endl;
    pcl::toROSMsg(*cloud_transformed, cloud_msg);
    cloud_msg.header.frame_id = "map";
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "pcd_publisher");
    ros::NodeHandle nh("~");

    std::string pcd_path;
    if (!nh.getParam("pcd_path", pcd_path) || pcd_path.empty()) {
        ROS_ERROR("Set the private pcd_path parameter to the input PCD file (e.g. _pcd_path:=/path/to/map.pcd)");
        return -1;
    }

    if (pcl::io::loadPCDFile<pcl::PointXYZ>(pcd_path, *cloud_original) == -1) {
        ROS_ERROR("Couldn't read file %s", pcd_path.c_str());
        return -1;
    }
    ROS_INFO("Loaded PCD: %zu points", cloud_original->size());

    ros::Publisher cloud_pub = nh.advertise<sensor_msgs::PointCloud2>("cloud_out", 1);

    // Dynamic Reconfigure
    dynamic_reconfigure::Server<dll::PcdPublisherConfig> server;
    dynamic_reconfigure::Server<dll::PcdPublisherConfig>::CallbackType f;
    f = boost::bind(&callback, _1, _2);
    server.setCallback(f);
    ros::spinOnce();

    ros::Rate rate(15); // 初始化频率，动态参数会覆盖

    while (ros::ok()) {
        cloud_msg.header.stamp = ros::Time::now();
        cloud_pub.publish(cloud_msg);


        ros::spinOnce();
        rate.sleep();
    }

    return 0;
}