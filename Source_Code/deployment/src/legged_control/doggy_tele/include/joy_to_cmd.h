#ifndef _JOY_TO_CMD_H_
#define _JOY_TO_CMD_H_

#include <ros/ros.h>
#include <doggy_msgs/DoggyMove.h>
#include <sensor_msgs/Joy.h>

class JoyToCmd {
public:
    JoyToCmd();
    void publish_doggy_cmd();
private:
    void joy_msg_callback(const sensor_msgs::Joy& msg);
    ros::NodeHandle nh_;
    ros::Publisher pub_doggy_cmd_, pub_cmd_vel_;
    ros::Subscriber joy_sub_;
    doggy_msgs::DoggyMove doggy_cmd_;
    double max_vel_x_, max_vel_y_, max_yaw_rate_;
    double max_body_roll_, max_body_pitch_, max_body_yaw_;
    double body_height_max_delta_, body_height_;
    int bt_a_, bt_x_, bt_y_, bt_b_, bt_start_, bt_lt_, bt_lb_, bt_rb_;
    int lx_axis_, ly_axis_, rx_axis_, ry_axis_;
};
#endif
