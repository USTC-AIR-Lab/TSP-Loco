#include "joy_to_cmd.h"
#include <geometry_msgs/Twist.h>
#include <algorithm>
#include <memory>

JoyToCmd::JoyToCmd() {
    nh_.param("doggy_joy/max_vel_x", max_vel_x_, 0.1);
    nh_.param("doggy_joy/max_vel_y", max_vel_y_, 0.1);
    nh_.param("doggy_joy/max_yaw_rate", max_yaw_rate_, 0.5);
    nh_.param("doggy_joy/max_body_roll", max_body_roll_, 0.5);
    nh_.param("doggy_joy/max_body_pitch", max_body_pitch_, 0.3);
    nh_.param("doggy_joy/max_body_yaw", max_body_yaw_, 0.3);
    nh_.param("doggy_joy/body_height", body_height_, 0.25);
    nh_.param("doggy_joy/body_height_max_delta", body_height_max_delta_, 0.15);
    nh_.param("doggy_joy/bt_a", bt_a_, 2);
    nh_.param("doggy_joy/bt_b", bt_b_, 1);
    nh_.param("doggy_joy/bt_x", bt_x_, 3);
    nh_.param("doggy_joy/bt_y", bt_y_, 0);
    nh_.param("doggy_joy/bt_start", bt_start_, 9);
    nh_.param("doggy_joy/bt_lt", bt_lt_, 6);
    nh_.param("doggy_joy/bt_lb", bt_lb_, 4);
    nh_.param("doggy_joy/bt_rb", bt_rb_, 5);
    nh_.param("doggy_joy/lx_axis", lx_axis_, 0);
    nh_.param("doggy_joy/ly_axis", ly_axis_, 1);
    nh_.param("doggy_joy/rx_axis", rx_axis_, 3);
    nh_.param("doggy_joy/ry_axis", ry_axis_, 2);
    doggy_cmd_.gait_code = doggy_cmd_.GAIT_TYPE1;
    doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_PASSIVE;
    joy_sub_ = nh_.subscribe("/joy", 10, &JoyToCmd::joy_msg_callback, this);
    pub_cmd_vel_ = nh_.advertise<geometry_msgs::Twist>("/cmd_vel", 1);
    pub_doggy_cmd_ = nh_.advertise<doggy_msgs::DoggyMove>("/doggy_cmd", 1);
}

void JoyToCmd::joy_msg_callback(const sensor_msgs::Joy& msg) {
    const int max_button = std::max({bt_a_, bt_b_, bt_x_, bt_y_, bt_start_, bt_lt_, bt_lb_, bt_rb_});
    const int min_button = std::min({bt_a_, bt_b_, bt_x_, bt_y_, bt_start_, bt_lt_, bt_lb_, bt_rb_});
    const int max_axis = std::max({lx_axis_, ly_axis_, rx_axis_, ry_axis_});
    const int min_axis = std::min({lx_axis_, ly_axis_, rx_axis_, ry_axis_});
    if (min_button < 0 || min_axis < 0 || msg.buttons.size() <= static_cast<size_t>(max_button) ||
        msg.axes.size() <= static_cast<size_t>(max_axis)) {
        ROS_WARN_THROTTLE(2.0, "Joystick layout does not match configured button/axis indices");
        return;
    }
    doggy_cmd_.cmd_code = doggy_cmd_.CMD_EMPTY;
    if (msg.buttons[bt_start_] && msg.buttons[bt_lb_]) {
        doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_PASSIVE;
    } else if (msg.buttons[bt_rb_]) {
        if (msg.buttons[bt_a_]) doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_RL;
        if (msg.buttons[bt_b_]) doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_WBCRL;
        if (msg.buttons[bt_x_]) doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_AUTO;
    } else if (msg.buttons[bt_lb_] || msg.buttons[bt_lt_]) {
        const int first_slot = msg.buttons[bt_lb_] ? 5 : 1;
        if (msg.buttons[bt_a_]) doggy_cmd_.gait_code = first_slot;
        if (msg.buttons[bt_b_]) doggy_cmd_.gait_code = first_slot + 1;
        if (msg.buttons[bt_x_]) doggy_cmd_.gait_code = first_slot + 2;
        if (msg.buttons[bt_y_]) doggy_cmd_.gait_code = first_slot + 3;
    } else if (msg.buttons[bt_start_]) {
        doggy_cmd_.ctrl_mode = doggy_cmd_.CTRL_MODE_RL;
        doggy_cmd_.cmd_code = doggy_cmd_.CMD_STAND_UP;
        doggy_cmd_.body_height = body_height_;
    }

    doggy_cmd_.vel_x = 0;
    doggy_cmd_.vel_y = 0;
    doggy_cmd_.yaw_rate = 0;
    if (doggy_cmd_.ctrl_mode == doggy_cmd_.CTRL_MODE_RL) {
        doggy_cmd_.vel_x = msg.axes[ly_axis_] * max_vel_x_;
        doggy_cmd_.vel_y = msg.axes[lx_axis_] * max_vel_y_;
        doggy_cmd_.yaw_rate = msg.axes[rx_axis_] * max_yaw_rate_;
        doggy_cmd_.body_height = body_height_ + msg.axes[ry_axis_] * body_height_max_delta_;
        doggy_cmd_.body_yaw = doggy_cmd_.body_roll = doggy_cmd_.body_pitch = 0;
    } else if (doggy_cmd_.ctrl_mode == doggy_cmd_.CTRL_MODE_WBCRL) {
        doggy_cmd_.body_yaw = msg.axes[rx_axis_] * max_body_yaw_;
        doggy_cmd_.body_pitch = msg.axes[ly_axis_] * max_body_pitch_;
        doggy_cmd_.body_roll = -msg.axes[lx_axis_] * max_body_roll_;
        doggy_cmd_.body_height = body_height_ + msg.axes[ry_axis_] * body_height_max_delta_;
    }
}

void JoyToCmd::publish_doggy_cmd() {
    // Keep publishing mode ownership; AUTO's trajectory follower owns cmd_vel.
    pub_doggy_cmd_.publish(doggy_cmd_);
    if (doggy_cmd_.ctrl_mode == doggy_cmd_.CTRL_MODE_AUTO) return;
    geometry_msgs::Twist twist;
    twist.linear.x = doggy_cmd_.vel_x;
    twist.linear.y = doggy_cmd_.vel_y;
    twist.angular.z = doggy_cmd_.yaw_rate;
    pub_cmd_vel_.publish(twist);
}

int main(int argc, char** argv) {
    ros::init(argc, argv, "joy_to_cmd_node");
    JoyToCmd joystick;
    ros::Rate rate(500);
    while (ros::ok()) {
        ros::spinOnce();
        joystick.publish_doggy_cmd();
        rate.sleep();
    }
    return 0;
}
