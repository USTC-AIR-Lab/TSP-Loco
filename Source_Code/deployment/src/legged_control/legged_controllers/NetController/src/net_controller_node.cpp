#include "Net_controller.h"
#include "RecoveryState.h"
#include <doggy_msgs/DoggyMove.h>
#include <geometry_msgs/Twist.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <std_msgs/Float32MultiArray.h>
#include <std_msgs/Int32.h>
#include <std_msgs/String.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <cmath>
#include <stdexcept>

class NetControllerNode {
public:
    explicit NetControllerNode(ros::NodeHandle& nh) : private_nh_("~") {
        double roll_degrees, pitch_degrees, hold_seconds;
        private_nh_.param("recovery_roll_threshold_deg", roll_degrees, 60.0);
        private_nh_.param("recovery_pitch_threshold_deg", pitch_degrees, 90.0);
        private_nh_.param("recovery_hold_seconds", hold_seconds, 1.0);
        if (!std::isfinite(roll_degrees) || !std::isfinite(pitch_degrees) ||
            !std::isfinite(hold_seconds) || roll_degrees <= 0 || pitch_degrees <= 0 || hold_seconds < 0)
            throw std::invalid_argument("Invalid recovery thresholds or hold duration");
        roll_limit_ = roll_degrees * M_PI / 180.0;
        pitch_limit_ = pitch_degrees * M_PI / 180.0;
        recovery_ = RecoveryState(hold_seconds);
        mapping_.resize(12);
        mapping_ << 0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11;
        controller_ = std::make_shared<NetController>("config.info");
        input_sub_ = nh.subscribe("/rl_input_vector", 1, &NetControllerNode::inputCallback, this);
        model_sub_ = nh.subscribe("/rl_model", 1, &NetControllerNode::modelCallback, this);
        twist_sub_ = nh.subscribe("/cmd_vel", 1, &NetControllerNode::twistCallback, this);
        imu_sub_ = nh.subscribe("/trunk_imu", 10, &NetControllerNode::imuCallback, this);
        mode_sub_ = nh.subscribe("/doggy_cmd", 1, &NetControllerNode::modeCallback, this);
        output_pub_ = nh.advertise<std_msgs::Float32MultiArray>("/rl_output", 1);
        state_pub_ = private_nh_.advertise<std_msgs::String>("controller_state", 1, true);
        timer_ = nh.createTimer(ros::Duration(0.02), &NetControllerNode::controlCallback, this);
    }

private:
    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        tf2::Quaternion orientation(msg->orientation.x, msg->orientation.y,
                                   msg->orientation.z, msg->orientation.w);
        if (!std::isfinite(orientation.length2()) || orientation.length2() < 1e-12) {
            ROS_WARN_THROTTLE(2.0, "Ignoring invalid IMU orientation");
            return;
        }
        orientation.normalize();
        double roll, pitch, yaw;
        tf2::Matrix3x3(orientation).getRPY(roll, pitch, yaw);
        fallen_ = std::abs(roll) > roll_limit_ || std::abs(pitch) > pitch_limit_;
        imu_received_ = true;
    }

    void twistCallback(const geometry_msgs::Twist::ConstPtr& msg) {
        cmd_ << msg->linear.x, msg->linear.y, msg->angular.z;
        last_twist_ = ros::Time::now();
    }

    void modeCallback(const doggy_msgs::DoggyMove::ConstPtr& msg) {
        enabled_ = msg->ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_RL ||
                   msg->ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_WBCRL ||
                   msg->ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_AUTO;
    }

    void modelCallback(const std_msgs::Int32::ConstPtr& msg) {
        // Slots are 1 based. Only the timer selects emergency recovery.
        if (msg->data < 1 || msg->data > controller_->num_models()) {
            ROS_WARN_THROTTLE(2.0, "Ignoring invalid locomotion model slot %d", msg->data);
            return;
        }
        recovery_.requestModel(msg->data - 1);
    }

    void controlCallback(const ros::TimerEvent&) {
        if (!input_received_) return;
        const ros::Time now = ros::Time::now();
        // Preserve the downloaded velocity watchdog (20 x 20 ms). Recovery
        // itself no longer needs a new cmd_vel message to activate.
        Eigen::Vector3d command = cmd_;
        if (last_twist_.isZero() || (now - last_twist_).toSec() > 0.4) command.setZero();
        const int selected_model = recovery_.update(fallen_, enabled_ && imu_received_, now.toSec());
        controller_->change_model(selected_model);
        if (recovery_.recovering() || !enabled_) command.setZero();
        controller_->set_cmd(command);
        controller_->set_observation(ang_vel_, quat_, q_, dq_);
        controller_->compute_pos_desire();
        const Eigen::VectorXd desired = controller_->get_desire_pos();
        std_msgs::Float32MultiArray output;
        output.data.resize(12);
        for (int i = 0; i < 12; ++i) output.data[i] = static_cast<float>(desired(mapping_(i)));
        output_pub_.publish(output);
        const std::string state = !enabled_ ? "PASSIVE" : recovery_.recovering() ? "RECOVERY" :
            "LOCOMOTION:" + std::to_string(selected_model + 1);
        if (state != last_state_) {
            std_msgs::String message;
            message.data = state;
            state_pub_.publish(message);
            ROS_INFO_STREAM("Policy coordinator: " << state);
            last_state_ = state;
        }
    }

    void inputCallback(const std_msgs::Float32MultiArray::ConstPtr& msg) {
        if (msg->data.size() != 31) {
            ROS_WARN("Received vector of size %zu, expected 31", msg->data.size());
            return;
        }
        for (int i = 0; i < 3; ++i) ang_vel_(i) = msg->data[i];
        for (int i = 0; i < 4; ++i) quat_(i) = msg->data[3 + i];
        for (int i = 0; i < 12; ++i) q_(mapping_(i)) = msg->data[7 + i];
        for (int i = 0; i < 12; ++i) dq_(mapping_(i)) = msg->data[19 + i];
        input_received_ = true;
    }

    ros::NodeHandle private_nh_;
    ros::Subscriber input_sub_, model_sub_, twist_sub_, imu_sub_, mode_sub_;
    ros::Publisher output_pub_, state_pub_;
    ros::Timer timer_;
    ros::Time last_twist_;
    std::shared_ptr<NetController> controller_;
    RecoveryState recovery_;
    Eigen::VectorXi mapping_;
    Eigen::Vector3d ang_vel_ = Eigen::Vector3d::Zero(), cmd_ = Eigen::Vector3d::Zero();
    Eigen::Vector4d quat_ = Eigen::Vector4d::Zero();
    Eigen::VectorXd q_ = Eigen::VectorXd::Zero(12), dq_ = Eigen::VectorXd::Zero(12);
    double roll_limit_, pitch_limit_;
    bool input_received_ = false, imu_received_ = false, fallen_ = false, enabled_ = false;
    std::string last_state_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "rl_node");
    ros::NodeHandle nh;
    NetControllerNode node(nh);
    ros::spin();
    return 0;
}
