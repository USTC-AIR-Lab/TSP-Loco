#pragma once

#include <controller_interface/multi_interface_controller.h>
#include <hardware_interface/imu_sensor_interface.h>
#include <legged_common/hardware_interface/ContactSensorInterface.h>

#include <legged_estimation/StateEstimateBase.h>
#include <legged_interface/LeggedInterface.h>
#include "legged_controllers/SafetyChecker.h"

#include <ocs2_centroidal_model/CentroidalModelRbdConversions.h>
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_legged_robot_ros/visualization/LeggedRobotVisualizer.h>

#include <std_msgs/Float32MultiArray.h>

#include "doggy_msgs/DoggyMove.h"

#include <unitree_legged_msgs/HighState.h>

namespace legged
{
    using namespace ocs2;
    using namespace legged_robot;
    class RLController : public controller_interface::MultiInterfaceController<HybridTorqueJointInterface, hardware_interface::ImuSensorInterface,
                                                                               ContactSensorInterface>
    {
    public:
        RLController() = default;
        ~RLController() override;
        bool init(hardware_interface::RobotHW *robot_hw, ros::NodeHandle &controller_nh) override;
        void update(const ros::Time &time, const ros::Duration &period) override;
        void starting(const ros::Time &time) override;
        void stopping(const ros::Time & /*time*/) override {};

    protected:
        virtual void updateStateEstimation(const ros::Time &time, const ros::Duration &period);
        virtual void setupStateEstimate(const std::string& taskFile, bool verbose);
        void setupRL(const std::string &taskFile, bool verbose);
        std::shared_ptr<LeggedInterface> leggedInterface_;
        std::shared_ptr<PinocchioEndEffectorKinematics> eeKinematicsPtr_;
        std::vector<HybridTorqueJointHandle> hybridTorqueJointHandles_;
        std::vector<ContactSensorHandle> contactHandles_;
        hardware_interface::ImuSensorHandle imuSensorHandle_;
        std::shared_ptr<StateEstimateBase> stateEstimate_;
        SystemObservation currentObservation_;
        vector_t measuredRbdState_;
        std::shared_ptr<CentroidalModelRbdConversions> rbdConversions_;
        std::shared_ptr<SafetyChecker> safetyChecker_;
        std::shared_ptr<LeggedRobotVisualizer> robotVisualizer_;
        Eigen::VectorXd rl_pos_desire_;
        ros::Publisher rl_pub_input_;
        ros::Publisher pub_rl_model_num_;
        ros::Subscriber rl_sub_output_;
        ros::Subscriber doggy_cmd_sub_;
        doggy_msgs::DoggyMove doggy_cmd_;
         

    private:
        double kp_;
        double kd_;
        bool stand_up_complete_;
        int stand_up_count_ = 0;
        vector_t stand_up_joint_set_;
        Eigen::Quaternion<scalar_t> quat_;
        vector3_t angularVel_, linearAccel_;

        void RLoutputCallback(const std_msgs::Float32MultiArray::ConstPtr &msg);
        void doggy_cmd_callback(const doggy_msgs::DoggyMove &msg);
        void publishRLVec();
        void publishHighState();
        vector_t stand_up(double increment);

        std::shared_ptr<realtime_tools::RealtimePublisher<unitree_legged_msgs::HighState>> pub_high_state_;
    };

}