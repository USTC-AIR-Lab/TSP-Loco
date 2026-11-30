
#include <pinocchio/fwd.hpp>
#include "legged_controllers/RLController.h"
#include <legged_estimation/LinearKalmanFilter.h>
#include <pluginlib/class_list_macros.hpp>
#include <angles/angles.h>
#include <ocs2_centroidal_model/ModelHelperFunctions.h>
#include <std_msgs/Int32.h>




namespace legged
{



  bool RLController::init(hardware_interface::RobotHW *robot_hw, ros::NodeHandle &controller_nh)
  {
    std::string urdfFile;
    std::string taskFile;
    std::string referenceFile;
    controller_nh.getParam("/urdfFile", urdfFile);
    controller_nh.getParam("/taskFile", taskFile);
    controller_nh.getParam("/referenceFile", referenceFile);
    ros::NodeHandle nh;

    bool verbose = true;
    stand_up_complete_ = false;
    stand_up_count_ = 0;
    doggy_cmd_.ctrl_mode = doggy_msgs::DoggyMove::CTRL_MODE_PASSIVE;
    doggy_cmd_.gait_code = doggy_msgs::DoggyMove::GAIT_TYPE1;
    loadData::loadCppDataType(taskFile, "legged_robot_interface.verbose", verbose);
    leggedInterface_ = std::make_shared<LeggedInterface>(taskFile, urdfFile, referenceFile);
    boost::property_tree::ptree pt;
    boost::property_tree::read_info(taskFile, pt);
    loadData::loadPtreeValue(pt, kp_, "hybridMotorControl.kp", verbose);
    loadData::loadPtreeValue(pt, kd_, "hybridMotorControl.kd", verbose);

    rbdConversions_ = std::make_shared<CentroidalModelRbdConversions>(leggedInterface_->getPinocchioInterface(),
                                                                      leggedInterface_->getCentroidalModelInfo());

    CentroidalModelPinocchioMapping pinocchioMapping(leggedInterface_->getCentroidalModelInfo());
    eeKinematicsPtr_ = std::make_shared<PinocchioEndEffectorKinematics>(leggedInterface_->getPinocchioInterface(), pinocchioMapping,
                                                                        leggedInterface_->modelSettings().contactNames3DoF);
    robotVisualizer_ = std::make_shared<LeggedRobotVisualizer>(leggedInterface_->getPinocchioInterface(),
                                                               leggedInterface_->getCentroidalModelInfo(), *eeKinematicsPtr_, nh);

    // Hardware interface
    auto *hybridTorqueJointInterface = robot_hw->get<HybridTorqueJointInterface>();
    std::vector<std::string> joint_names{"LF_HAA", "LF_HFE", "LF_KFE", "LH_HAA", "LH_HFE", "LH_KFE",
                                         "RF_HAA", "RF_HFE", "RF_KFE", "RH_HAA", "RH_HFE", "RH_KFE"};
    for (const auto &joint_name : joint_names)
    {
      hybridTorqueJointHandles_.push_back(hybridTorqueJointInterface->getHandle(joint_name));
    }
    auto *contactInterface = robot_hw->get<ContactSensorInterface>();
    for (const auto &name : leggedInterface_->modelSettings().contactNames3DoF)
    {
      contactHandles_.push_back(contactInterface->getHandle(name));
    }
    imuSensorHandle_ = robot_hw->get<hardware_interface::ImuSensorInterface>()->getHandle("unitree_imu");

    safetyChecker_ = std::make_shared<SafetyChecker>(leggedInterface_->getCentroidalModelInfo(), referenceFile);


    pub_high_state_.reset(new realtime_tools::RealtimePublisher<unitree_legged_msgs::HighState>(nh, "/high_state", 10));
   
    setupStateEstimate(taskFile, verbose);
    setupRL(taskFile, verbose);

    return true;
  }

  vector_t RLController::stand_up(double increment)
  {
    if (stand_up_count_ == 0)
      stand_up_joint_set_ = measuredRbdState_.segment(6, leggedInterface_->getCentroidalModelInfo().actuatedDofNum);
    vector_t& joint_set = stand_up_joint_set_;
    vector_t default_q =leggedInterface_->getCentroidalModelInfo().qPinocchioNominal.tail(12);
    vector_t now_q = measuredRbdState_.segment(6, leggedInterface_->getCentroidalModelInfo().actuatedDofNum);
    double threshold = 0.1;
    bool complete = true;
    ++stand_up_count_;
    for(int i = 0; i < 12; i++)
    {
      if(now_q(i) < default_q(i) - threshold)
      {
        joint_set(i) += increment;
      }

      if(now_q(i) > default_q(i) + threshold)
      {
        joint_set(i) -= increment;
      }

      if(abs(joint_set(i) - default_q(i)) > threshold)
      {
        complete = false;
      }
    } 
    stand_up_complete_ = complete || (stand_up_count_ > 1000);
    if(stand_up_complete_)
    {
      doggy_cmd_.body_height = measuredRbdState_(5);
    }
    return joint_set;
  }

  void RLController::setupRL(const std::string &taskFile, bool verbose)
  {
    ros::NodeHandle nh;
    rl_pos_desire_ = vector_t::Zero(12);
    rl_pub_input_ = nh.advertise<std_msgs::Float32MultiArray>("/rl_input_vector", 1);
    rl_pos_desire_ = leggedInterface_->getCentroidalModelInfo().qPinocchioNominal.tail(12);
    rl_sub_output_ = nh.subscribe("/rl_output", 1, &RLController::RLoutputCallback, this);

    pub_rl_model_num_ = nh.advertise<std_msgs::Int32>("rl_model", 1);
    doggy_cmd_sub_ = nh.subscribe("/doggy_cmd", 1, &RLController::doggy_cmd_callback, this);
  }
  void RLController::doggy_cmd_callback(const doggy_msgs::DoggyMove &msg)
  {
    if (msg.ctrl_mode < doggy_msgs::DoggyMove::CTRL_MODE_PASSIVE ||
        msg.ctrl_mode > doggy_msgs::DoggyMove::CTRL_MODE_AUTO) return;
    if (msg.ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_AUTO && !stand_up_complete_) {
      ROS_WARN_THROTTLE(2.0, "Complete standing in RL mode before selecting AUTO");
      return;
    }
    doggy_cmd_ = msg;
  }
  void RLController::RLoutputCallback(const std_msgs::Float32MultiArray::ConstPtr &msg)
  {
    if (msg->data.size() != 12)
    {
      ROS_WARN("Received rl_output of size %lu, expected 12.", msg->data.size());
      return;
    }

    for (size_t i = 0; i < 12; ++i)
    {
      rl_pos_desire_(i) = msg->data[i];
    }
  }

  void RLController::publishRLVec()
  {
    Eigen::Vector4d quat = Eigen::Vector4d::Zero();
    Eigen::Vector3d ang_vel = Eigen::Vector3d::Zero();
    vector_t q = vector_t::Zero(12);
    vector_t dq = vector_t::Zero(12);
    for (size_t i = 0; i < 4; ++i)
    {
      quat(i) = imuSensorHandle_.getOrientation()[i];
    }
    Eigen::Vector4d quat_wxyz;
    quat_wxyz << quat(3), quat(0), quat(1), quat(2);
    for (size_t i = 0; i < 3; ++i)
    {
      ang_vel(i) = imuSensorHandle_.getAngularVelocity()[i];
    }

    for (size_t i = 0; i < hybridTorqueJointHandles_.size(); ++i)
    {
      q(i) = hybridTorqueJointHandles_[i].getPosition();
      dq(i) = hybridTorqueJointHandles_[i].getVelocity();
    }
    vector_t input_vec(31);
    input_vec << ang_vel, quat_wxyz, q, dq;

    // 转换成 ROS 消息
    std_msgs::Float32MultiArray msg;
    msg.data.resize(31);
    for (int i = 0; i < 31; ++i)
      msg.data[i] = static_cast<float>(input_vec(i));

    rl_pub_input_.publish(msg);

    // AUTO's region selector owns /rl_model. Recovery arbitration belongs to
    // NetControllerNode, so there is no second low-level emergency publisher.
    if ((doggy_cmd_.ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_RL ||
         doggy_cmd_.ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_WBCRL) &&
        doggy_cmd_.gait_code >= 1 && doggy_cmd_.gait_code <= 8) {
      std_msgs::Int32 msg_rl_model;
      msg_rl_model.data = doggy_cmd_.gait_code;
      pub_rl_model_num_.publish(msg_rl_model);
    }
  }

  void RLController::starting(const ros::Time &time)
  {
    std::cerr << "###########Starting RL Controller#############\n";
    currentObservation_.state.setZero(leggedInterface_->getCentroidalModelInfo().stateDim);
    currentObservation_.reserve.setZero(12);
    updateStateEstimation(time, ros::Duration(0.002));
    currentObservation_.input.setZero(leggedInterface_->getCentroidalModelInfo().inputDim);
    currentObservation_.mode = ModeNumber::STANCE;
  }

  void RLController::update(const ros::Time &time, const ros::Duration &period)
  {
    double kp = 0;
    double kd = 0;
    updateStateEstimation(time, period);

    publishRLVec();
    publishHighState();
    if (!safetyChecker_->check(currentObservation_))
    {
      // Keep the controller active so the selected recovery policy can reach
      // the joints. NetControllerNode is the sole recovery state coordinator.
      ROS_WARN_THROTTLE(2.0, "[Legged Controller] Orientation outside locomotion range; recovery is handled by the policy coordinator.");
    }

    vector_t torque = vector_t::Zero(12);
    vector_t posDes = vector_t::Zero(12);
    vector_t velDes = vector_t::Zero(12);
    if (doggy_cmd_.ctrl_mode == doggy_msgs::DoggyMove::CTRL_MODE_PASSIVE)
    {
      stand_up_complete_ = false;
      stand_up_count_ = 0;
      posDes = measuredRbdState_.segment(6, leggedInterface_->getCentroidalModelInfo().actuatedDofNum);
      kd = 4.0;  // Passive damping: recovery must never enable a passive robot.
    }
    else
    {
      torque = vector_t::Zero(12);
      if(stand_up_complete_)
      {
        posDes = rl_pos_desire_;
      }
      else
      {
        posDes = stand_up(5e-4);
      }
        
      velDes = vector_t::Zero(12);
      kp = kp_;
      kd = kd_;
    }
    for (size_t j = 0; j < leggedInterface_->getCentroidalModelInfo().actuatedDofNum; ++j)
    {
      hybridTorqueJointHandles_[j].setCommand(posDes(j), velDes(j), kp, kd, torque(j),
                                              safetyChecker_->angle_min[j % 3], safetyChecker_->angle_max[j % 3], safetyChecker_->tau_max[0], safetyChecker_->tau_max[1], safetyChecker_->tau_max[2]);
    }

    currentObservation_.input.setZero();
    robotVisualizer_->update(currentObservation_);
  }

  void RLController::updateStateEstimation(const ros::Time &time, const ros::Duration &period)
  {
    vector_t jointPos(hybridTorqueJointHandles_.size()), jointVel(hybridTorqueJointHandles_.size());
    contact_flag_t contacts;
    
    contact_flag_t contactFlag;
    matrix3_t orientationCovariance, angularVelCovariance, linearAccelCovariance;
    for (size_t i = 0; i < hybridTorqueJointHandles_.size(); ++i)
    {
      jointPos(i) = hybridTorqueJointHandles_[i].getPosition();
      jointVel(i) = hybridTorqueJointHandles_[i].getVelocity();
    }
    for (size_t i = 0; i < contacts.size(); ++i)
    {
      contactFlag[i] = contactHandles_[i].get_contact_forces() > 10.0; // TODO set param for contact
    }
    for (size_t i = 0; i < 4; ++i)
    {
      quat_.coeffs()(i) = imuSensorHandle_.getOrientation()[i];
    }
    for (size_t i = 0; i < 3; ++i)
    {
      angularVel_(i) = imuSensorHandle_.getAngularVelocity()[i];
      linearAccel_(i) = imuSensorHandle_.getLinearAcceleration()[i];
    }
    for (size_t i = 0; i < 9; ++i)
    {
      orientationCovariance(i) = imuSensorHandle_.getOrientationCovariance()[i];
      angularVelCovariance(i) = imuSensorHandle_.getAngularVelocityCovariance()[i];
      linearAccelCovariance(i) = imuSensorHandle_.getLinearAccelerationCovariance()[i];
    }
    stateEstimate_->updateJointStates(jointPos, jointVel);
    stateEstimate_->updateContact(contactFlag);
    stateEstimate_->updateImu(quat_, angularVel_, linearAccel_, orientationCovariance, angularVelCovariance, linearAccelCovariance);
    measuredRbdState_ = stateEstimate_->update(time, period);
    currentObservation_.time += period.toSec();
    scalar_t yawLast = currentObservation_.state(9);
    currentObservation_.state = rbdConversions_->computeCentroidalStateFromRbdModel(measuredRbdState_);
    currentObservation_.state(9) = yawLast + angles::shortest_angular_distance(yawLast, currentObservation_.state(9));
    for (int i = 0; i < 4; ++i)
    {
      currentObservation_.reserve(i) = contactHandles_[i].get_contact_forces();
    }

    currentObservation_.mode = stateEstimate_->getMode();
  }

  void RLController::publishHighState()
  {
    if (pub_high_state_->trylock())
    {
      unitree_legged_msgs::HighState highstate_msg;

      for (unsigned int i = 0; i<3; i++) // unitree leg order: FL FR RL RR
      {
          highstate_msg.motorState[3 * 0 + i].q = hybridTorqueJointHandles_[3 * 0 + i].getPosition();
          highstate_msg.motorState[3 * 0 + i].dq = hybridTorqueJointHandles_[3 * 0 + i].getVelocity();

          highstate_msg.motorState[3 * 1 + i].q = hybridTorqueJointHandles_[3 * 2 + i].getPosition();
          highstate_msg.motorState[3 * 1 + i].dq = hybridTorqueJointHandles_[3 * 2 + i].getVelocity();

          highstate_msg.motorState[3 * 2 + i].q = hybridTorqueJointHandles_[3 * 1 + i].getPosition();
          highstate_msg.motorState[3 * 2 + i].dq = hybridTorqueJointHandles_[3 * 1 + i].getVelocity();

          highstate_msg.motorState[3 * 3 + i].q = hybridTorqueJointHandles_[3 * 3 + i].getPosition();
          highstate_msg.motorState[3 * 3 + i].dq = hybridTorqueJointHandles_[3 * 3 + i].getVelocity();
      }
      highstate_msg.footForce[0] = contactHandles_[0].get_contact_forces();
      highstate_msg.footForce[1] = contactHandles_[1].get_contact_forces();
      highstate_msg.footForce[2] = contactHandles_[2].get_contact_forces();
      highstate_msg.footForce[3] = contactHandles_[3].get_contact_forces();

      for (int i = 0; i < 3; ++i) 
      {
        highstate_msg.imu.accelerometer[i] = imuSensorHandle_.getLinearAcceleration()[i];
        highstate_msg.imu.gyroscope[i] = imuSensorHandle_.getAngularVelocity()[i];
      }
      highstate_msg.stamp = ros::Time::now();
      pub_high_state_->msg_ = highstate_msg;
      pub_high_state_->unlockAndPublish();
      
    }
  }

  void RLController::setupStateEstimate(const std::string &taskFile, bool verbose)
  {
    stateEstimate_ = std::make_shared<KalmanFilterEstimate>(leggedInterface_->getPinocchioInterface(),
                                                            leggedInterface_->getCentroidalModelInfo(), *eeKinematicsPtr_);
    dynamic_cast<KalmanFilterEstimate &>(*stateEstimate_).loadSettings(taskFile, verbose);
    currentObservation_.time = 0;
  }

  RLController::~RLController()
  {
    std::cerr << "###########Shutting down RL Controller#############\n";
  }

}

PLUGINLIB_EXPORT_CLASS(legged::RLController, controller_interface::ControllerBase)