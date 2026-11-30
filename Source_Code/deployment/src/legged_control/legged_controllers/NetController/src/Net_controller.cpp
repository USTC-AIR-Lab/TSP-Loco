#include "Net_controller.h"
#include <load_data.hpp>
#include <stdexcept>

//FL FR RL RR
template <typename T>
torch::Tensor eigenVectorToTensor(const Eigen::Matrix<T, Eigen::Dynamic, 1>& vec) {
    static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value,
                  "Only float or double Eigen vectors are supported");

    // 临时创建 float 向量
    Eigen::VectorXf vec_float = vec.template cast<float>();
    return torch::from_blob(
        const_cast<float*>(vec_float.data()), {vec_float.size()}, torch::kFloat32).clone();  // clone to own memory
}

Eigen::VectorXd tensorToEigenVector(const at::Tensor& tensor) {
    // 确保 tensor 是 double 类型并且是 contiguous 的
    at::Tensor tensor_double = tensor.to(torch::kFloat64).contiguous();

    // 映射为 Eigen::VectorXd
    return Eigen::Map<const Eigen::VectorXd>(tensor_double.data_ptr<double>(), tensor_double.numel());
}
template <typename T>
Eigen::Matrix<T, 3, 1> getGravityOrientation(const Eigen::Matrix<T, 4, 1>& q) {
    T qw = q(0);
    T qx = q(1);
    T qy = q(2);
    T qz = q(3);

    Eigen::Matrix<T, 3, 1> gravity_orientation;

    gravity_orientation(0) = 2 * (-qz * qx + qw * qy);
    gravity_orientation(1) = -2 * (qz * qy + qw * qx);
    gravity_orientation(2) = 1 - 2 * (qw * qw + qz * qz);

    return gravity_orientation;
}

void NetController::change_model(int model_index)
{
    if (model_index != -2 && (model_index < 0 || model_index >= num_models()))
        throw std::out_of_range("Invalid policy model index: " + std::to_string(model_index));
    if (model_index_ == model_index) return;
    const std::string& policy_name = model_index == -2 ? recovery_policy_ : modelList_[model_index];
    const std::string policy_path = std::string(RL_CONTROLLER_PATH) + "/policy/" + policy_name;
    // Commit the index only after a successful load. Failure must not retain an
    // old model under the name of a newly requested one.
    auto next_module = torch::jit::load(policy_path);
    module_ = std::move(next_module);
    model_index_ = model_index;
    std::cout << "load model: " << policy_path << std::endl;
}

NetController::NetController() : NetController("config.info") {}

NetController::NetController(std::string config_file)
{
    model_index_ = -1;
    config_file = std::string(RL_CONTROLLER_PATH) + "/config/" + config_file;
    utils::loadCppDataType(config_file, "num_dofs", num_dofs_);
    utils::loadCppDataType(config_file, "num_obs", num_obs_);
    utils::loadCppDataType(config_file, "num_history", num_history_);
    utils::loadCppDataType(config_file, "action_scale", action_scale_);
    utils::loadCppDataType(config_file, "recovery_policy", recovery_policy_);
    utils::loadCppDataType(config_file, "ang_vel_scale", ang_vel_scale_);
    utils::loadCppDataType(config_file, "dof_pos_scale", dof_pos_scale_);
    utils::loadCppDataType(config_file, "dof_vel_scale", dof_vel_scale_);
    utils::loadStdVector(config_file, "policy_names", modelList_);
    

    // policy_path_ = std::string(RL_CONTROLLER_PATH) + "/policy/" + policy_path_;
    utils::loadEigenMatrix(config_file, "default_angles_stand", default_angles_stand_);
    utils::loadEigenMatrix(config_file, "cmd_scale", cmd_scale_);

    qj_ = Eigen::VectorXd::Zero(num_dofs_);
    dqj_ = Eigen::VectorXd::Zero(num_dofs_);
    action_ = Eigen::VectorXd::Zero(num_dofs_);
    obs_ = Eigen::VectorXd::Zero(num_obs_);
    cmd_ = Eigen::VectorXd::Zero(3);
    pos_desire_ = default_angles_stand_;

    obs_buffer_ = ObsHistoryBuffer<double>(num_obs_, num_history_);
    torch::init();
    change_model(0);
}


void NetController::set_cmd(Eigen::VectorXd cmd)
{
    cmd_ = cmd;
}


void NetController::set_observation(Eigen::Vector3d ang_vel, Eigen::Vector4d quat, Eigen::VectorXd q, Eigen::VectorXd dq)
{
    assert(q.size() == num_dofs_);
    assert(dq.size() == num_dofs_);

    Eigen::VectorXd q_input = (q - default_angles_stand_) * dof_pos_scale_;
    Eigen::VectorXd dq_input = dq * dof_vel_scale_;
    Eigen::VectorXd ang_vel_input = ang_vel * ang_vel_scale_;
    

    
    Eigen::Vector3d gravity_orientation = getGravityOrientation(quat);
    obs_.segment(0, 3) = cmd_.cwiseProduct(cmd_scale_);
    obs_.segment(3, 3) = ang_vel_input;
    obs_.segment(6, 3) = gravity_orientation;
    obs_.segment(9, num_dofs_) = q_input;
    obs_.segment(9 + num_dofs_, num_dofs_) = dq_input;
    obs_.segment(9 + num_dofs_ * 2, num_dofs_) = action_;
    obs_buffer_.append(obs_);
        // while (!obs_buffer_.isReady()) {
        //     obs_buffer_.append(obs_);
        // }
}

void NetController::compute_pos_desire()
{
    if(!obs_buffer_.isReady())
    {
        std::cout << "[INFO] Buffer not ready, skipping control step." << std::endl;
        pos_desire_ = default_angles_stand_;
    }
    else
    {
        torch::NoGradGuard no_grad;
        Eigen::VectorXd obs_vec = obs_buffer_.get();
        // std::cout << "obs_vec: " << obs_vec.transpose() << std::endl;
        torch::Tensor obs_tensor = eigenVectorToTensor(obs_vec).unsqueeze(0);
        // std::cout << "eigenVectorToTensor: " << obs_tensor << std::endl;
        std::vector<torch::jit::IValue> policy_inputs;
        policy_inputs.push_back(obs_tensor.clone());
        // std::cout << "module_.forward(policy_inputs).toTensor()" << std::endl;
        at::Tensor output = module_.forward(policy_inputs).toTensor();
        // std::cout << "output: " << output << std::endl;
        action_ = tensorToEigenVector(output.squeeze(0));
        pos_desire_ = default_angles_stand_ + action_ * action_scale_;
    }
}

void NetController::test()
{
    Eigen::Vector3d cmd     = Eigen::Vector3d::Zero();
    Eigen::Vector3d ang_vel = Eigen::Vector3d::Zero();
    Eigen::Vector4d quat    = Eigen::Vector4d::Zero();
    quat << 1.0, 0.0, 0.0, 0.0;
    Eigen::VectorXd q       = Eigen::VectorXd::Zero(12);
    Eigen::VectorXd dq      = Eigen::VectorXd::Zero(12);
    set_cmd(cmd);
    set_observation(ang_vel, quat, q, dq);
    compute_pos_desire();
    std::cout << get_desire_pos().transpose() << std::endl;
}
