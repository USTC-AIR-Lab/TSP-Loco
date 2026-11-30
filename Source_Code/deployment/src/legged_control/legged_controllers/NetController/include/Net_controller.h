#pragma once

#include <torch/script.h>
#include <Eigen/Dense>
#include <iostream>
#include <deque>

template<typename T>
class ObsHistoryBuffer {
public:
    using VectorXT = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    using MatrixXT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

    ObsHistoryBuffer(){};
    ObsHistoryBuffer(int obs_dim, int history_len)
        : obs_dim_(obs_dim), history_len_(history_len) {
        buffer_.clear();
    }

    void reset(const VectorXT* init_obs = nullptr) {
        buffer_.clear();
        if (init_obs != nullptr) {
            assert(init_obs->size() == obs_dim_);
            for (int i = 0; i < history_len_; ++i) {
                buffer_.emplace_back(*init_obs);
            }
        }
    }

    void append(const VectorXT& obs) {
        assert(obs.size() == obs_dim_ && "obs shape mismatch");
        if (buffer_.size() >= history_len_) {
            buffer_.pop_front();
        }
        buffer_.emplace_back(obs);
    }

    bool isReady() const {
        return buffer_.size() == history_len_;
    }

    VectorXT get() const {
        assert(isReady());
        VectorXT result(obs_dim_ * history_len_);
        for (int i = 0; i < history_len_; ++i) {
            result.segment(i * obs_dim_, obs_dim_) = buffer_[history_len_ - 1 - i];
        }
        return result;
    }

private:
    int obs_dim_;
    int history_len_;
    std::deque<VectorXT> buffer_;
};

class NetController
{
public:
    NetController(std::string config_file);
    NetController();
    void set_cmd(Eigen::VectorXd cmd);
    void set_observation(Eigen::Vector3d ang_vel, Eigen::Vector4d quat, Eigen::VectorXd q, Eigen::VectorXd dq);
    void compute_pos_desire();
    Eigen::VectorXd get_desire_pos(){return pos_desire_;}
    void test();
    void change_model(int model_index);
    int num_models() const { return static_cast<int>(modelList_.size()); }
private:
    int num_dofs_;
    int num_obs_;
    int num_history_;
    double action_scale_;
    double ang_vel_scale_;
    double dof_pos_scale_;
    double dof_vel_scale_;
    int model_index_;
    std::string recovery_policy_;
    Eigen::VectorXd cmd_scale_;
    Eigen::VectorXd qj_;
    Eigen::VectorXd dqj_;
    Eigen::VectorXd action_;
    Eigen::VectorXd default_angles_stand_;
    Eigen::VectorXd pos_desire_;
    Eigen::VectorXd obs_;
    Eigen::VectorXd cmd_;
    torch::jit::script::Module module_;
    ObsHistoryBuffer<double> obs_buffer_;
    std::vector<std::string> modelList_;

    
};
