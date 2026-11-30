# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class Go2RecoveryCfg( LeggedRobotCfg ):
    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class control( LeggedRobotCfg.control ):
        control_type = 'P'
        stiffness = {'joint': 40.0}  # [N*m/rad]
        damping = {'joint': 1.0}     # [N*m*s/rad]
        action_scale = 0.25
        decimation = 4
        hip_reduction = 1.0

    class commands( LeggedRobotCfg.commands ):
        curriculum = True
        max_curriculum = 1.5
        num_commands = 4
        resampling_time = 1.5
        heading_command = True

        # Corresponds to the first non-zero terrain_proportions entry
        inplace_rot = False
        inplace_rot_ratio = 0.1
        # Corresponds to the last non-zero terrain_proportions entry
        straight_vel = False
        straight_vel_ratio = 0.7
        lin_vel_update_value = 0.1

        class ranges( LeggedRobotCfg.commands.ranges):
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            lin_vel_y = [-1.0, 1.0]   # min max [m/s]
            ang_vel_yaw = [-3.14, 3.14]    # min max [rad/s]
            heading = [-3.14, 3.14]

    class asset( LeggedRobotCfg.asset ):
        file = ['{LEGGED_GYM_ROOT_DIR}/resources/robots/go2_solid2/urdf/go2_solid2.urdf']
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf", "base", "arm", "board_1", "board_2", "nuc"]
        terminate_after_contacts_on = []
        privileged_contacts_on = ["base", "thigh", "calf"]
        self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter
        flip_visual_attachments = False # Some .obj meshes must be flipped from y-up to z-up

    class rewards( LeggedRobotCfg.rewards ):
        # DreamRiser should use the prone posture as reference
        class scales:
            termination = -0.0
            tracking_lin_vel = 0.
            tracking_ang_vel = 0.
            lin_vel_z = -0.
            ang_vel_xy = -0.
            orientation = -0.
            base_height = -0.0
            foot_clearance = -0.
            smoothness = -0.0
            feet_air_time =  0.0
            collision = -0.1
            feet_stumble = -0.0
            stand_still = -0.
            torques = -0.0
            dof_vel = -0.0
            hip_position = -0.
            dof_pos_limits = -10.0
            dof_vel_limits = -10.0
            torque_limits = -10.0
            base_uprightness = 3.
            target_posture = 4.
            orientation = -0.5

            # Contact Management
            foot_contact = 0.3

            # motion constraints
            ang_vel_limit = -0.1
            dof_acc = -2.5e-6
            dof_vel = -1e-2
            action_rate = -0.01
            torques = -5e-4

        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1. # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 0.30
        max_contact_force = 100. # forces above this value are penalized
        clearance_height_target = -0.20

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'trimesh'
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        horizontal_scale = 0.05 # [m]
        # terrain types: [smooth slope, rough slope, stairs, stairs ;
        # Middle normal terrains: discrete, dense_stumble, stepover, stepfield, sloped_stepfield (needs height adjustment);
        # Forward velocity offset (6): stairs, sloped_ramp, pallet3, k_rail, sloped_stepover, cross sloped stumble (no offset)]
        terrain_proportions = [0., 0., 0., 0.,  0., 0., 0.2, 0.2, 0.2,   0., 0., 0., 0.2, 0.2, 0.]

    class env( LeggedRobotCfg.env ):
        obs_with_feet_contact = False
        obs_with_leg_contact = False
        obs_with_head_contact = False
        num_one_step_observations = 45 + 4 * obs_with_feet_contact + 4 * obs_with_leg_contact + obs_with_head_contact

        history_length = 6
        obs_with_lidar = False
        num_observations = num_one_step_observations * history_length + 187 * obs_with_lidar

        # critic + estimator (also update estimate_calf in him_actor_critic)
        critic_with_leg_contact = True
        critic_with_head_contact = True
        num_one_step_privileged_obs = num_one_step_observations + 3 + 3 + critic_with_leg_contact*4 + critic_with_head_contact + 187
        num_privileged_obs = num_one_step_privileged_obs

        num_envs = 16
        episode_length_s = 3

class Go2RecoveryCfgPPO( LeggedRobotCfgPPO ):
    runner_class_name = 'HIMOnPolicyRunner'
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
    class runner( LeggedRobotCfgPPO.runner ):
        policy_class_name =  'HIMActorCritic'
        algorithm_class_name = 'HIMPPO'
        num_steps_per_env = 48 # per iteration
        max_iterations = 20000 # number of policy updates
        save_interval = 100
        run_name = ''
        experiment_name = 'rough_go2_recovery'
