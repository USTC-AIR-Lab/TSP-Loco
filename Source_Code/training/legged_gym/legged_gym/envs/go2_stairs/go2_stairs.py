# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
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
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from time import time
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
# from torch.tensor import Tensor
from typing import Tuple, Dict

from legged_gym.utils.math import wrap_to_pi
from legged_gym.utils.helpers import class_to_dict
from legged_gym.envs import LeggedRobot
from legged_gym import LEGGED_GYM_ROOT_DIR
from .go2_stairs_config import Go2StairsCfg
from legged_gym.utils.manuscript_commands import apply_manuscript_commands
from legged_gym.utils.terrain3 import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float

class GO2_Stairs(LeggedRobot):
    cfg : Go2StairsCfg
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    def create_sim(self):
        """ Creates simulation, terrain and evironments
        """
        self.up_axis_idx = 2 # 2 for z, 1 for y -> adapt gravity accordingly
        self.sim = self.gym.create_sim(self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params)
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type in ['heightfield', 'trimesh']:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs, self.gym, self.sim)
        if mesh_type=='plane':
            self._create_ground_plane()
        elif mesh_type=='heightfield':
            self._create_heightfield()
        elif mesh_type=='trimesh':
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError("Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]")
        self._create_envs()

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
        if self.cfg.domain_rand.joint_disturbance:
            self.cfg.domain_rand.joint_disturbance_interval = np.ceil(self.cfg.domain_rand.joint_disturbance_interval_s / self.dt)

    def _post_physics_step_callback(self):
        """ Callback called before computing terminations, rewards, and observations
            Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        # 
        env_ids = (self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)
        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.5*wrap_to_pi(self.commands[:, 3] - heading), -2., 2.)

        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and  (self.common_step_counter % self.cfg.domain_rand.push_interval == 0):
            self._push_robots()
        if self.cfg.domain_rand.disturbance and (self.common_step_counter % self.cfg.domain_rand.disturbance_interval == 0):
            self._disturbance_robots()
        if self.cfg.domain_rand.joint_disturbance and (self.common_step_counter % self.cfg.domain_rand.joint_disturbance_interval == 0):
            self._push_joints()

    def _push_joints(self):
        """ Random pushes the robots. Emulates an impulse by setting a randomized base velocity. 
        """
        # Joint indices
        hip_ids   = torch.tensor([0, 3, 6, 9],  device=self.device, dtype=torch.long)
        thigh_ids = torch.tensor([1, 4, 7, 10], device=self.device, dtype=torch.long)
        calf_ids  = torch.tensor([2, 5, 8, 11], device=self.device, dtype=torch.long)

        # Raw joint ranges
        ranges = {
            "thigh": (-1.04, 4.18),
            "calf":  (-2.69, -0.91),
        }

        # Compute middle 80% range
        def mid80(low, high):
            span = high - low
            return low + 0.1 * span, high - 0.1 * span

        thigh_low, thigh_high = mid80(*ranges["thigh"])
        calf_low,  calf_high  = mid80(*ranges["calf"])

        # Build lower/upper tensors, covering thigh & calf only
        lower = torch.empty(self.num_dof, device=self.device)
        upper = torch.empty_like(lower)

        lower[thigh_ids] = thigh_low
        upper[thigh_ids] = thigh_high
        lower[calf_ids]  = calf_low
        upper[calf_ids]  = calf_high

        # Hip joints not randomized: use default values
        # Random matrix valid only for thigh & calf; other entries are irrelevant
        rand = torch_rand_float(0.0, 1.0, (self.num_envs, self.num_dof), device=self.device)

        # Write random values for thigh & calf
        self.dof_pos[:, thigh_ids] = lower[thigh_ids] + (upper[thigh_ids] - lower[thigh_ids]) * rand[:, thigh_ids]
        self.dof_pos[:, calf_ids]  = lower[calf_ids]  + (upper[calf_ids]  - lower[calf_ids])  * rand[:, calf_ids]

        # Zero out velocities
        self.dof_vel= torch_rand_float(-1, 1, (self.num_envs, self.num_dof), device=self.device) 

        # Sync to physics simulation
        env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    # terrain types: [smooth slope, rough slope, stairs up, stairs down ;
    # dense_stumble_without_platform, dense_stumble, discrete, sloped stumble, 
    # stepover, stepfield, sloped_box, sloped_stepover, cross sloped stumble]
     
    def _resample_commands(self, env_ids):
        self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["lin_vel_y"][0], self.command_ranges["lin_vel_y"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        
        # env_ids for the last 5 terrains
        positive_vel_envs_low_boarder = self.cfg.env.num_envs * (
            1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 6)) # 5+1
        )
        
        # Last 5 terrains: keep only x-axis linear velocity; smaller y-axis velocity
        if any(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 6)):

            mask = (env_ids >= positive_vel_envs_low_boarder)
            straight_vel_env_ids = env_ids[mask]
            
            self.commands[straight_vel_env_ids, 0] = torch_rand_float(-0.4, self.command_ranges["lin_vel_x"][1], (len(straight_vel_env_ids), 1), device=self.device).squeeze(1)
            self.commands[straight_vel_env_ids, 1] = torch_rand_float(-0.25, 0.25, (len(straight_vel_env_ids), 1), device=self.device).squeeze(1) #
            self.commands[straight_vel_env_ids, 2:] = 0. 
            
        # stairs (-6), sloped_stepfield (-7), stepfield (-8) terrains require more negative velocity
        if self.cfg.terrain.terrain_proportions[-6] or self.cfg.terrain.terrain_proportions[-7] or self.cfg.terrain.terrain_proportions[-8]:    
            # Boundary for the first -8 terrains
            stepfield_lower = self.cfg.env.num_envs * (
                1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 9))
            )
            negative_vel_mask = (env_ids >= stepfield_lower) & (env_ids < positive_vel_envs_low_boarder) 
            negative_vel_env_ids = env_ids[negative_vel_mask]
            self.commands[negative_vel_env_ids, 0] = torch_rand_float(-self.command_ranges["lin_vel_x"][1], 0.4, (len(negative_vel_env_ids), 1), device=self.device).squeeze(1)
            
        # dense_stumble without platform [5]: rotation only
        if self.cfg.terrain.terrain_proportions[5]:
            dense_stumble_lower = self.cfg.env.num_envs * (sum(self.cfg.terrain.terrain_proportions[i] for i in range(0, 5)))
            dense_stumble_upper = self.cfg.env.num_envs * (sum(self.cfg.terrain.terrain_proportions[i] for i in range(0, 6)))
            rotation_vel_mask = (env_ids >= dense_stumble_lower) & (env_ids < dense_stumble_upper) 
            rotation_vel_env_ids = env_ids[rotation_vel_mask]
            # xy velocity
            self.commands[rotation_vel_env_ids, :2] = torch_rand_float(-0.4, 0.4, (len(rotation_vel_env_ids), 2), device=self.device).squeeze(1)
            if self.cfg.commands.heading_command:
                self.commands[rotation_vel_env_ids, 3] = torch_rand_float(self.command_ranges["heading"][0], self.command_ranges["heading"][1], (len(rotation_vel_env_ids), 1), device=self.device).squeeze(1)
            else:
                self.commands[rotation_vel_env_ids, 2] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(rotation_vel_env_ids), 1), device=self.device).squeeze(1)
        
        # set small commands to zero
        self.commands[env_ids, :2] *= (torch.norm(self.commands[env_ids, :2], dim=1) > 0.2).unsqueeze(1)
        apply_manuscript_commands(self, env_ids)    
        
    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        
        # Use reward as criterion for in-place rotation
        # dense_stumble without platform [5]: rotation only
        if self.cfg.terrain.terrain_proportions[5]:
            dense_stumble_lower = self.cfg.env.num_envs * (sum(self.cfg.terrain.terrain_proportions[i] for i in range(0, 5)))
            dense_stumble_upper = self.cfg.env.num_envs * (sum(self.cfg.terrain.terrain_proportions[i] for i in range(0, 6)))
            rotation_vel_mask = (env_ids >= dense_stumble_lower) & (env_ids < dense_stumble_upper) 
            rotation_vel_env_ids = env_ids[rotation_vel_mask]
            normal_vel_mask = ~rotation_vel_mask
            normal_vel_env_ids = env_ids[normal_vel_mask]
            # rotation vel （ang vel）
            inplace_vel_move_up = (torch.mean(self.episode_sums["tracking_ang_vel"][rotation_vel_env_ids]) / self.max_episode_length > 0.8 * self.reward_scales["tracking_ang_vel"])
            inplace_vel_move_down = (torch.mean(self.episode_sums["tracking_ang_vel"][rotation_vel_env_ids]) / self.max_episode_length < 0.5 * self.reward_scales["tracking_ang_vel"])
            self.terrain_levels[rotation_vel_env_ids] += 1 * inplace_vel_move_up - 1 * inplace_vel_move_down
            
            # normal vel 
            distance = torch.norm(self.root_states[normal_vel_env_ids, :2] - self.env_origins[normal_vel_env_ids, :2], dim=1)
            # robots that walked far enough progress to harder terains
            move_up = distance > self.terrain.env_length / 2
            # robots that walked less than half of their required distance go to simpler terrains
            move_down = (distance < torch.norm(self.commands[normal_vel_env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
            self.terrain_levels[normal_vel_env_ids] += 1 * move_up - 1 * move_down        
            
        # Legacy code unchanged
        else:   
            distance = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
            # robots that walked far enough progress to harder terains
            move_up = distance > self.terrain.env_length / 2
            # robots that walked less than half of their required distance go to simpler terrains
            move_down = (distance < torch.norm(self.commands[env_ids, :2], dim=1)*self.max_episode_length_s*0.5) * ~move_up
            self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]


    def _reset_root_states(self, env_ids):
        """ Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            self.root_states[env_ids, 0] += torch_rand_float(-0.4, 0.4, (len(env_ids), 1), device=self.device).squeeze(1)
            self.root_states[env_ids, 1] += torch_rand_float(-1., 1., (len(env_ids), 1), device=self.device).squeeze(1) 
            #self.root_states[env_ids, :2] += torch_rand_float(-1., 1., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-0.5, 0.5, (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel

        # Terrains -2 to -6 (five terrains): shift x-axis initial position
        upper = self.cfg.env.num_envs * (
            1 - self.cfg.terrain.terrain_proportions[-1]
        )
        lower = self.cfg.env.num_envs * (
            1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 7))
        )        
        # Move initial position for terrains -2 to -6
        if any(self.cfg.terrain.terrain_proportions[-i] for i in range(2, 7)):

            mask = (env_ids >= lower) & (env_ids < upper) 
            x_shift_env_ids_list = env_ids[mask]
            # pos x = [0.01, 1.01]
            self.root_states[x_shift_env_ids_list, 0] -= (self.cfg.terrain.terrain_width/2 - 0.41)
            self.root_states[x_shift_env_ids_list, 2] -= self.env_origins[x_shift_env_ids_list, 2]
            self.root_states[x_shift_env_ids_list, 10:13] = 0.0
        
        # -1: zero initial angular velocity
        if self.cfg.terrain.terrain_proportions[-1]: # cross_sloped_stumble: zero angular velocity
            mask = (env_ids >= upper)
            cross_sloped_stumble_env_ids_list = env_ids[mask]
            self.root_states[cross_sloped_stumble_env_ids_list, 10:13] = 0.0 
            
        # sloped_stepfield(-7): adjust initial height
        if self.cfg.terrain.terrain_proportions[-7]: 
            sloped_stepfield_lower = self.cfg.env.num_envs * (
                1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 8))
            )  
            sloped_stepfield_mask = (env_ids >= sloped_stepfield_lower) & (env_ids < lower) 
            sloped_stepfield_env_ids_list = env_ids[sloped_stepfield_mask]
            # pos z
            self.root_states[sloped_stepfield_env_ids_list, 2] += 0.6211657    
            
        # stairs(-6): rotate initial yaw by 180 degrees
        if self.cfg.terrain.terrain_proportions[-6]:
            stairs_lower = self.cfg.env.num_envs * (
                1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 7))
            )  
            stairs_upper = self.cfg.env.num_envs * (
                1 - sum(self.cfg.terrain.terrain_proportions[-i] for i in range(1, 6))
            )  
            stairs_mask = (env_ids >= stairs_lower) & (env_ids < stairs_upper) 
            stairs_env_ids_list = env_ids[stairs_mask]
            self.root_states[stairs_env_ids_list, 3:7] = torch.tensor([0.,0.,1.,0.],device=self.device).repeat(len(stairs_env_ids_list), 1)
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
        
    def check_termination(self):
        """ Check if environments need to be reset
        """
        self.reset_buf = torch.any(torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1., dim=1)
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        self.reset_buf |= self.time_out_buf
        #self.reset_buf = torch.zeros_like(self.reset_buf)
        self.gravity_buf = self.projected_gravity[:, 2] > 0.5
        self.reset_buf |= self.gravity_buf
    
    # actor obs 
    def compute_observations(self):
        """ Computes observations
        """
        if self.cfg.env.obs_with_head_contact:
            current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                        self.base_ang_vel  * self.obs_scales.ang_vel,
                                        self.projected_gravity,
                                        #self.head_contact_bool.unsqueeze(-1), #1
                                        torch.any(self.head_contact_bool,dim=1).unsqueeze(1),
                                        (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                        self.dof_vel * self.obs_scales.dof_vel,
                                        self.actions
                                        ),dim=-1)    
        else:
            if self.cfg.env.obs_with_feet_contact:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                #self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)    
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)           
            else:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                #self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)                   
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)
        # add noise if needed
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec[:self.num_one_step_obs]
            
        current_obs = torch.cat((current_obs, self.base_lin_vel * self.obs_scales.lin_vel, self.disturbance[:, 0, :]), dim=-1)
        
        if self.cfg.env.critic_with_leg_contact:
            current_obs = torch.cat((current_obs, torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool)), dim=-1)
        if self.cfg.env.critic_with_head_contact:
            current_obs = torch.cat((current_obs, torch.any(self.head_contact_bool,dim=1).unsqueeze(1)), dim=-1)
        
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements 
            heights += (2 * torch.rand_like(heights) - 1) * self.noise_scale_vec[self.num_one_step_obs:(self.num_one_step_obs+187)]
            current_obs = torch.cat((current_obs, heights), dim=-1)
        
        self.proprioceptive_obs_buf = torch.cat((current_obs[:, :self.num_one_step_obs], self.proprioceptive_obs_buf[:, :-self.num_one_step_obs]), dim=-1)
        if self.cfg.env.obs_with_lidar:
            self.obs_buf = torch.cat((self.proprioceptive_obs_buf, heights), dim=-1)
        else:
            self.obs_buf = self.proprioceptive_obs_buf
            
        self.privileged_obs_buf = torch.cat((current_obs[:, :self.num_one_step_privileged_obs], self.privileged_obs_buf[:, :-self.num_one_step_privileged_obs]), dim=-1)

    def get_current_obs(self):
        if self.cfg.env.obs_with_head_contact:
            current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                        self.base_ang_vel  * self.obs_scales.ang_vel,
                                        self.projected_gravity,
                                        #self.head_contact_bool.unsqueeze(-1), #1
                                        torch.any(self.head_contact_bool,dim=1).unsqueeze(1),
                                        (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                        self.dof_vel * self.obs_scales.dof_vel,
                                        self.actions
                                        ),dim=-1)    
        else:
            if self.cfg.env.obs_with_feet_contact:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                # self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)    
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)           
            else:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                #self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)                   
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)
        # add noise if needed
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec[:self.num_one_step_obs]
            
        current_obs = torch.cat((current_obs, self.base_lin_vel * self.obs_scales.lin_vel, self.disturbance[:, 0, :]), dim=-1)
        
        if self.cfg.env.critic_with_leg_contact:
            current_obs = torch.cat((current_obs, torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool)), dim=-1)
        if self.cfg.env.critic_with_head_contact:
            current_obs = torch.cat((current_obs, torch.any(self.head_contact_bool,dim=1).unsqueeze(1)), dim=-1)
               
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements 
            heights += (2 * torch.rand_like(heights) - 1) * self.noise_scale_vec[self.num_one_step_obs:(self.num_one_step_obs+187)]
            current_obs = torch.cat((current_obs, heights), dim=-1)
            
        return current_obs
        
    def compute_termination_observations(self, env_ids):
        """ Computes observations
        """
        if self.cfg.env.obs_with_head_contact:
            current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                        self.base_ang_vel  * self.obs_scales.ang_vel,
                                        self.projected_gravity,
                                        #self.head_contact_bool.unsqueeze(-1), #1
                                        torch.any(self.head_contact_bool,dim=1).unsqueeze(1),
                                        (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                        self.dof_vel * self.obs_scales.dof_vel,
                                        self.actions
                                        ),dim=-1)    
        else:
            if self.cfg.env.obs_with_feet_contact:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                #self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)    
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                self.feet_contact_bool, #4
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)           
            else:
                if self.cfg.env.obs_with_leg_contact:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                #self.calf_contact_bool, #4
                                                torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool),
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)                   
                else:
                    current_obs = torch.cat((   self.commands[:, :3] * self.commands_scale,
                                                self.base_ang_vel  * self.obs_scales.ang_vel,
                                                self.projected_gravity,
                                                (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos,
                                                self.dof_vel * self.obs_scales.dof_vel,
                                                self.actions
                                                ),dim=-1)
        # add noise if needed
        if self.add_noise:
            current_obs += (2 * torch.rand_like(current_obs) - 1) * self.noise_scale_vec[:self.num_one_step_obs]
            
        current_obs = torch.cat((current_obs, self.base_lin_vel * self.obs_scales.lin_vel, self.disturbance[:, 0, :]), dim=-1)
        
        if self.cfg.env.critic_with_leg_contact:
            current_obs = torch.cat((current_obs, torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool)), dim=-1)
        if self.cfg.env.critic_with_head_contact:
            current_obs = torch.cat((current_obs, torch.any(self.head_contact_bool,dim=1).unsqueeze(1)), dim=-1)
            
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements 
            heights += (2 * torch.rand_like(heights) - 1) * self.noise_scale_vec[self.num_one_step_obs:(self.num_one_step_obs+187)]
            current_obs = torch.cat((current_obs, heights), dim=-1)
        
        # return termination privileged obs
        return torch.cat((current_obs[:, :self.num_one_step_privileged_obs], self.privileged_obs_buf[:, :-self.num_one_step_privileged_obs]), dim=-1)[env_ids]
        
    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        # noise_vec = torch.zeros_like(self.obs_buf[0])\
        if self.cfg.terrain.measure_heights:
            noise_vec = torch.zeros(self.num_one_step_obs + 187, device=self.device)
        else:
            noise_vec = torch.zeros(self.num_one_step_obs, device=self.device)
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        
        if self.cfg.env.obs_with_head_contact:
            noise_vec[0:3] = 0. # commands
            noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
            noise_vec[6:9] = noise_scales.gravity * noise_level
            noise_vec[9:10] = 0. # feet_contact_bool
            noise_vec[10:(10 + self.num_dof)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
            noise_vec[(10 + self.num_dof):(10 + 2 * self.num_dof)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
            noise_vec[(10 + 2 * self.num_dof):(self.num_one_step_obs)] = 0. # previous actions   
        else:
            if self.cfg.env.obs_with_feet_contact:
                if self.cfg.env.obs_with_leg_contact:
                    noise_vec[0:3] = 0. # commands
                    noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
                    noise_vec[6:9] = noise_scales.gravity * noise_level
                    noise_vec[9:17] = 0. # feet_contact_bool and calf_contact_bool
                    noise_vec[17:(17 + self.num_dof)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
                    noise_vec[(17 + self.num_dof):(17 + 2 * self.num_dof)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
                    noise_vec[(17 + 2 * self.num_dof):(self.num_one_step_obs)] = 0. # previous actions    
                else:
                    noise_vec[0:3] = 0. # commands
                    noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
                    noise_vec[6:9] = noise_scales.gravity * noise_level
                    noise_vec[9:13] = 0. # feet_contact_bool
                    noise_vec[13:(13 + self.num_dof)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
                    noise_vec[(13 + self.num_dof):(13 + 2 * self.num_dof)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
                    noise_vec[(13 + 2 * self.num_dof):(self.num_one_step_obs)] = 0. # previous actions       
            else:
                if self.cfg.env.obs_with_leg_contact:
                    noise_vec[0:3] = 0. # commands
                    noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
                    noise_vec[6:9] = noise_scales.gravity * noise_level
                    noise_vec[9:13] = 0. # calf_contact_bool
                    noise_vec[13:(13 + self.num_dof)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
                    noise_vec[(13 + self.num_dof):(13 + 2 * self.num_dof)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
                    noise_vec[(13 + 2 * self.num_dof):(self.num_one_step_obs)] = 0. # previous actions   
                else:
                    noise_vec[0:3] = 0. # commands
                    noise_vec[3:6] = noise_scales.ang_vel * noise_level * self.obs_scales.ang_vel
                    noise_vec[6:9] = noise_scales.gravity * noise_level
                    noise_vec[9:(9 + self.num_dof)] = noise_scales.dof_pos * noise_level * self.obs_scales.dof_pos
                    noise_vec[(9 + self.num_dof):(9 + 2 * self.num_dof)] = noise_scales.dof_vel * noise_level * self.obs_scales.dof_vel
                    noise_vec[(9 + 2 * self.num_dof):(self.num_one_step_obs)] = 0. # previous actions
        
        if self.cfg.terrain.measure_heights:
            noise_vec[(self.num_one_step_obs):(self.num_one_step_obs + 187)] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements

        return noise_vec
    

    def reset_idx(self, env_ids):
        """ Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
            self.update_command_curriculum(env_ids)
        
        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        self._resample_commands(env_ids)

        # reset buffers
        self.last_actions[env_ids] = 0.
        self.last_last_actions[env_ids] = 0.
        self.last_dof_vel[env_ids] = 0.
        self.feet_air_time[env_ids] = 0.
        self.reset_buf[env_ids] = 1

        # update height measurements
        if self.cfg.terrain.measure_heights:
            self.measured_heights = self._get_heights()
        
         #reset randomized prop
        if self.cfg.domain_rand.randomize_kp:
            self.Kp_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kp_range[0], self.cfg.domain_rand.kp_range[1], (len(env_ids), 1), device=self.device)
        if self.cfg.domain_rand.randomize_kd:
            self.Kd_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.kd_range[0], self.cfg.domain_rand.kd_range[1], (len(env_ids), 1), device=self.device)
        if self.cfg.domain_rand.randomize_motor_strength:
            self.motor_strength_factors[env_ids] = torch_rand_float(self.cfg.domain_rand.motor_strength_range[0], self.cfg.domain_rand.motor_strength_range[1], (len(env_ids), 1), device=self.device)
        self.refresh_actor_rigid_shape_props(env_ids)
        
        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]['rew_' + key] = torch.mean(self.episode_sums[key][env_ids] / torch.clip(self.episode_length_buf[env_ids], min=1) / self.dt)
            self.episode_sums[key][env_ids] = 0.
        # log additional curriculum info
        if self.cfg.terrain.curriculum:
            self.extras["episode"]["terrain_level"] = torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

        self.episode_length_buf[env_ids] = 0
        
    ### Modified base_height calculation to fix URDF height reading issue.
    def _get_mean_feet_height(self): # urdf terrain: base height minus average height of contact feet
        mean_feet_height = self._get_feet_heights()[self.feet_contact_bool].mean()
        mean_feet_height = torch.where(
            torch.isnan(mean_feet_height),
            torch.tensor(self._get_feet_heights().mean(), device=self.device),
            mean_feet_height
        )
        return mean_feet_height
    
    def _reward_base_height(self):
        # Penalize base height away from target
        base_height = self._get_base_heights() - self._get_mean_feet_height()
        return torch.square(base_height - self.cfg.rewards.base_height_target)
