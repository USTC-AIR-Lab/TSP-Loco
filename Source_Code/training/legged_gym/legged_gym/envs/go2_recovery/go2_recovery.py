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
from .go2_recovery_config import Go2RecoveryCfg
from legged_gym.utils.terrain2 import Terrain
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi, torch_rand_sqrt_float

import torch, math
from isaacgym.torch_utils import quat_mul

def quat_from_axis_angle(axis: torch.Tensor,
                        angle: torch.Tensor) -> torch.Tensor:
    """
    axis : (..., 3) normalized
    angle: (...)    radians
    returns shape (..., 4), layout (x,y,z,w)
    """
    half = angle * 0.5
    sin_h = torch.sin(half)[..., None]           # (..., 1)
    cos_h = torch.cos(half)[..., None]
    return torch.cat((axis * sin_h, cos_h), dim=-1)

def random_upside_down_quats(n, *, device="cuda", z_min=0.2):
    """
    Generate n upside-down poses such that g_z in body frame ∈ [z_min, 1].
    Returns (n,4) quaternions in (x,y,z,w) order.
    """
    if not isinstance(n, int):
        n = int(n)

    # 1. 180 deg flip around X axis
    q_flip = torch.tensor([1., 0., 0., 0.], device=device).repeat(n, 1)

    # 2. random yaw
    yaw = torch.rand(n, device=device) * 2*math.pi - math.pi
    q_yaw = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw),
                         torch.sin(yaw*0.5), torch.cos(yaw*0.5)], dim=-1)

    # 3. random tilt angle θ such that cosθ = g_z ∈ [z_min, 1]
    cos_theta = torch.rand(n, device=device) * (1 - z_min) + z_min          # g_z
    sin_theta = torch.sqrt(1 - cos_theta**2)

    #    sin(θ/2) and cos(θ/2)
    sin_half = torch.sqrt((1 - cos_theta) * 0.5)    # shape (n,)
    cos_half = torch.sqrt((1 + cos_theta) * 0.5)

    #    random horizontal tilt axis
    phi = torch.rand(n, device=device) * 2*math.pi
    axis = torch.stack([torch.cos(phi), torch.sin(phi), torch.zeros_like(phi)], dim=-1)

    #    tilt quaternion
    q_tilt = torch.cat([axis * sin_half[:, None],   # x,y,z
                        cos_half[:, None]], dim=-1) # w

    # 4. combine
    return quat_mul(q_tilt, quat_mul(q_yaw, q_flip))

class GO2_Recovery(LeggedRobot):
    cfg : Go2RecoveryCfg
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

        
    def _create_envs(self):
        """
        Creates environments:
        1. loads one or more robot URDF/MJCF assets
        2. For each environment
            2.1 creates the environment,
            2.2 calls DOF and Rigid shape properties callbacks,
            2.3 creates actor with these properties and adds them to the env
        3. Store indices of different bodies of the robot
        """

        # ---------- 0. cfg may contain a single string; normalize to list ----------
        asset_files_cfg = self.cfg.asset.file
        if not isinstance(asset_files_cfg, (list, tuple)):
            asset_files_cfg = [asset_files_cfg]

        # ---------- 1. Build AssetOptions (keep original logic) ----------
        asset_opts = gymapi.AssetOptions()
        asset_opts.default_dof_drive_mode        = self.cfg.asset.default_dof_drive_mode
        asset_opts.collapse_fixed_joints         = self.cfg.asset.collapse_fixed_joints
        asset_opts.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_opts.flip_visual_attachments       = self.cfg.asset.flip_visual_attachments
        asset_opts.fix_base_link                 = self.cfg.asset.fix_base_link
        asset_opts.density                       = self.cfg.asset.density
        asset_opts.angular_damping               = self.cfg.asset.angular_damping
        asset_opts.linear_damping                = self.cfg.asset.linear_damping
        asset_opts.max_angular_velocity          = self.cfg.asset.max_angular_velocity
        asset_opts.max_linear_velocity           = self.cfg.asset.max_linear_velocity
        asset_opts.armature                      = self.cfg.asset.armature
        asset_opts.thickness                     = self.cfg.asset.thickness
        asset_opts.disable_gravity               = self.cfg.asset.disable_gravity

        # ---------- 2. Load all URDFs ----------
        self.asset_handles     = []
        dof_counts             = []
        rigid_shape_props_list = []
        dof_props_list         = []

        for f in asset_files_cfg:
            asset_path  = f.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            asset_root  = os.path.dirname(asset_path)
            asset_file  = os.path.basename(asset_path)
            asset       = self.gym.load_asset(self.sim, asset_root, asset_file, asset_opts)

            self.asset_handles.append(asset)
            dof_counts.append(self.gym.get_asset_dof_count(asset))
            rigid_shape_props_list.append(self.gym.get_asset_rigid_shape_properties(asset))
            dof_props_list.append(self.gym.get_asset_dof_properties(asset))

        # ---------- 3. Verify DOF counts match across all URDFs ----------
        if len(set(dof_counts)) != 1:
            raise ValueError(f"All URDFs must have the same DOF count, got {dof_counts}")
        self.num_dof   = dof_counts[0]
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.asset_handles[0])

        # ---------- 4. Save shared metadata (first asset is sufficient) ----------
        body_names  = self.gym.get_asset_rigid_body_names(self.asset_handles[0])
        self.dof_names = self.gym.get_asset_dof_names(self.asset_handles[0])
        self.num_bodies = len(body_names)
        self.num_dofs   = len(self.dof_names)
        feet_names = [n for n in body_names if self.cfg.asset.foot_name in n]
        penalized_contact_names = [n for name in self.cfg.asset.penalize_contacts_on
                                for n in body_names if name in n]
        termination_contact_names = [n for name in self.cfg.asset.terminate_after_contacts_on
                                    for n in body_names if name in n]

        # ---------- 5. Pre-allocate tensors ----------
        self.default_rigid_body_mass = torch.zeros(self.num_bodies, dtype=torch.float,
                                                device=self.device, requires_grad=False)
        base_init_state_list = (self.cfg.init_state.pos + self.cfg.init_state.rot +
                                self.cfg.init_state.lin_vel + self.cfg.init_state.ang_vel)
        self.base_init_state = to_torch(base_init_state_list, device=self.device,
                                        requires_grad=False)
        self._get_env_origins()
        env_lower = gymapi.Vec3(0., 0., 0.)
        env_upper = gymapi.Vec3(0., 0., 0.)
        self.envs, self.actor_handles = [], []
        self.env_asset_ids = torch.empty(self.num_envs, dtype=torch.long,
                                        device=self.device, requires_grad=False)

        # ------- Optional: payload / com randomization -------
        self.payload         = torch.zeros(self.num_envs, 1, dtype=torch.float,
                                        device=self.device, requires_grad=False)
        self.com_displacement = torch.zeros(self.num_envs, 3, dtype=torch.float,
                                            device=self.device, requires_grad=False)
        if self.cfg.domain_rand.randomize_payload_mass:
            self.payload = torch_rand_float(*self.cfg.domain_rand.payload_mass_range,
                                            (self.num_envs, 1), device=self.device)
        if self.cfg.domain_rand.randomize_com_displacement:
            self.com_displacement = torch_rand_float(*self.cfg.domain_rand.com_displacement_range,
                                                    (self.num_envs, 3), device=self.device)

        # ---------- 6. Create all envs ----------
        start_pose = gymapi.Transform()
        for i in range(self.num_envs):

            # 6.0 Select which robot (random here; can be changed to fixed mapping)
            asset_id     = np.random.choice(len(self.asset_handles))
            robot_asset  = self.asset_handles[asset_id]
            dof_props_asset   = dof_props_list[asset_id]
            rigid_shape_props_asset = rigid_shape_props_list[asset_id]
            self.env_asset_ids[i] = asset_id

            # 6.1 Create env
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper,
                                            int(np.sqrt(self.num_envs)))
            # Random xy offset
            pos = self.env_origins[i].clone()
            pos[:2] += torch_rand_float(-1., 1., (2, 1), device=self.device).squeeze(1)
            start_pose.p = gymapi.Vec3(*pos)

            # 6.2 Apply asset-specific rigid body / DOF properties
            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)

            actor_handle = self.gym.create_actor(env_handle, robot_asset, start_pose,
                                                f"{self.cfg.asset.name}_{asset_id}", i,
                                                self.cfg.asset.self_collisions, 0)
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, actor_handle, dof_props)

            # 6.3 Mass randomization
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, actor_handle)
            if i == 0:
                for j, bp in enumerate(body_props):
                    self.default_rigid_body_mass[j] = bp.mass
            body_props = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(env_handle, actor_handle,
                                                    body_props, recomputeInertia=True)

            # 6.4 Save handles
            self.envs.append(env_handle)
            self.actor_handles.append(actor_handle)


            self.feet_indices = torch.zeros(len(feet_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(feet_names)):
                self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], feet_names[i])

            # # FL_thigh 2; FR_thigh 6; RL_thigh 12; RR_thigh 16; FL_calf 3; FR_calf 7; RL_calf 13; RR_calf 17; base 0; arm 19；board_1 20; board_2 21; nuc 22
            self.penalised_contact_indices = torch.zeros(len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(penalized_contact_names)):
                self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], penalized_contact_names[i])

            self.termination_contact_indices = torch.zeros(len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(termination_contact_names)):
                self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], termination_contact_names[i])

            calf_contact_on = ["calf"]
            calf_contact_names = []
            for name in calf_contact_on:
                calf_contact_names.extend([s for s in body_names if name in s])
            self.calf_contact_indices = torch.zeros(len(calf_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(calf_contact_names)):
                self.calf_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], calf_contact_names[i]) 
                
            thigh_contact_on = ["thigh"]
            thigh_contact_names = []
            for name in thigh_contact_on:
                thigh_contact_names.extend([s for s in body_names if name in s])
            self.thigh_contact_indices = torch.zeros(len(thigh_contact_names), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(thigh_contact_names)):
                self.thigh_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], thigh_contact_names[i]) 
                
            head_contact_name = ["Head_upper", "Head_lower"]
            self.head_contact_indices = torch.zeros(len(head_contact_name), dtype=torch.long, device=self.device, requires_grad=False)
            for i in range(len(head_contact_name)):
                self.head_contact_indices[i] = self.gym.find_actor_rigid_body_handle(self.envs[0], self.actor_handles[0], head_contact_name[i]) 

    # terrain types: [smooth slope, rough slope, x, discrete ;
    # Middle normal terrains: dense_stumble_without_platform, dense_stumble, stepover, stepfield, sloped_stepfield (needs height adjustment);
    # Forward velocity offset (6): stairs, sloped_ramp, pallet3, k_rail, sloped_stepover, cross sloped stumble (no offset)]

    def check_termination(self):
        """ Check if environments need to be reset
        """
        self.time_out_buf = self.episode_length_buf > self.max_episode_length # no terminal reward for time-outs
        self.reset_buf = self.time_out_buf
     
    def _update_terrain_curriculum(self, env_ids):
        """ Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return
        
        # robots that walked far enough progress to harder terains
        move_up = self.projected_gravity[env_ids, 2] < -0.5
        # robots that walked less than half of their required distance go to simpler terrains
        move_down = self.projected_gravity[env_ids, 2] > 0.
        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        
        # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(self.terrain_levels[env_ids]>=self.max_terrain_level,
                                                torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
                                                torch.clip(self.terrain_levels[env_ids], 0)) # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[self.terrain_levels[env_ids], self.terrain_types[env_ids]]
        
    def _reset_dofs(self, env_ids):
        """Reset DOF positions/velocities for selected envs.
        Positions are sampled uniformly inside the **middle 80 %** of
        the specified joint limits; velocities set to zero.

        Args:
            env_ids (torch.Tensor): 1-D tensor of environment indices (dtype=int64)
        """
        # 1. Define indices of 3 joint types within 12 DOFs
        hip_ids   = torch.tensor([0, 3, 6, 9],  device=self.device, dtype=torch.long)
        thigh_ids = torch.tensor([1, 4, 7, 10], device=self.device, dtype=torch.long)
        calf_ids  = torch.tensor([2, 5, 8, 11], device=self.device, dtype=torch.long)

        # 2. Define raw joint motion ranges
        ranges = {
            "hip":   (-0.4,   0.4),
            "thigh": (-1.04,  4.18),
            "calf":  (-2.69, -0.91),
        }

        # 3. Compute lower/upper bounds for middle 80%
        def mid80(low, high):
            span = high - low
            return low + 0.1 * span, high - 0.1 * span

        hip_low,   hip_high   = mid80(*ranges["hip"])
        thigh_low, thigh_high = mid80(*ranges["thigh"])
        calf_low,  calf_high  = mid80(*ranges["calf"])

        # 4. Build lower/upper tensors for 12 DOFs
        lower = torch.empty(self.num_dof, device=self.device)
        upper = torch.empty_like(lower)

        lower[hip_ids]   = hip_low
        upper[hip_ids]   = hip_high
        lower[thigh_ids] = thigh_low
        upper[thigh_ids] = thigh_high
        lower[calf_ids]  = calf_low
        upper[calf_ids]  = calf_high

        # 5. Sample uniformly in [lower, upper]
        rand = torch_rand_float(0.0, 1.0, (len(env_ids), self.num_dof), device=self.device)
        self.dof_pos[env_ids] = lower + (upper - lower) * rand

        # 6. Zero out velocities
        self.dof_vel[env_ids] = 0.0

        # 7. Sync to physics simulation
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )
       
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
            self.root_states[env_ids, :2] += torch_rand_float(-4., 4., (len(env_ids), 2), device=self.device) # xy position within 1m of the center
            
            if any(self.cfg.terrain.terrain_proportions[i] for i in range(0, 8)): # first 8 terrains
                height_boader = self.cfg.env.num_envs * sum(self.cfg.terrain.terrain_proportions[i] for i in range(0, 8))      
                low_terrains_env_ids = env_ids[env_ids < height_boader]
                self.root_states[low_terrains_env_ids, 2] += 0.2
                high_terrains_env_ids = env_ids[env_ids >= height_boader]
                self.root_states[high_terrains_env_ids, 2] += 0.7
                
            else:
                self.root_states[env_ids, 2] += 0.7
                
            q = random_upside_down_quats(env_ids.numel(), device=self.device, z_min=0.2)
            self.root_states[env_ids, 3:7] = q
            # N = q.shape[0]                                 # batch size
            # g_world = torch.tensor([0., 0., -1.], device=self.device).repeat(N, 1)
            # print("z:",quat_rotate_inverse(q, g_world)[:, 2])
            
        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        # base velocities
        self.root_states[env_ids, 7:13] = torch_rand_float(-1., 1., (len(env_ids), 6), device=self.device) # [7:10]: lin vel, [10:13]: ang vel      
              
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                     gymtorch.unwrap_tensor(self.root_states),
                                                     gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    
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
        #print("True Contact:",torch.logical_or(self.calf_contact_bool,self.thigh_contact_bool))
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
        # if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length==0):
        #     self.update_command_curriculum(env_ids)
        
        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)

        #self._resample_commands(env_ids)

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
    
    def _reset_env_orgin(self, env_ids):
        a = self.terrain_origins[..., :3]
        b = self.root_states[env_ids, :2]
        m, n, _ = a.shape
        x_coords = a[:, 0, 0].contiguous()   # [m]
        y_coords = a[0, :, 1].contiguous()   # [n]

        bx, by = b[:, 0].contiguous(), b[:, 1].contiguous()  # [l]

        # Binary search
        ix = torch.searchsorted(x_coords, bx)  # [l]
        iy = torch.searchsorted(y_coords, by)  # [l]

        # Candidate row/col indices (clamped to stay in bounds)
        ix0 = (ix - 1).clamp(min=0, max=m-1)
        ix1 = ix.clamp(min=0, max=m-1)
        iy0 = (iy - 1).clamp(min=0, max=n-1)
        iy1 = iy.clamp(min=0, max=n-1)

        # Combine candidate indices (l, 4, 2)
        candidates_idx = torch.stack([
            torch.stack([ix0, iy0], dim=1),
            torch.stack([ix0, iy1], dim=1),
            torch.stack([ix1, iy0], dim=1),
            torch.stack([ix1, iy1], dim=1),
        ], dim=1)

        # Candidate point coordinates (l, 4, 3)
        cand_pts = a[candidates_idx[...,0], candidates_idx[...,1]]

        # Compute distance (x,y only)
        diff = cand_pts[..., :2] - b[:, None, :2]   # (l, 4, 2)
        dist = (diff ** 2).sum(dim=-1)              # (l, 4)

        # Select nearest candidate
        best_idx_in_cand = dist.argmin(dim=1)       # (l,)
        best_pts = cand_pts[torch.arange(b.shape[0]), best_idx_in_cand]   # (l, 3)
        # best_idx = candidates_idx[torch.arange(b.shape[0]), best_idx_in_cand]  # (l, 2)

        self.env_origins[env_ids] = best_pts  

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
    
    # DreamRiser configuration
    def _reward_base_uprightness(self):
        # Over half the episode and still not upright
        mask = (self.episode_length_buf > self.max_episode_length/2) & (self.projected_gravity[:, 2] > -0.)
        print("ratio:",1 - (self.projected_gravity[:, 2] > -0.).float().mean().item())
        reward_false = (1 - self.projected_gravity[:, 2])
        reward_true = torch.full_like(reward_false, -1)
        return torch.where(mask, reward_true, reward_false)
    
    def _reward_foot_contact(self):
        return self.feet_contact_bool.sum(dim=1)
    
    # FR-NET
    def _reward_target_posture(self):
        mask = self.projected_gravity[:, 2] < -0.5
        reward_true = torch.exp(-torch.sum(torch.square(self.dof_pos - self.default_dof_pos), dim=1))
        reward_false = torch.zeros_like(reward_true)
        return torch.where(mask, reward_true, reward_false)

    def _reward_ang_vel_limit(self):
        return torch.sum((torch.abs(self.dof_vel) - 0.8).clip(min=0.),dim=1)
    
    def _reward_collision(self):
        # Penalize collisions on selected bodies
        # self.test_indices = torch.tensor([19, 20, 21, 22], device=self.device)
        # print("test_indices:", self.contact_forces[:, self.test_indices, :])
        #print("test_indices:", self.contact_forces[:, self.penalised_contact_indices, :])
        return torch.sum(1.*(torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1)
        
