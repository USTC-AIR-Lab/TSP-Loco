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

import numpy as np
from urdfpy import URDF
import trimesh
from isaacgym import gymapi, terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from legged_gym import LEGGED_GYM_ROOT_DIR

def load_urdf_mesh(urdf_file):
    """
    Load a URDF file, extract mesh from all links, and return merged vertices and triangles.
    """
    # Use trimesh.load to auto-detect URDF
    robot = URDF.load(urdf_file) 
    link_transforms = robot.link_fk()

    all_vertices = []
    all_faces = []
    vertex_offset = 0
    
    # Iterate over all geometry in the scene
    for link in robot.links:
        link_tf = link_transforms[link]
        for visual in link.visuals:
            for geom in visual.geometry.meshes:
                if isinstance(geom, trimesh.Trimesh):
                    mesh = geom.copy()
                    # If link has a pose, transform mesh to link coordinate frame
                    if visual.origin is not None:
                        mesh.apply_transform(visual.origin)

                    mesh.apply_transform(link_tf)

                    v = np.array(mesh.vertices, dtype=np.float32)
                    f = np.array(mesh.faces, dtype=np.uint32) + vertex_offset

                    all_vertices.append(v)
                    all_faces.append(f)
                    vertex_offset += len(v)

    if all_vertices:
        vertices = np.vstack(all_vertices, dtype=np.float32)
        triangles = np.vstack(all_faces)
        return vertices, triangles
    else:
        raise ValueError("No usable mesh found in URDF file")

class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots, gym=None, sim=None) -> None:

        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", 'plane']:
            return
        
        self.gym = gym
        self.sim = sim

        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width
        self.proportions = [np.sum(cfg.terrain_proportions[:i+1]) for i in range(len(cfg.terrain_proportions))]

        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))

        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        self.border = int(cfg.border_size/self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows , self.tot_cols), dtype=np.int16)

        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            self.randomized_terrain()   
        
        self.heightsamples = self.height_field_raw # After loading URDF terrain, this variable does not represent the actual heightmap
        if self.type=="trimesh":
            self.vertices, self.triangles = terrain_utils.convert_heightfield_to_trimesh(   self.height_field_raw,
                                                                                            self.cfg.horizontal_scale,
                                                                                            self.cfg.vertical_scale,
                                                                                            self.cfg.slope_treshold)
    
    def add_to_sim(self, vertices, triangles, tm_params):
        # Add the terrain mesh to the simulation
        self.gym.add_triangle_mesh(self.sim, vertices.flatten(), triangles.flatten(), tm_params)

    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            difficulty = np.random.choice([0.5, 0.75, 0.9])
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)
        
    def curiculum(self):
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                terrain = self.make_terrain(i, j)
                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        terrain_type = self.cfg.terrain_kwargs.pop('type')
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            terrain = terrain_utils.SubTerrain("terrain",
                              width=self.width_per_env_pixels,
                              length=self.width_per_env_pixels,
                              vertical_scale=self.vertical_scale,
                              horizontal_scale=self.horizontal_scale)

            eval(terrain_type)(terrain, **self.cfg.terrain_kwargs.terrain_kwargs)
            self.add_terrain_to_map(terrain, i, j)
    
    def make_terrain(self, i, j):
        """
        Generate 1 of N terrain types based on choice; difficulty controls terrain difficulty.
        """
        terrain = terrain_utils.SubTerrain(   "terrain",
                                width=self.width_per_env_pixels,
                                length=self.width_per_env_pixels,
                                vertical_scale=self.cfg.vertical_scale,
                                horizontal_scale=self.cfg.horizontal_scale)
        difficulty = i / self.cfg.num_rows
        choice = j / self.cfg.num_cols + 0.001
        slope = difficulty * 0.4
        slope2 = difficulty * 0.3
        step_height = 0.05 + 0.18 * difficulty
        discrete_obstacles_height = 0.05 + difficulty * 0.2
        stepping_stones_size = 1.5 * (1.05 - difficulty)
        stone_distance = 0.05 if difficulty==0 else 0.1
        gap_size = 1. * difficulty
        pit_depth = 1. * difficulty
        stumble_obstacles_height2 = 0.01 + difficulty * 0.1
        stumble_obstacles_height1 = 1.25 * stumble_obstacles_height2
        if choice < self.proportions[0]:
            if choice < self.proportions[0]/ 2:
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
        elif choice < self.proportions[1]:
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.05, max_height=0.05, step=0.005, downsampled_scale=0.2)
        elif choice < self.proportions[3]:
            if choice<self.proportions[2]:
                step_height *= -1
            terrain_utils.pyramid_stairs_terrain(terrain, step_width=0.31, step_height=step_height, platform_size=3.)
        elif choice < self.proportions[4]: # discrete
            num_rectangles = 20
            rectangle_min_size = 1.
            rectangle_max_size = 2.
            terrain_utils.discrete_obstacles_terrain(terrain, discrete_obstacles_height, rectangle_min_size, rectangle_max_size, num_rectangles, platform_size=3.) 
             
        elif choice < self.proportions[5]: # without platform
            dense_stumble_terrain(terrain, height=stumble_obstacles_height1, platform=False ) 
        # elif choice < self.proportions[5]: # with platform
        #     dense_stumble_terrain(terrain, height=stumble_obstacles_height1, platform_size=2.)
        elif choice < self.proportions[6]: # 
            terrain_type = "stepover"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)               
        elif choice < self.proportions[7]:
            terrain_type = "stepfield"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2) 
            # if choice < (self.proportions[6] + self.proportions[7]) / 2:
            #     slope2 *= -1
            # pyramid_sloped_stumble_terrain(terrain, slope=slope2, height=stumble_obstacles_height1, platform_size=2., rough=True)
        elif choice < self.proportions[8]: # 
            terrain_type = "sloped_stepfield"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2) 

        # 9-14 last six terrains: adjust velocity
        elif choice < self.proportions[9]: #
            terrain_type = "stair"  # "stair8" # "stair7" #  "stair"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)  
            
        # 10-11 changed to stairs, remember to revert
        # elif choice < self.proportions[10]: 
        #     terrain_type = "stair7" # stairs7 (5 blocks, hollow, height curriculum from zero, fixed step width, varying height)
        #     self.load_urdf_terrain(terrain_type, i, j)
        #     terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)      
        # elif choice < self.proportions[11]:
        #     terrain_type = "stair9" # 5 blocks, hollow, 29-11cm step height curriculum, fixed height
        #     self.load_urdf_terrain(terrain_type, i, j)
        #     terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)      
        
        # 10-11 
        elif choice < self.proportions[10]: # 
            terrain_type = "sloped_ramp"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)      
        elif choice < self.proportions[11]:
            terrain_type = "pallet4" #"pallet3" # "stepfield" # 
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)
        
        elif choice < self.proportions[12]:
            terrain_type = "k_rail" # "sloped_stepfield" #  "sloped_box" #
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)          
        elif choice < self.proportions[13]: # sloped_stepover
            terrain_type = "sloped_stepover" # "sloped_stepover_hard"
            self.load_urdf_terrain(terrain_type, i, j)
            terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)  
        elif choice < self.proportions[14]: # cross terrain           
            cross_sloped_stumble_terrain(terrain, slope=slope2, height=stumble_obstacles_height2, platform_size=2., rough=True)
        else:
            pit_terrain(terrain, depth=pit_depth, platform_size=4.)
        
        return terrain
        
    def load_urdf_terrain(self, terrain_type:str, i, j):
            difficulty = i
            normalized_terrain_type = terrain_type
            if terrain_type.endswith("_hard"):
                difficulty = int(i / 2) + 5
                normalized_terrain_type = terrain_type[:-5]
            urdf_path = f'{LEGGED_GYM_ROOT_DIR}/resources/terrains/urdf/{normalized_terrain_type}/map_{normalized_terrain_type}_{difficulty + 1}.urdf'
            vertices, triangles = load_urdf_mesh(urdf_path)
            start_i = i * self.width_per_env_pixels * self.cfg.horizontal_scale
            start_j = j * self.length_per_env_pixels * self.cfg.horizontal_scale
            tm_params = gymapi.TriangleMeshParams()
            tm_params.nb_vertices = vertices.shape[0]
            tm_params.nb_triangles = triangles.shape[0]
            tm_params.transform = gymapi.Transform()
            tm_params.transform.p = gymapi.Vec3(start_i, start_j, 0.0)
            # Set friction and restitution
            tm_params.static_friction = 1.0
            tm_params.dynamic_friction = 1.0
            tm_params.restitution = 0.0

            self.add_to_sim(vertices, triangles, tm_params)

    def add_terrain_to_map(self, terrain, row, col):
        """
        Generate raw heightmap and origin for terrain at the specified grid position.
        """
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = self.border + (i + 1) * self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = self.border + (j + 1) * self.width_per_env_pixels
        self.height_field_raw[start_x: end_x, start_y:end_y] = terrain.height_field_raw
        env_origin_x = (i + 0.5) * self.env_length
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length/2. - 1) / terrain.horizontal_scale)
        x2 = int((self.env_length/2. + 1) / terrain.horizontal_scale)
        y1 = int((self.env_width/2. - 1) / terrain.horizontal_scale)
        y2 = int((self.env_width/2. + 1) / terrain.horizontal_scale)
        env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2])*terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]

def gap_terrain(terrain, gap_size, platform_size=1.):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size
   
    terrain.height_field_raw[center_x-x2 : center_x + x2, center_y-y2 : center_y + y2] = -1000
    terrain.height_field_raw[center_x-x1 : center_x + x1, center_y-y1 : center_y + y1] = 0

def pit_terrain(terrain, depth, platform_size=1.):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth

def stumble_terrain(terrain, height, num_rects=10, platform_size=1., rough=False):
    """
    Generate a terrain with stumble obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 2.4 #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = round(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    
    if rough:
        terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)

    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    start_i = np.random.choice(range(0, terrain.width - obstacles_width + 1, obstacles_distance + obstacles_width), num_rects, replace=False)
    for w in range(obstacles_width):
        terrain.height_field_raw[start_i+w, :] = 2 * height

    x1 = (terrain.width - platform_size) // 2
    x2 = (terrain.width + platform_size) // 2
    y1 = (terrain.length - platform_size) // 2
    y2 = (terrain.length + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain

def sloped_stumble_terrain(terrain, height, slope=1, num_rects=10, platform_size=1.):
    """
    Generate a terrain with stumble obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 2.4 #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = round(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    
    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    start_i = np.random.choice(range(0, terrain.width - obstacles_width + 1, obstacles_distance + obstacles_width), num_rects, replace=False)
    for w in range(obstacles_width):
        terrain.height_field_raw[start_i+w, :] = 2 * height

    x1 = (terrain.width - platform_size) // 2
    x2 = (terrain.width + platform_size) // 2
    y1 = (terrain.length - platform_size) // 2
    y2 = (terrain.length + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0

    xx = np.arange(0, terrain.width).reshape(terrain.width, 1)
    max_height = int(slope * (terrain.horizontal_scale / terrain.vertical_scale) * terrain.width)
    terrain.height_field_raw += (max_height * xx / terrain.width).astype(terrain.height_field_raw.dtype)

    return terrain

def pyramid_sloped_stumble_terrain(terrain, height, slope=1, num_rects=10, platform_size=1., rough=False):
    """
    Generate a sloped terrain

    Parameters:
        terrain (terrain): the terrain
        slope (int): positive or negative slope
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """

    """
    Generate a terrain with stumble obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 2.4 #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = round(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    
    if rough:
        terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)

    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    start_i = np.random.choice(range(0, terrain.width - obstacles_width + 1, obstacles_distance + obstacles_width), num_rects, replace=False)
    for w in range(obstacles_width):
        terrain.height_field_raw[start_i+w, :] = 2 * height

    x = np.arange(0, terrain.width)
    y = np.arange(0, terrain.length)
    center_x = int(terrain.width / 2)
    center_y = int(terrain.length / 2)
    xx, yy = np.meshgrid(x, y, sparse=True)
    xx = (center_x - np.abs(center_x-xx)) / center_x
    yy = (center_y - np.abs(center_y-yy)) / center_y
    xx = xx.reshape(terrain.width, 1)
    yy = yy.reshape(1, terrain.length)
    max_height = int(slope * (terrain.horizontal_scale / terrain.vertical_scale) * (terrain.width / 2))
    terrain.height_field_raw += (max_height * xx * yy).astype(terrain.height_field_raw.dtype)

    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.width // 2 - platform_size
    x2 = terrain.width // 2 + platform_size
    y1 = terrain.length // 2 - platform_size
    y2 = terrain.length // 2 + platform_size

    min_h = min(terrain.height_field_raw[x1, y1], 0)
    max_h = max(terrain.height_field_raw[x1, y1], 0)
    terrain.height_field_raw = np.clip(terrain.height_field_raw, min_h, max_h)
    return terrain

def cross_sloped_stumble_terrain(terrain, height, slope=1, num_rects=10, platform_size=1., rough=False):
    """
    Generate a cross sloped stumble terrain

    Parameters:
        terrain (terrain): the terrain
        slope (int): positive or negative slope
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """

    """
    Generate a terrain with stumble obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 0.9 * np.cos(15 / 180 * np.pi) #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = round(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    if rough:
        terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)

    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        # terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    # start_j = np.random.choice(range(0, terrain.length - obstacles_width + 1, obstacles_distance + obstacles_width), num_rects, replace=False)
    # for w in range(obstacles_width):
    #     terrain.height_field_raw[:, start_j+w] = 2 * height

    x1 = (terrain.width - platform_size) // 2
    x2 = (terrain.width + platform_size) // 2
    y1 = (terrain.length - platform_size) // 2
    y2 = (terrain.length + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0

    floor_width_grid = int(floor_width / terrain.horizontal_scale)
    floor_length_grid = int(floor_length / terrain.horizontal_scale)
    y = np.arange(0, 2*floor_width_grid)
    x = np.arange(0, floor_length_grid)
    center_y = floor_width_grid
    xx, yy = np.meshgrid(x, y, sparse=True)
    yy = (center_y - np.abs(center_y-yy)) / center_y
    yy = yy.reshape(2*floor_width_grid)
    yy = np.tile(yy, int(np.ceil(terrain.length / (2*floor_width_grid))))[0 : terrain.length].reshape(1, terrain.length)

    cross_slope = np.repeat(yy, floor_length_grid, axis=0)
    cross_slope = np.concatenate([cross_slope, 1-cross_slope], axis=0)
    cross_slope = np.tile(cross_slope, (int(np.ceil(terrain.width / 2*floor_length_grid)), 1))[0 : terrain.width]

    max_height = int(slope * (terrain.horizontal_scale / terrain.vertical_scale) * floor_width_grid)
    terrain.height_field_raw += (max_height * cross_slope).astype(terrain.height_field_raw.dtype)

    # x1 = (terrain.width - platform_size) // 2
    # x2 = (terrain.width + platform_size) // 2
    # y1 = (terrain.length - platform_size) // 2
    # y2 = (terrain.length + platform_size) // 2
    # terrain.height_field_raw[x1:x2, y1:y2] = np.min(terrain.height_field_raw[x1:x2, y1:y2])

    return terrain

def cross_terrain(terrain, height, platform_size=1.):
    """
    Generate a terrain with cross obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 2.4 #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = int(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    
    # boundary
    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    # cross
    for begin_idx in bound_y.astype(int):
        for i in range(0, terrain.width - begin_idx):
            terrain.height_field_raw[i+begin_idx, i] = 2 * height
            for w in range(1, obstacles_width):
                if i+begin_idx+w >= terrain.width:
                    break
                terrain.height_field_raw[i+begin_idx, i+w] = 2 * height
                terrain.height_field_raw[i+begin_idx+w, i] = 2 * height

            terrain.height_field_raw[i, i+begin_idx] = 2 * height
            for w in range(1, obstacles_width):
                if i+begin_idx+w >= terrain.width:
                    break
                terrain.height_field_raw[i, i+begin_idx+w] = 2 * height
                terrain.height_field_raw[i+w, i+begin_idx] = 2 * height

        # terrain.height_field_raw[i, terrain.width-i-1] = 2 * height
        # for w in range(1, obstacles_width):
        #     if i+w >= terrain.width:
        #         break
        #     terrain.height_field_raw[i, terrain.width-i-1-w] = 2 * height
        #     terrain.height_field_raw[i+w, terrain.width-i-1] = 2 * height

    x1 = (terrain.width - platform_size) // 2
    x2 = (terrain.width + platform_size) // 2
    y1 = (terrain.length - platform_size) // 2
    y2 = (terrain.length + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain

def dense_stumble_terrain(terrain, height, platform=True, platform_size=1., rough=True):
    """
    Generate a terrain with stumble obstacles

    Parameters:
        terrain (terrain): the terrain
        height (float): height of the obstacles [meters]
        num_rects (int): number of randomly generated obstacles
        platform_size (float): size of the flat platform at the center of the terrain [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """
    # switch parameters to discrete units
    floor_length = 1.2 #[meters]
    floor_width = 2.4 #[meters]
    obstacles_width = 0.1 #[meters]
    obstacles_distance = 0.3
    obstacles_width = round(obstacles_width / terrain.horizontal_scale)
    obstacles_distance = round(obstacles_distance / terrain.horizontal_scale)
    height = int(height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    
    if rough:
        terrain_utils.random_uniform_terrain(terrain, min_height=-0.02, max_height=0.02, step=0.005, downsampled_scale=0.2)

    bound_x = np.array(range(0, int(np.ceil(terrain.width * terrain.horizontal_scale / floor_width)))) * (floor_width / terrain.horizontal_scale)
    bound_y = np.array(range(0, int(np.ceil(terrain.length * terrain.horizontal_scale / floor_length)))) * (floor_length / terrain.horizontal_scale)
    for w in range(obstacles_width):
        terrain.height_field_raw[bound_x.astype(int) + w, :] = height
        terrain.height_field_raw[:, bound_y.astype(int) + w] = height

    start_i = np.array(range(0, terrain.width - obstacles_width + 1, obstacles_distance + obstacles_width))
    start_j = np.array(range(0, terrain.length - obstacles_width + 1, obstacles_distance + obstacles_width))
    for w in range(obstacles_width):
        terrain.height_field_raw[start_i+w, :] = 2 * height
        terrain.height_field_raw[:, start_j+w] = height

    if platform:
        x1 = (terrain.width - platform_size) // 2
        x2 = (terrain.width + platform_size) // 2
        y1 = (terrain.length - platform_size) // 2
        y2 = (terrain.length + platform_size) // 2
        terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain
