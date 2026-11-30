# Go2 deployment

Run commands from `deployment/` in an environment separate from [training](../training/README.md).

## Dependencies and build

Use Ubuntu 20.04, ROS Noetic, Gazebo 11, `catkin_tools`, and ROS dependencies declared in the packages. Native dependencies include Eigen, Boost, Protobuf, Pinocchio 2.5.1, hpp-fcl 1.6.0, and LibTorch 2.4.1 CPU with the C++11 ABI (`_GLIBCXX_USE_CXX11_ABI=1`). The controller also requires OCS2 dependencies. Install hpp-fcl and Pinocchio from `dependencies/` into a dependency prefix and provide LibTorch. The first OCS2 build needs network access or cached qpOASES, HPIPM, and BLASFEO sources.

```bash
sudo apt install python3-numpy python3-pandas python3-scipy
source /opt/ros/noetic/setup.bash
export ROBOT_TYPE=go2
dependency_prefix=/absolute/path/to/dependency-prefix
export CMAKE_PREFIX_PATH="${dependency_prefix}:${CMAKE_PREFIX_PATH:-}"
export PKG_CONFIG_PATH="${dependency_prefix}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export TORCH_PREFIX=/absolute/path/to/libtorch
export LD_LIBRARY_PATH="${TORCH_PREFIX}/lib:${dependency_prefix}/lib:${LD_LIBRARY_PATH:-}"
./scripts/build_sim.sh -j2 -p1
```

Alternatively, set `Torch_DIR` to the directory containing `TorchConfig.cmake`. Keep the dependency environment set in each runtime terminal. For local-only operation, set `ROS_IP` and `GAZEBO_IP` to `127.0.0.1`. 

## Automatic A–F simulation

```bash
./scripts/run_demo.sh gui:=true
# Headless: ./scripts/run_demo.sh gui:=false
```

Start from a fresh simulation. The helper stands the robot, enters AUTO, and stops at the endpoint. It uses Gazebo ground-truth localization and the [fast configuration](src/spline_tracking/cfg/simulation_course_fast.yaml): nominal reference speed and longitudinal cap are 1 m/s, with a C-end slowdown to 0.4 and 0.8 m/s respectively.

## Manual and low-speed simulation

```bash
./scripts/run_sim.sh
# Headless without joystick: ./scripts/run_sim.sh gui:=false rviz:=false joy:=false
```

Startup is passive. Start stands the robot; LT+A/B/X/Y selects policy slots 1–4 and LB+A/B/X/Y selects slots 5–8. Slot 1 uses A, slot 2 uses recovery, and slots 3–8 are A–F. LB+Start returns to passive mode. Without a joystick, source `devel/setup.bash` in another terminal and request A:

```bash
rostopic pub -r 20 /doggy_cmd doggy_msgs/DoggyMove '{ctrl_mode: 1, gait_code: 3, cmd_code: 1}'
```

Stop the publisher before selecting another policy. `ctrl_mode: 0` requests passive mode. Use `rostopic echo /net_controller_node/controller_state` to inspect the active policy. For the original 0.2 m/s automatic example, run `./scripts/run_sim.sh auto:=true`, press Start, then RB+X for AUTO (RB+A returns to manual RL). The retained `QRC1` route requires map alignment.

## Optional LiDAR localization

For local Gazebo LiDAR/IMU odometry, stand the robot first, then in another terminal with the dependency environment configured:

```bash
catkin build fast_lio -j2 -p1
source devel/setup.bash
rosparam load src/FAST_LIO/config/mid360.yaml
rosparam set /preprocess/lidar_type 1
rosparam set /pcd_save/pcd_save_en false
rosparam set /runtime_pos_log_enable false
rosparam set /point_filter_num 3
rosparam set /max_iteration 3
rosparam set /cube_side_length 1000
rosrun fast_lio fastlio_mapping
```

This produces local `/Odometry`. For map-based navigation, configure an aligned map transform. A LiDAR/map setup can use `roslaunch fast_lio mapping_mid360.launch` and `roslaunch dll go2.launch` after configuring sensor topics and extrinsics, initial pose, map origin, and TF ownership. Route and regions must use the localization map frame; omit the Gazebo ground-truth transform helper. The hardware launch additionally needs `livox_ros_driver2`.

The Livox driver configuration files under `src/legged_control/livox_ros_driver/config/` contain placeholder broadcast codes. Replace them with the appropriate device codes for hardware use; the Gazebo demo does not use these files.

See [FSM/recovery](../docs/deployment_fsm.md).

