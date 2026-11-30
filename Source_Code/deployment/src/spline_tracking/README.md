# Map-region selection and trajectory tracking

This ROS 1 package selects terrain policies from map regions and publishes velocity commands along a waypoint route. The controller runs policy inference and coordinates recovery.

## Configuration

`QRC1` provides map-frame region polygons, policy assignments, tracking settings, and the `QRC1_4` waypoint route. Align the region and waypoint coordinates with the localization map before use. `simulation_course` provides A–F regions and a route in the Gazebo world frame. The combined simulation launch selects this configuration in automatic mode.

## Build and run

Install NumPy, pandas, SciPy, and rospkg in the ROS Python environment, then build from the deployment workspace:

```bash
sudo apt-get install python3-numpy python3-pandas python3-scipy python3-rospkg
catkin build spline_tracking
source devel/setup.bash
roslaunch spline_tracking spline_tracking.launch \
  map_name:=QRC1 way_points:=QRC1_4 tracking_config:=QRC1 \
  map_frame:=map base_frame:=base tf_timeout:=0.5
```

Run the controller and localization separately as described in the deployment README. The map and base frames require a current dynamic TF. Automatic commands are enabled by `DoggyMove.CTRL_MODE_AUTO` on `/doggy_cmd`.

## Topics and behavior

The region selector publishes the selected policy on `/rl_model` and tracking direction on `/track_dir`. The tracker publishes body-frame `/cmd_vel` and consumes `/odom` and `/track_dir`. Missing or stale TF stops policy requests and commands zero velocity in automatic mode. Optional `stop_at_end` stops at the route endpoint; `stuck_recovery_enabled` controls the fixed-velocity escape behavior.
