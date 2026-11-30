#!/usr/bin/env bash
set -euo pipefail
release_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ros_distro="${ROS_DISTRO:-noetic}"
if [[ -z "${ROS_DISTRO:-}" ]]; then
  set +u
  source "/opt/ros/${ros_distro}/setup.bash"
  set -u
fi
export ROBOT_TYPE=go2
catkin config --workspace "${release_root}" --extend "/opt/ros/${ros_distro}" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DPYTHON_EXECUTABLE=/usr/bin/python3
catkin build --workspace "${release_root}" \
  legged_gazebo legged_controllers legged_unitree_description \
  livox_laser_simulation doggy_tele QRCMap spline_tracking "$@"
