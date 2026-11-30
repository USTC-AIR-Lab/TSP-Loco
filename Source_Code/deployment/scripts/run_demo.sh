#!/usr/bin/env bash
set -euo pipefail
deployment_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "${deployment_root}/devel/setup.bash" ]]; then
  printf '%s\n' 'Build the workspace first: ./scripts/build_sim.sh' >&2
  exit 1
fi
set +u
source "${deployment_root}/devel/setup.bash"
set -u
export ROBOT_TYPE=go2
exec roslaunch legged_unitree_description simulation_course_fast.launch "$@"
