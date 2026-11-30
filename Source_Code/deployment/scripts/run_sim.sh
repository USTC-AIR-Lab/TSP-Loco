#!/usr/bin/env bash
set -euo pipefail
release_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "${release_root}/devel/setup.bash" ]]; then
  printf '%s\n' 'Build the workspace first: bash scripts/build_sim.sh' >&2
  exit 1
fi
set +u
source "${release_root}/devel/setup.bash"
set -u
export ROBOT_TYPE=go2
exec roslaunch legged_unitree_description submission_simulation.launch "$@"
