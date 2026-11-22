#!/usr/bin/env bash
# Run a shell command inside the `jazzy` distrobox with ROS 2 Jazzy, the venv and the workspace sourced.
# Usage (from anywhere on the host): scripts/in_jazzy.sh "<command>"
# The venv is ~/venvs/tello (TELLO_VENV overrides it). colcon test and ros2 run under /usr/bin/python3, so the
# venv's own packages (mcap, pyarrow, ...) are also put on PYTHONPATH.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec distrobox enter jazzy -- bash -c '
  source /opt/ros/jazzy/setup.bash
  VENV="${TELLO_VENV:-$HOME/venvs/tello}"
  source "$VENV/bin/activate"
  export PYTHONPATH="$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")${PYTHONPATH:+:$PYTHONPATH}"
  cd "$0"
  # Limit colcon to src/ (see colcon_defaults.yaml) unless the caller chose another defaults file.
  export COLCON_DEFAULTS_FILE="${COLCON_DEFAULTS_FILE:-$PWD/colcon_defaults.yaml}"
  if [ -f install/setup.bash ]; then source install/setup.bash; fi
  set -e
  eval "$1"' "$ROOT" "$1"
