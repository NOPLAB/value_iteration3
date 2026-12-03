#!/usr/bin/env bash
set -euo pipefail

# The ROS setup scripts reference unbound vars (e.g. AMENT_TRACE_SETUP_FILES),
# so relax nounset while sourcing them, then restore it.
ros_setup="/opt/ros/${ROS_DISTRO:-humble}/setup.sh"
if [ -f "$ros_setup" ]; then
    # Docker (make ros2-test)
    set +u
    . "$ros_setup"
    . /ros2_rust_ws/install/local_setup.sh
    set -u
else
    # ネイティブ (RoboStack pixi env + ~/ros2_rust_ws)
    . "$(cd "$(dirname "$0")" && pwd)/ros2_native_env.sh"
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Generate the ROS crate patches and link the node before running core tests.
# A clean checkout cannot resolve the ROS dependencies from crates.io alone.
bash "$REPO_ROOT/scripts/ros2_build.sh"
set +u
. "$REPO_ROOT/vi_ros2_ws/install/local_setup.sh"
set -u

# vi_planner core (rclrs-free) unit tests. They run under `--lib` so cargo does
# NOT build the rclrs `vi_planner` binary, which links only via colcon (a plain
# `cargo test --test ...` would fail to find the nav2_msgs C typesupport libs).
cd "$REPO_ROOT/vi_rs/vi_planner"
cargo test --lib

# Exercise the ROS action loop as well as the rclrs-free core.
python3 "$REPO_ROOT/scripts/ros2_follow_wait_test.py"
python3 "$REPO_ROOT/scripts/ros2_plan_follow_test.py"
python3 "$REPO_ROOT/scripts/ros2_boundary_recovery_test.py"
python3 "$REPO_ROOT/scripts/ros2_costmap_test.py"
