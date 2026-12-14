#!/usr/bin/env python3
"""Exercise the public ComputePathToPose → FollowPath contract on Humble or newer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import subprocess
import tempfile
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import ComputePathToPose, FollowPath
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan
import yaml


def main() -> None:
    """Replan without losing the pursuit and check arrival at the requested goal."""
    rclpy.init()
    node = rclpy.create_node("plan_follow_regression")
    planner = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    follower = ActionClient(node, FollowPath, "follow_path")
    map_pub = node.create_publisher(
        OccupancyGrid, "map", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    pose_pub = node.create_publisher(PoseWithCovarianceStamped, "mcl_pose", 10)
    scan_pub = node.create_publisher(LaserScan, "scan", 10)
    estimates: list[PoseStamped] = []
    commands: list[Twist] = []
    node.create_subscription(PoseStamped, "viola_pose", estimates.append, 10)
    node.create_subscription(Twist, "cmd_vel", commands.append, 100)

    def spin_until(predicate: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 20.0
        while not predicate():
            assert time.monotonic() < deadline, "ROS condition timed out"
            rclpy.spin_once(node, timeout_sec=0.05)

    def publish_pose(x: float, y: float) -> None:
        message = PoseWithCovarianceStamped()
        message.header.frame_id = "map"
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.w = 1.0
        before = len(estimates)
        pose_pub.publish(message)
        spin_until(lambda: len(estimates) > before and estimates[-1].pose.position.x == x)

    def plan_result(
        request: ComputePathToPose.Goal,
    ) -> ComputePathToPose.Impl.GetResultService.Response:
        future = planner.send_goal_async(request)
        spin_until(future.done)
        handle = future.result()
        assert handle.accepted
        result = handle.get_result_async()
        spin_until(result.done)
        return result.result()

    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.width = grid.info.height = 32
    grid.info.resolution = 0.3
    grid.info.origin.orientation.w = 1.0
    grid.data = [0] * (32 * 32)
    map_pub.publish(grid)

    executable = Path(__file__).resolve().parents[1] / "vi_ros2_ws/install/lib/vi_planner/vi_planner"
    params = {
        "standalone": True,
        "solver": "frontier2d_sparse_compact",
        "early_start": False,
        "global_sweep": False,
        "vi_threads": 1,
        "waypoint_prefetch": False,
        "goal_retry_limit": 0,
        "value_publish_interval_ms": -1,
        "external_pose_max_age_sec": 0.0,
        "boundary_recovery_radius_m": 0.0,
        "map_penalty_radius": 0.0,
        "scan_collision_radius": 0.3,
        "goal_plan_radius": 1.05,
        "goal_margin_radius": 0.60,
        "goal_margin_theta": 20.0,
        "near_goal_action_radius_m": 5.0,
        "near_goal_action_names": ["straight", "left", "right", "slow"],
        "near_goal_action_forward_m": [0.8, 0.0, 0.0, 0.25],
        "near_goal_action_rotation_deg": [0.0, 30.0, -30.0, 0.0],
    }
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile(mode="w+") as log:
        config = Path(directory) / "params.yaml"
        config.write_text(yaml.safe_dump({"vi_planner": {"ros__parameters": params}}))
        command = [str(executable), "--ros-args", "--params-file", str(config)]
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                spin_until(lambda: planner.server_is_ready() and follower.server_is_ready())
                spin_until(lambda: pose_pub.get_subscription_count() > 0)
                publish_pose(1.35, 3.15)
                request = ComputePathToPose.Goal()
                request.use_start = True
                request.start = estimates[-1]
                request.goal.header.frame_id = "map"
                request.goal.pose.position.x = 5.55
                request.goal.pose.position.y = 3.15
                request.goal.pose.orientation.w = 1.0
                planned = plan_result(request)
                assert planned.status == GoalStatus.STATUS_SUCCEEDED
                follow_request = FollowPath.Goal()
                follow_request.path = planned.result.path
                follow_future = follower.send_goal_async(follow_request)
                spin_until(follow_future.done)
                follow = follow_future.result()
                assert follow.accepted
                follow_result = follow.get_result_async()
                spin_until(lambda: any(cmd.linear.x > 0 for cmd in commands))

                replanned = plan_result(request)
                assert replanned.status == GoalStatus.STATUS_SUCCEEDED
                before = len(commands)
                spin_until(lambda: follow_result.done() or sum(
                    cmd.linear.x > 0 for cmd in commands[before:]
                ) >= 3)
                assert not follow_result.done(), "replanning the original goal ended its pursuit"

                # Outside 0.60 m from the request, but inside 0.60 m from the
                # uncorrected plan's early terminal point.
                publish_pose(4.9, 3.15)
                before = len(commands)
                spin_until(lambda: follow_result.done() or len(commands) > before + 2)
                assert not follow_result.done(), "the path's tolerance became a second arrival radius"
                publish_pose(5.55, 3.15)
                spin_until(follow_result.done)
                assert follow_result.result().status == GoalStatus.STATUS_SUCCEEDED
                print("PASS: ComputePathToPose and FollowPath preserve the requested goal", flush=True)

                publish_pose(1.35, 3.15)
                spin_until(lambda: scan_pub.get_subscription_count() > 0)
                hit = LaserScan()
                hit.header.frame_id = "base_footprint"
                hit.angle_increment = 0.1
                hit.range_min = 0.01
                hit.range_max = 10.0
                hit.ranges = [4.4]
                before = len(estimates)
                scan_pub.publish(hit)
                spin_until(lambda: len(estimates) > before)
                assert plan_result(request).status == GoalStatus.STATUS_ABORTED, "path ends on a scan hit"
                print("PASS: ComputePathToPose does not append a blocked requested endpoint", flush=True)
            finally:
                process.terminate()
                process.wait(timeout=10)
                log.seek(0)
                print(log.read(), flush=True)
                planner.destroy()
                follower.destroy()
                node.destroy_node()
                rclpy.shutdown()


if __name__ == "__main__":
    main()
