#!/usr/bin/env python3
"""Check map-extension motion on a synthetic ROS graph, without a robot."""

from collections.abc import Callable
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import tempfile
import time

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("map_extension_regression", namespace="extension_test")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    maps = node.create_publisher(OccupancyGrid, "map", qos)
    poses = node.create_publisher(PoseWithCovarianceStamped, "mcl_pose", 10)
    goals = node.create_publisher(PoseStamped, "goal_pose", 10)
    scans = node.create_publisher(LaserScan, "scan", 10)
    commands: list[Twist] = []
    node.create_subscription(Twist, "cmd_vel", commands.append, 100)

    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.width = grid.info.height = 40
    grid.info.resolution = 0.25
    grid.info.origin.orientation.w = 1.0
    grid.data = ([100] * 16 + [0] * 24) * 40
    grid.data[19 * 40 + 19] = 100
    grid.data[20 * 40 + 20] = 100
    grid.data[28 * 40 + 20] = -1
    maps.publish(grid)

    pose = PoseWithCovarianceStamped()
    pose.header.frame_id = "map"
    pose.pose.pose.position.x = 3.625
    pose.pose.pose.position.y = 4.125
    pose.pose.pose.orientation.w = 1.0
    scan = LaserScan()
    scan.header.frame_id = "base_footprint"
    scan.angle_increment = math.pi / 180.0
    scan.range_max = 10.0
    scan.ranges = [4.0] * 360
    scan_enabled = False

    def tick() -> None:
        stamp = node.get_clock().now().to_msg()
        pose.header.stamp = stamp
        poses.publish(pose)
        if scan_enabled:
            scan.header.stamp = stamp
            scans.publish(scan)

    def spin_until(condition: Callable[[], bool], timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "map extension ROS condition timed out"
            rclpy.spin_once(node, timeout_sec=0.03)

    def moving(cmd: Twist) -> bool:
        return cmd.linear.x != 0.0 or cmd.angular.z != 0.0

    node.create_timer(0.025, tick)
    executable = Path(get_package_prefix("vi_planner")) / "lib/vi_planner/vi_planner"
    flags = [
        "solver:=frontier2d_sparse_compact", "vi_threads:=1", "global_sweep:=false",
        "map_extension_radius:=0.75", "map_penalty_radius:=0.0",
        "external_pose_max_age_sec:=0.5", "scan_penalty:=0",
        "goal_margin_radius:=0.75", "value_publish_interval_ms:=-1",
    ]
    command = [str(executable), "--ros-args", "-r", "__ns:=/extension_test"]
    for flag in flags:
        command.extend(["-p", flag])

    try:
        invalid = subprocess.run(
            command + ["-p", "map_scale:=2", "-p", "downsample_policy:=optimistic"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        assert invalid.returncode != 0
        assert "map_extension_radius requires conservative downsampling" in invalid.stderr
        with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            try:
                spin_until(lambda: goals.get_subscription_count() and poses.get_subscription_count())
                goal = PoseStamped()
                goal.header.frame_id = "map"
                goal.pose = deepcopy(pose.pose.pose)
                goal.pose.position.x = 7.375
                goals.publish(goal)
                spin_until(lambda: len(commands) >= 4)
                assert not any(map(moving, commands)), "the extension moved without a scan"

                scan_enabled = True
                spin_until(lambda: bool(commands and commands[-1].linear.x > 0.0))
                scan_enabled = False
                spin_until(lambda: bool(commands and not moving(commands[-1])), timeout=1.0)
                print("PASS: occupied start follows the ordinary policy only with a fresh scan",
                      flush=True)

                client = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
                try:
                    spin_until(client.server_is_ready)
                    for start_xy, goal_xy in [
                        ((4.94, 5.03), (5.04, 4.96)),  # clips the corner of (19, 19)
                        ((4.71875, 4.78125), (4.78125, 4.71875)),  # touches its vertex
                        ((4.97, 5.02), (5.06, 4.96)),  # rounds onto a vertex in densify
                        ((4.96875, 7.03125), (5.03125, 6.96875)),  # touches the -1 vertex
                        ((5.125, 7.125), (7.375, 7.125)),  # starts on the raw -1 cell
                    ]:
                        plan = ComputePathToPose.Goal()
                        plan.use_start = True
                        for p, (x, y) in ((plan.start, start_xy), (plan.goal, goal_xy)):
                            p.header.frame_id = "map"
                            p.pose.position.x, p.pose.position.y = x, y
                            p.pose.orientation.w = 1.0
                        sent = client.send_goal_async(plan)
                        spin_until(sent.done)
                        assert sent.result().accepted
                        reply = sent.result().get_result_async()
                        spin_until(reply.done)
                        assert reply.result().status == GoalStatus.STATUS_ABORTED, start_xy
                finally:
                    client.destroy()
                print("PASS: corner shortcut, unknown start, and optimistic reduction are rejected",
                      flush=True)
            finally:
                process.terminate()
                process.wait(timeout=10)
                log.seek(0)
                print(log.read(), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
