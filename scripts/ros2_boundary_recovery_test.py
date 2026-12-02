#!/usr/bin/env python3
"""Run the installed planner against a synthetic, isolated ROS graph."""

from collections.abc import Callable
from math import cos, inf, pi, radians, sin
from pathlib import Path
import subprocess
import tempfile
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import LaserScan


class Scenario:
    def __init__(self, node: Node) -> None:
        self.node = node
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = node.create_publisher(OccupancyGrid, "map", qos)
        self.mask = node.create_publisher(OccupancyGrid, "permit_escape", qos)
        self.poses = node.create_publisher(PoseWithCovarianceStamped, "mcl_pose", 10)
        self.goals = node.create_publisher(PoseStamped, "goal_pose", 10)
        self.scans = node.create_publisher(LaserScan, "scan", 10)
        self.commands: list[Twist] = []
        self.subscription = node.create_subscription(Twist, "cmd_vel", self.commands.append, 100)
        self.timer = node.create_timer(0.025, self.tick)
        self.x = 3.625
        self.yaw = 0.0
        self.x_update = time.monotonic()
        self.scan_enabled = False

    def publish_maps(self) -> None:
        grid = OccupancyGrid()
        grid.header.frame_id = "map"
        grid.info.width = grid.info.height = 40
        grid.info.resolution = 0.25
        grid.info.origin.orientation.w = 1.0
        grid.data = ([0] * 6 + [100] * 10 + [0] * 24) * 40
        self.map.publish(grid)
        grid.data = ([0] * 10 + [100] * 6 + [0] * 24) * 40
        self.mask.publish(grid)

    def tick(self) -> None:
        now = time.monotonic()
        if self.commands:
            self.x += self.commands[-1].linear.x * (now - self.x_update)
        self.x_update = now
        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = "map"
        stamp = self.node.get_clock().now().to_msg()
        pose.header.stamp = stamp
        pose.pose.pose.position.x = self.x
        pose.pose.pose.position.y = 4.125
        pose.pose.pose.orientation.z = sin(self.yaw / 2)
        pose.pose.pose.orientation.w = cos(self.yaw / 2)
        self.poses.publish(pose)
        if self.scan_enabled:
            scan = LaserScan()
            scan.header.frame_id = "base_footprint"
            scan.header.stamp = stamp
            scan.angle_increment = pi / 180.0
            scan.range_min = 0.0
            scan.range_max = 10.0
            ranges = [inf] * 360
            ranges[90] = 4.0
            scan.ranges = ranges
            self.scans.publish(scan)

    def spin_until(self, condition: Callable[[], bool], timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "boundary recovery ROS condition timed out"
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def send_goal(self, x: float = 7.375, yaw: float = 0.0) -> None:
        self.spin_until(lambda: self.goals.get_subscription_count() > 0)
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.pose.position.x = x
        goal.pose.position.y = 4.125
        goal.pose.orientation.z = sin(yaw / 2)
        goal.pose.orientation.w = cos(yaw / 2)
        self.goals.publish(goal)


def moving(cmd: Twist) -> bool:
    return cmd.linear.x != 0.0 or cmd.angular.z != 0.0


def verify_fractional_yaw_outlet(executable: Path) -> None:
    node = rclpy.create_node("fractional_yaw_regression", namespace="heading_wrap")
    scenario = Scenario(node)
    scenario.x = 3.875
    scenario.yaw = radians(-0.5)
    scenario.scan_enabled = True
    scenario.publish_maps()
    command = [
        str(executable), "--ros-args", "-r", "__ns:=/heading_wrap",
        "-p", "vi_threads:=1", "-p", "solver:=frontier2d_sparse_compact",
        "-p", "global_sweep:=false", "-p", "map_penalty_radius:=0.0",
        "-p", "scan_penalty:=0", "-p", "value_publish_interval_ms:=-1",
        "-p", "goal_margin_radius:=1.5", "-p", "goal_margin_theta:=90.0",
        "-p", "action_names:=['forward']", "-p", "action_forward_m:=[0.3]",
        "-p", "action_rotation_deg:=[0.0]", "-p", "action_costs_s:=[1.0]",
        "-p", "external_pose_max_age_sec:=0.5", "-p", "boundary_recovery_radius_m:=2.0",
        "-p", "boundary_recovery_mask_topic:=permit_escape",
        "-p", "boundary_recovery_blind_rear_deg:=80.0",
    ]
    try:
        with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            try:
                scenario.send_goal(4.75, radians(-90.0))
                scenario.spin_until(lambda: len(scenario.commands) >= 20)
                assert not any(map(moving, scenario.commands)), (
                    "escaped toward a goal unavailable in the ordinary heading cell"
                )
                print("PASS: a fractional negative heading checks the ordinary outlet", flush=True)
            finally:
                process.terminate()
                process.wait(timeout=10)
                log.seek(0)
                print(log.read(), flush=True)
    finally:
        node.destroy_node()


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("boundary_recovery_regression")
    scenario = Scenario(node)
    scenario.publish_maps()
    executable = Path(__file__).resolve().parents[1] / "vi_ros2_ws/install/lib/vi_planner/vi_planner"
    command = [
        str(executable), "--ros-args", "-p", "vi_threads:=1",
        "-p", "solver:=frontier2d_sparse_compact", "-p", "global_sweep:=false",
        "-p", "map_penalty_radius:=0.0", "-p", "scan_penalty:=0",
        "-p", "control_frequency:=1.0",
        "-p", "goal_margin_radius:=0.75", "-p", "external_pose_max_age_sec:=0.5",
        "-p", "boundary_recovery_radius_m:=2.0", "-p", "boundary_recovery_mask_topic:=permit_escape",
        "-p", "boundary_recovery_blind_rear_deg:=80.0", "-p", "value_publish_interval_ms:=-1",
    ]
    try:
        with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            try:
                scenario.send_goal()
                scenario.spin_until(lambda: len(scenario.commands) >= 10)
                assert not any(map(moving, scenario.commands)), "moved without a scan"
                print("PASS: a boundary pose waits without a fresh scan", flush=True)

                scenario.scan_enabled = True
                scenario.spin_until(lambda: any(moving(cmd) for cmd in scenario.commands))
                assert 0.0 < scenario.commands[-1].linear.x <= 0.10
                scenario.spin_until(lambda: scenario.commands[-1].linear.x > 0.2)
                assert scenario.x >= 4.0, "normal motion began while still in the permission band"
                print("PASS: low-speed boundary escape hands off to the same goal", flush=True)

                scenario.x = 3.4
                scenario.commands.clear()
                scenario.spin_until(lambda: scenario.commands and
                                    0.0 < scenario.commands[-1].linear.x <= 0.10)
                scenario.scan_enabled = False
                checkpoint = len(scenario.commands)
                scenario.spin_until(
                    lambda: len(scenario.commands) > checkpoint and not moving(scenario.commands[-1]),
                    timeout=0.7,
                )
                assert scenario.x < 4.0, "the robot left the recovery band without scan updates"
                print("PASS: scan expiry interrupts a running escape", flush=True)
            finally:
                process.terminate()
                process.wait(timeout=10)
                log.seek(0)
                print(log.read(), flush=True)
        verify_fractional_yaw_outlet(executable)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
