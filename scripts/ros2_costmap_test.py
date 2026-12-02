#!/usr/bin/env python3
"""Exercise the startup contract over ROS 2 with real transient-local publishers."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
import subprocess
import time

from ament_index_python.packages import get_package_prefix
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from vi_costmap_msgs.msg import Costmap


def start(namespace: str, use_costmap: bool) -> subprocess.Popen[str]:
    executable = Path(get_package_prefix("vi_planner")) / "lib/vi_planner/vi_planner"
    return subprocess.Popen([
        str(executable), "--ros-args", "-r", f"__ns:=/{namespace}",
        "-p", "costmap_multiplier:=2.0", "-p", "map_wait_sec:=5",
        "-p", "vi_threads:=1", "-p", "map_penalty_radius:=0.0",
        *(["-p", "costmap_topic:=vi_costmap"] if use_costmap else []),
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def check(node: Node, case: str) -> None:
    namespace = f"vip_map_{case}"
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    client = ActionClient(node, ComputePathToPose, f"/{namespace}/compute_path_to_pose")
    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.width = grid.info.height = 32
    grid.info.resolution = 0.1
    grid.info.origin.orientation.w = 1.0
    grid.info.origin.position.x = 10.0
    grid.data = [0] * (32 * 32)
    costs = Costmap()
    costs.header = grid.header
    costs.info = deepcopy(grid.info)
    costs.data = [255 if i < 32 else 5 for i in range(32 * 32)]
    if case == "invalid_occupancy":
        grid.header.frame_id = "wrong_frame"
    if case == "invalid_costmap":
        costs.header.frame_id = "wrong_frame"

    if case in ("occupancy", "invalid_occupancy", "missing"):
        publisher = node.create_publisher(OccupancyGrid, f"/{namespace}/map", qos)
        publisher.publish(grid)
    else:
        publisher = node.create_publisher(Costmap, f"/{namespace}/vi_costmap", qos)
        publisher.publish(costs)
    with start(namespace, use_costmap=case not in ("occupancy", "invalid_occupancy")) as process:
        try:
            if case in ("occupancy", "costmap"):
                deadline = time.monotonic() + 20.0
                while not client.wait_for_server(timeout_sec=0.1):
                    if process.poll() is not None:
                        raise AssertionError(process.communicate()[0])
                    assert time.monotonic() < deadline, "VIP did not become ready"
                goal = ComputePathToPose.Goal()
                goal.use_start = True
                for stamped, x in ((goal.start, 11.0), (goal.goal, 12.5)):
                    stamped.header.frame_id = "map"
                    stamped.pose.position.x = x
                    stamped.pose.position.y = 1.5
                    stamped.pose.orientation.w = 1.0
                sent = client.send_goal_async(goal)
                rclpy.spin_until_future_complete(node, sent, timeout_sec=15.0)
                assert sent.done() and sent.result().accepted
                reply = sent.result().get_result_async()
                rclpy.spin_until_future_complete(node, reply, timeout_sec=15.0)
                assert reply.done() and reply.result().status == GoalStatus.STATUS_SUCCEEDED
                assert reply.result().result.path.poses
                if case == "costmap":
                    check_motion(node, namespace, goal)
                print(f"PASS: {case} alone enables VIP planning", flush=True)
            else:
                output, _ = process.communicate(timeout=20.0)
                message = "not received within" if case == "missing" else "global_frame"
                assert process.returncode != 0 and message in output, output
                assert not client.server_is_ready()
                print(f"PASS: {case} rejects VIP startup", flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=5.0)
            client.destroy()
            node.destroy_publisher(publisher)


def check_motion(node: Node, namespace: str, plan: ComputePathToPose.Goal) -> None:
    """Exercise forwarding to cmd_vel without any occupancy-grid publisher."""
    poses = node.create_publisher(PoseWithCovarianceStamped, f"/{namespace}/mcl_pose", 10)
    goals = node.create_publisher(PoseStamped, f"/{namespace}/goal_pose", 10)
    commands: list[Twist] = []
    velocity = node.create_subscription(Twist, f"/{namespace}/cmd_vel", commands.append, 10)
    estimates: list[PoseStamped] = []
    estimate = node.create_subscription(
        PoseStamped, f"/{namespace}/viola_pose", estimates.append, 10,
    )

    def spin_until(predicate: Callable[[], bool]) -> None:
        deadline = time.monotonic() + 15.0
        while not predicate():
            assert time.monotonic() < deadline, "costmap-only follow condition timed out"
            rclpy.spin_once(node, timeout_sec=0.05)

    try:
        spin_until(lambda: poses.get_subscription_count() > 0
                   and goals.get_subscription_count() > 0
                   and node.count_publishers(f"/{namespace}/viola_pose") > 0
                   and node.count_publishers(f"/{namespace}/cmd_vel") > 0)
        pose = PoseWithCovarianceStamped()
        pose.header = plan.start.header
        pose.pose.pose = plan.start.pose
        poses.publish(pose)
        spin_until(lambda: bool(estimates))
        goals.publish(plan.goal)
        spin_until(lambda: any(cmd.linear.x > 0.0 for cmd in commands))
        print("PASS: costmap alone produces a forward command", flush=True)
    finally:
        node.destroy_subscription(estimate)
        node.destroy_subscription(velocity)
        node.destroy_publisher(goals)
        node.destroy_publisher(poses)


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("vip_costmap_regression")
    try:
        for case in ("costmap", "occupancy", "invalid_occupancy", "invalid_costmap", "missing"):
            check(node, case)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
