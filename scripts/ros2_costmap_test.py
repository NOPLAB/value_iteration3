#!/usr/bin/env python3
"""Exercise the startup contract over ROS 2 with real transient-local publishers."""

from copy import deepcopy
from pathlib import Path
import subprocess
import time

from ament_index_python.packages import get_package_prefix
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from vi_costmap_msgs.msg import Costmap


def start(namespace: str) -> subprocess.Popen[str]:
    executable = Path(get_package_prefix("vi_planner")) / "lib/vi_planner/vi_planner"
    return subprocess.Popen([
        str(executable), "--ros-args", "-r", f"__ns:=/{namespace}",
        "-p", "costmap_topic:=vi_costmap", "-p", "costmap_multiplier:=2.0",
        "-p", "map_wait_sec:=5",
    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def check(node: Node, namespace: str, aligned: bool | None) -> None:
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    map_pub = node.create_publisher(OccupancyGrid, f"/{namespace}/map", qos)
    cost_pub = node.create_publisher(Costmap, f"/{namespace}/vi_costmap", qos)
    client = ActionClient(node, ComputePathToPose, f"/{namespace}/compute_path_to_pose")
    grid = OccupancyGrid()
    grid.header.frame_id = "map"
    grid.info.width = grid.info.height = 32
    grid.info.resolution = 0.1
    grid.info.origin.orientation.w = 1.0
    grid.data = [0] * (32 * 32)
    costs = Costmap()
    costs.header = grid.header
    costs.info = deepcopy(grid.info)
    costs.data = [5] * (32 * 32)
    if aligned is False:
        costs.info.origin.position.x = 1.0

    map_pub.publish(grid)
    if aligned is not None:
        cost_pub.publish(costs)
    with start(namespace) as process:
        try:
            if aligned:
                deadline = time.monotonic() + 20.0
                while not client.wait_for_server(timeout_sec=0.1):
                    if process.poll() is not None:
                        raise AssertionError(process.communicate()[0])
                    assert time.monotonic() < deadline, "VIP did not become ready"
                print("PASS: matching retained layer enables VIP", flush=True)
            else:
                output, _ = process.communicate(timeout=20.0)
                message = "costmap must match /map" if aligned is False else "not received within"
                assert process.returncode != 0 and message in output, output
                assert not client.server_is_ready()
                print(f"PASS: {'misaligned' if aligned is False else 'missing'} layer "
                      "rejects VIP startup", flush=True)
        finally:
            if process.poll() is None:
                process.terminate()
                process.communicate(timeout=5.0)
            client.destroy()
            node.destroy_publisher(map_pub)
            node.destroy_publisher(cost_pub)


def main() -> None:
    rclpy.init()
    node = rclpy.create_node("vip_costmap_regression")
    try:
        check(node, "vip_costmap_mismatch", aligned=False)
        check(node, "vip_costmap_missing", aligned=None)
        check(node, "vip_costmap_aligned", aligned=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
