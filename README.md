# value_iteration3

A ROS 2 planner and controller that use value iteration to drive a robot to a
goal. `vi_planner` reads an occupancy grid and computes the cost of reaching the
goal from each free cell and heading. The same value field provides the global
path and guides the robot from its current pose.

The ROS node is written in Rust. This repository also contains the Rust solvers,
an FPGA implementation and a C host reference.

## What you need running

- A map publisher on `/map` (`nav_msgs/msg/OccupancyGrid`). It must use
  transient-local durability so the node can receive the map at startup.
- A robot pose in the map frame on `/mcl_pose`
  (`geometry_msgs/msg/PoseWithCovarianceStamped`). Set `pose_topic:=amcl_pose`
  to use AMCL. The default localizer reads this topic, not a `map` → `base_link`
  TF. The node can also estimate its own pose from scans when configured to do so.
- A laser scanner publishing `sensor_msgs/msg/LaserScan` on `/scan` for local
  obstacle handling. The node interprets scan bearings relative to the robot
  pose, so the scan must be aligned with the robot frame.
- A base or simulator that accepts `geometry_msgs/msg/Twist` on `/cmd_vel`.
  In Nav2 bringup, the launch file routes commands through the velocity smoother.

## Build and run

From the repository root, with Docker running:

```bash
make ros2-docker
make ros2-build
make ros2-shell
```

Inside the shell, source the installed workspace:

```bash
source /ros2_rust_ws/install/local_setup.bash
source /workspace/vi_ros2_ws/install/local_setup.bash
```

**Without Nav2:** run the node directly. Make sure the map, pose, scan, and base
topics are reachable from the container.

```bash
ros2 run vi_planner vi_planner
```

From another shell in the same ROS graph, send a goal in the `map` frame.
Choose a reachable point on your map in place of the example coordinates:

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  '{header: {frame_id: map}, pose: {position: {x: 2.5, y: 1.5}, orientation: {w: 1.0}}}'
```

The first goal can take time to solve on a large map. The follower stops while
waiting for a pose or usable action, and at the goal. Add
`--ros-args -p standalone:=true` if you also need the `navigate_to_pose` and
`follow_waypoints` action servers.

**With Nav2:** install Nav2 in the ROS environment and use the supplied
[navigation launch file](vi_rs/vi_planner/launch/navigation_launch.py) in place
of Nav2's `navigation_launch.py`. The Docker build does not install this launch
file into the package share directory, so launch it by path from the checkout.
Provide your robot's Nav2 parameter file:

```bash
ros2 launch /workspace/vi_rs/vi_planner/launch/navigation_launch.py \
  params_file:=/path/to/nav2.yaml
```

The default `local_planner:=vi` replaces both Nav2's planner and controller
servers. With `local_planner:=nav2`, `vi_planner` serves only global planning
and Nav2 handles path following. This launch leaves `/goal_pose` to Nav2's
`bt_navigator`. If you wire up `bt_navigator` yourself, set
`subscribe_goal_pose: false` on `vi_planner` to avoid handling a goal twice.

## Topics and actions

Names shown are for a node without a namespace.

| Name | Type | Role |
|---|---|---|
| `/map` | `nav_msgs/msg/OccupancyGrid` | Default map source, read at startup |
| `/vi_costmap` | `vi_costmap_msgs/msg/Costmap` | Alternative map source, read instead of `/map` when `costmap_topic: vi_costmap` |
| `/mcl_pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | Robot pose in the map frame |
| `/scan` | `sensor_msgs/msg/LaserScan` | Local obstacle observations, best-effort QoS |
| `/goal_pose` | `geometry_msgs/msg/PoseStamped` | Direct goal input when `follow` and `subscribe_goal_pose` are both true |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | Motion or stop command, 10 Hz by default while following |
| `/value_function` | `nav_msgs/msg/OccupancyGrid` | Value field visualization |
| `/viola_pose` | `geometry_msgs/msg/PoseStamped` | Pose estimate published by the node |
| `/compute_path_to_pose` | `nav2_msgs/action/ComputePathToPose` | Compute a global path |
| `/follow_path` | `nav2_msgs/action/FollowPath` | Follow the policy toward the final pose of the supplied path; requires `follow: true` |
| `/navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | Plan and follow a goal in standalone mode |
| `/follow_waypoints` | `nav2_msgs/action/FollowWaypoints` | Visit an ordered list of goals in standalone mode |

## How planning and scan updates work

The field stores values for both map cells and heading bins. Goal states inside
the position and yaw margins have zero cost. Other values include the cost of
the chosen action and any map or scan penalties. Cells next to occupied map
cells receive a cost penalty; that band is not the robot's collision footprint.

The global planner normally follows the chosen actions to build a path. If
that rollout cycles, a bounded search tries other actions, using the value
field to guide the search. It checks every returned segment against occupied
and unknown cells in the planning grid, including the segment to the exact goal,
and checks the latest scan when the footprint radius is nonzero. If no route
is found within the search limits, planning still reports the loop. This does
not change the policy or the local controller's action selection.

Laser hits add costs in a local window around the robot. Traversed beams can
reduce previous scan costs. The local Bellman sweeps repair both increases and
decreases, and the global worker propagates the changes when enabled. Scan cost
changes do not discard the current policy while repair is in progress. With
`global_sweep: false`, local updates keep the global field frozen.

The default `greedy` follower also checks its circular footprint along the
next second of motion against the latest scan hits, projected from the
observation pose. If the chosen action is blocked, it tries the lowest-cost
unblocked action or stops. An action can move away from a hit already inside
the footprint. This check is independent of `scan_penalty` and
`scan_quality_gate`. It does not change the global plan and does not apply to
DWA, MPPI, or QMDP.

With `goal_plan_radius` set, standalone greedy following can use its checked
plan to choose among the configured actions at sharp reversals. It checks each
candidate against the map and current scan. Other parts of the route, the
approach to the goal, and cases without a safe guided action use the usual
policy. With a fresh scan, the standalone follower can also recover from
repeated turns in place by taking a checked sequence that temporarily
increases the value cost. Nav2 `FollowPath` is unchanged.

### Static costmap instead of an occupancy grid

Set `costmap_topic: vi_costmap` and publish one `vi_costmap_msgs/msg/Costmap`
with reliable, transient-local QoS. The planner subscribes only to that topic,
not `/map`. With an empty `costmap_topic` (the default), it subscribes only to
`/map`. A missing selected map or a frame other than `global_frame` stops
startup. The costmap supplies its own dimensions, resolution, and axis-aligned
origin; the data is row-major from that origin. Invalid costmap geometry stops
startup too. Restart to change the input or multiplier.

`0` adds no cost, `1`–`254` add `pixel × costmap_multiplier` in VI action-cost
units, and `255` marks a no-entry cell even when the multiplier is zero. For
example, `5 × 2.0` adds `10` to the cost of landing in that cell. Copy every
wall and prohibited region into the costmap as `255`: the planner does not
read obstacles from `/map` in this mode. Built-in localization also uses
these cells as occupied. This is not a Nav2 costmap; its byte values are not
interchangeable.

With `map_scale > 1`, each block keeps its largest cost-layer byte, including
`255`. Published paths and motion commands check the swept footprint against
the no-entry cells (`scan_collision_radius`; zero still checks the
centreline). A laser observation cannot clear this layer. Leave
`map_clear_from_scan` and `dwa_lethal_penalty` at their defaults when enabling
the layer; scan clearing and the DWA numeric rejection threshold cannot be
combined with this input.

### Boundary recovery

Set `boundary_recovery_radius_m` above zero to replace greedy neighbor borrowing
when the current state has no policy. This is for external localization, with
`external_pose_max_age_sec` and `scan_collision_radius` both above zero and
`map_clear_from_scan` off. It does not change `/map`, `map_penalty`, the
published path, or the route to the navigation goal.

At startup, the planner caches a small escape field over the boundary band:
high-cost map-margin cells and planning exclusions within the configured
distance of free, unpenalized cells. The latter include downsampled exclusions
only where the original map allows the motion. To mark other planning-only
exclusions, publish an optional `nav_msgs/msg/OccupancyGrid` on
`boundary_recovery_mask_topic` with reliable, transient-local QoS. Its geometry
must match the selected map exactly. Use `100` only on known occupied cells independently
verified to be physically clear and legal to use for escape; use `0` elsewhere.
Do not tag walls, restricted areas, or unknown cells. Costmap `255`
is always no-entry, including when the mask marks the same cell. Restart to
change the startup snapshot.

The escape rank is `0` at an outlet, `1` one safe model action away, and so
on. With a base of `10000` the ranks correspond to `10001`, `10002`, etc.;
they are not costs added to the navigation field. Every possible landing
cell must strictly lower rank, and the current goal must have a policy
at the outlets. The cache does not need to be rebuilt when the goal changes.

The robot first stops, then uses at most `0.10 m/s` and `0.35 rad/s` for
escape. The escape loop targets a period no longer than 100 ms, even when
normal following runs more slowly. Each command requires a fresh base-frame scan and clearance along
its swept footprint. An unobserved direction cannot be used to extend the
swept area. If a sensor filter hides a rear sector, set
`boundary_recovery_blind_rear_deg` to its full width, even if the filter
uses infinity for discarded returns. The planner stops on missing input,
lost progress, or expiry of the 20-second attempt, and resumes the same
goal when there is a normal policy at the reported pose. This is not a
localizer and does not correct a bad pose estimate.

## Parameters

These are built-in defaults. See [the parameter definitions](vi_rs/vi_planner/src/node/params.rs)
for the full list. Put overrides under `vi_planner.ros__parameters` in a ROS 2
YAML file, then pass it with `--ros-args --params-file` or use the Nav2 launch
file's `params_file` argument.

| Parameter | Default | Meaning |
|---|---|---|
| `global_frame` | `map` | Map and goal frame |
| `pose_topic` / `scan_topic` | `mcl_pose` / `scan` | Robot pose and scan inputs |
| `theta_cell_num` | `60` | Number of heading bins |
| `goal_margin_radius` / `goal_margin_theta` | `0.3` / `15.0` | Goal tolerances in metres and degrees |
| `map_penalty_radius` / `map_penalty` | `0.2` / `10000` | Map obstacle cost band in metres and its penalty |
| `costmap_topic` / `costmap_multiplier` | empty / `1.0` | Topic to use instead of `/map`, and nonnegative scale for its soft costs |
| `local_xy_range` | `1.0` | Local window half-width in metres |
| `scan_penalty_radius` / `scan_penalty` | `0.1` / `10000` | Scan hit cost band in metres and its penalty; zero penalty disables hit cost injection |
| `scan_collision_radius` | `0.2` | Footprint radius in metres for greedy following and global loop recovery; `0` disables the scan check, but recovery still checks the centreline against the planning grid |
| `boundary_recovery_radius_m` | `0.0` | Cache the escape band up to this distance in metres (`0` disables, range `0`–`5`) |
| `boundary_recovery_mask_topic` | empty | Optional startup permission mask for known planning-only exclusions |
| `boundary_recovery_scan_frame` | `base_footprint` | Frame centered on the robot and aligned with its forward axis |
| `boundary_recovery_blind_rear_deg` | `0.0` | Full width of the unobserved rear sector, in degrees |
| `control_frequency` | `10.0` | Follow loop frequency in Hz |
| `follow_controller` | `greedy` | Local controller: `greedy`, `dwa`, or `mppi` |
| `local_cpu_share` / `global_cpu_share` | `0.6` / `0.2` | CPU budgets in units of one thread; the global worker is single-threaded |
| `subscribe_goal_pose` | `true` | Accept direct goal poses when `follow: true`, regardless of `standalone` |
| `standalone` | `false` | Enable the `navigate_to_pose` and `follow_waypoints` actions |

Use `map_penalty_radius` and `map_penalty` in place of `safety_radius` and
`safety_radius_penalty` from older configurations. The old names have no aliases.
`local_cpu_share: 4.0` budgets the equivalent of four threads, not a fraction of
all host threads or a guarantee of speedup.

## Actions

The built-in action table is:

```yaml
vi_planner:
  ros__parameters:
    action_names:        ["forward", "back", "right", "rightfw", "left", "leftfw"]
    action_forward_m:    [0.3, -0.2, 0.0, 0.2, 0.0, 0.2]
    action_rotation_deg: [0.0, 0.0, -20.0, -20.0, 20.0, 20.0]
    action_costs_s:      [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

The arrays must have the same nonzero length. Negative distance means backward
and negative rotation means clockwise. If `action_costs_s` is omitted, every
configured action costs one second. Costs must be finite and positive, with a
range from `1 / 262144` to `1,000,000` seconds. They round down to multiples of
`1 / 262144` seconds. The costs affect which policy is chosen; they do not change
the speed or duration of an individual action.

## ROS 2 tests

```bash
make ros2-docker
make ros2-test
```

The test target builds and installs the release node, runs the planner core
tests, then drives the installed node through ROS actions. The integration test
checks stopping while waiting, cancellation, resuming on a pose update, and
handling a scan after the robot's pose changes.

The [CI workflow](.github/workflows/ci.yml) tests Humble, Jazzy, and Lyrical.
The Docker targets default to Humble. To test Jazzy or Lyrical locally, use a
separate checkout and pass `VI_ROS_DISTRO=jazzy` or `VI_ROS_DISTRO=lyrical` to
both commands.

## Tests without ROS

```bash
nix-shell
make test-host
make rs-test
```

`make test-host` checks the C reference and driver without an FPGA.
`make rs-test` runs the Rust workspace tests and benchmark smoke test. If a ROS
build has generated `.cargo/config.toml`, run the solver tests from outside the
repository so Cargo does not load the ROS crate overrides:

```bash
cd /tmp
cargo test --manifest-path /path/to/value_iteration3/vi_rs/Cargo.toml -p vi_lib
```

The Nix shell provides build tools and the Docker client. It does not install
ROS 2, MATLAB, Vivado, or Vitis.

## Differences from value_iteration3_cpp

| | `value_iteration3_cpp` | `value_iteration3` |
|---|---|---|
| Map input | `GetMap` service, with occupancy or raw cost modes | Occupancy grid published on `/map` |
| Robot pose | `map` → `base_link` TF | Pose topic by default; optional internal localization |
| Goal input | `/goal_pose` | `/goal_pose` and Nav2 planning and following actions; additional navigation actions in standalone mode |
| Action configuration | `action_list` in YAML | Parallel ROS parameter arrays with per-action costs |

## License

The [ROS package manifest](vi_rs/vi_planner/package.xml) lists `vi_planner` as
Apache-2.0, maintained by nop (`noplab90@gmail.com`).
