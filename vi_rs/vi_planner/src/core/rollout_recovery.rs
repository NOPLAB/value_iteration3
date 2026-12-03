//! Bounded deterministic path search when the stochastic policy revisits the same pose.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

use vi_lib::action::GoalCellDistance;
use vi_lib::ctrl::unicycle_step;
use vi_lib::msg::OccupancyGrid;
use vi_lib::params::{MAX_COST, PROB_BASE};
use vi_lib::planner::{pose_to_cell_on, PathPose, PolicyView};
use vi_lib::state::State;

use super::{PlanError, PlannerCore, PoseView, ScanCollision};

const MAX_NODES: usize = 65_536;
// Heading and XY offsets within a cell matter to the next deterministic landing.
const SUBCELLS: f64 = 8.0;

type PoseKey = (i32, i32, i32);

struct Node {
    pose: PathPose,
    parent: Option<usize>,
    steps: usize,
    cost: u64,
}

pub(super) struct Search<'a> {
    core: &'a PlannerCore,
    policy: &'a dyn PolicyView,
    collision: &'a ScanCollision,
}

impl<'a> Search<'a> {
    pub(super) fn new(
        core: &'a PlannerCore,
        policy: &'a dyn PolicyView,
        collision: &'a ScanCollision,
    ) -> Self {
        Self { core, policy, collision }
    }

    pub(super) fn plan(
        &self,
        start: PoseView,
        tried: &[PathPose],
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<PathPose>>, PlanError> {
        let start = PathPose { x: start.x, y: start.y, yaw: start.yaw_rad };
        if cancel.load(Ordering::Relaxed) {
            return Err(PlanError::Cancelled);
        }
        let (x, y, t) = pose_to_cell_on(self.policy, start.x, start.y, start.yaw);
        let start_value = self.policy.value_at(x, y, t);
        if start_value >= MAX_COST || !self.segment_free(start, start) {
            return Ok(None);
        }
        let prefix = self.safe_prefix(start, tried, cancel)?;
        let anchor = prefix.last().copied().unwrap_or(start);
        let (x, y, theta) = self.policy.goal();
        let goal = PathPose { x, y, yaw: f64::from(theta).to_radians() };
        let goal_cells =
            GoalCellDistance::new(self.policy.map_origin(), (x, y), self.policy.xy_resolution());
        let mut seen = HashMap::from([(self.pose_key(anchor), 0)]);
        let mut queue = BinaryHeap::from([Reverse((0, 0))]);
        let mut nodes = vec![Node { pose: anchor, parent: None, steps: prefix.len(), cost: 0 }];
        let mut closest = f64::INFINITY;

        while let Some(Reverse((_, index))) = queue.pop() {
            if cancel.load(Ordering::Relaxed) {
                return Err(PlanError::Cancelled);
            }
            let Node { pose, steps, cost, .. } = nodes[index];
            if seen.get(&self.pose_key(pose)) != Some(&index) {
                continue;
            }
            let (ix, iy, it) = pose_to_cell_on(self.policy, pose.x, pose.y, pose.yaw);
            closest = closest.min((goal.x - pose.x).hypot(goal.y - pose.y));
            if self.policy.is_final(ix, iy, it) && self.segment_free(pose, goal) {
                let mut path = vec![goal];
                let mut cursor = Some(index);
                while let Some(i) = cursor {
                    path.push(nodes[i].pose);
                    cursor = nodes[i].parent;
                }
                path.reverse();
                if !prefix.is_empty() {
                    path.splice(0..1, prefix);
                }
                return Ok(Some(path));
            }
            if steps >= self.core.cfg.max_rollout_steps {
                continue;
            }

            let (sin, cos) = pose.yaw.sin_cos();
            let goal_distance_squared = goal_cells.squared_at(ix, iy);
            for action in &self.core.build.actions {
                if nodes.len() >= MAX_NODES {
                    break;
                }
                if !action.available_at(goal_distance_squared) {
                    continue;
                }
                let next = PathPose {
                    x: pose.x + action.delta_fw * cos,
                    y: pose.y + action.delta_fw * sin,
                    yaw: (pose.yaw.to_degrees() + action.delta_rot).rem_euclid(360.0).to_radians(),
                };
                let (nx, ny, nt) = pose_to_cell_on(self.policy, next.x, next.y, next.yaw);
                let value = self.policy.value_at(nx, ny, nt);
                let view = PoseView { x: pose.x, y: pose.y, yaw_rad: pose.yaw };
                if value >= MAX_COST || !self.segment_free(pose, next)
                    || !self.core.permits_motion(view, action.delta_fw, action.delta_rot)
                {
                    continue;
                }
                let next_cost = cost
                    .saturating_add(action.cost)
                    .saturating_add(self.map_penalty(nx, ny));
                let key = self.pose_key(next);
                if seen.get(&key).is_some_and(|&i| nodes[i].cost <= next_cost) {
                    continue;
                }
                let next_index = nodes.len();
                seen.insert(key, next_index);
                nodes.push(Node {
                    pose: next,
                    parent: Some(index),
                    steps: steps + 1,
                    cost: next_cost,
                });
                // VI's stochastic value is a guide, not an admissible deterministic bound.
                queue.push(Reverse((next_cost.saturating_add(value.saturating_mul(2)), next_index)));
            }
        }
        eprintln!("vi_planner: recovery tried {} nodes from ({:.2}, {:.2}); nearest {:.2} m",
                  nodes.len(), anchor.x, anchor.y, closest);
        Ok(None)
    }

    fn safe_prefix(
        &self,
        start: PathPose,
        tried: &[PathPose],
        cancel: &AtomicBool,
    ) -> Result<Vec<PathPose>, PlanError> {
        // Do not include a start-tolerance snap: it is not a checked action.
        let Some(first) = tried.first() else { return Ok(Vec::new()) };
        if first.x != start.x || first.y != start.y {
            return Ok(Vec::new());
        }
        let Some(last) = tried.last() else { return Ok(Vec::new()) };
        let repeated = self.pose_key(*last);
        let mut end = 0;
        for pair in tried.windows(2) {
            if cancel.load(Ordering::Relaxed) {
                return Err(PlanError::Cancelled);
            }
            if self.pose_key(pair[0]) == repeated || !self.segment_free(pair[0], pair[1]) {
                break;
            }
            end += 1;
        }
        Ok(tried[..=end].to_vec())
    }

    fn pose_key(&self, p: PathPose) -> PoseKey {
        let (ox, oy) = self.policy.map_origin();
        let scale = SUBCELLS / self.policy.xy_resolution();
        (
            ((p.x - ox) * scale).floor() as i32,
            ((p.y - oy) * scale).floor() as i32,
            (p.yaw.to_degrees().rem_euclid(360.0) * SUBCELLS / self.policy.t_resolution()).floor()
                as i32,
        )
    }

    fn map_penalty(&self, x: i32, y: i32) -> u64 {
        let build = &self.core.build;
        let margin = (build.map_penalty_radius / build.grid.resolution).ceil() as i32;
        State::from_occupancy(x, y, 0, &build.grid, margin, build.map_penalty, build.grid.width)
            .penalty
            .saturating_sub(PROB_BASE)
            .saturating_add(build.static_penalty((y * build.grid.width + x) as usize))
    }

    fn segment_free(&self, from: PathPose, to: PathPose) -> bool {
        if !self.core.permits_segment(from, to) {
            return false;
        }
        let radius = self.core.cfg.scan_collision_radius.max(0.0);
        if !map_segment_free(&self.core.build.grid, from, to, radius) {
            return false;
        }
        let dx = to.x - from.x;
        let dy = to.y - from.y;
        let along = PoseView { x: from.x, y: from.y, yaw_rad: dy.atan2(dx) };
        radius == 0.0
            || (!self.collision.overlaps(along, radius)
                && !self.collision.blocks(along, dx.hypot(dy), 0.0, radius))
    }
}

pub(super) fn map_motion_free(
    grid: &OccupancyGrid,
    pose: PoseView,
    (forward, rot_deg): (f64, f64),
    radius: f64,
) -> bool {
    const ARC_STEPS: u32 = 4;
    let mut from = PathPose { x: pose.x, y: pose.y, yaw: pose.yaw_rad };
    let omega = rot_deg.to_radians();
    let steps = if forward == 0.0 || omega == 0.0 { 1 } else { ARC_STEPS };
    let dt = 1.0 / f64::from(steps);
    // Each chord stays within max acceleration * dt² / 8 of the actual arc.
    let swept_radius = radius + (forward * omega).abs() * dt * dt / 8.0;
    (1..=steps).all(|i| {
        let (x, y, yaw) =
            unicycle_step(pose.x, pose.y, pose.yaw_rad, forward, omega, f64::from(i) * dt);
        let to = PathPose { x, y, yaw };
        let free = map_segment_free(grid, from, to, swept_radius);
        from = to;
        free
    })
}

pub(super) fn map_segment_free(grid: &OccupancyGrid, from: PathPose, to: PathPose, radius: f64) -> bool {
    let res = grid.resolution;
    let x0 = (from.x.min(to.x) - radius - grid.origin_x) / res;
    let x1 = (from.x.max(to.x) + radius - grid.origin_x) / res;
    let y0 = (from.y.min(to.y) - radius - grid.origin_y) / res;
    let y1 = (from.y.max(to.y) + radius - grid.origin_y) / res;
    if !(x0 >= 0.0 && y0 >= 0.0 && x1 < f64::from(grid.width) && y1 < f64::from(grid.height)) {
        return false;
    }
    let xs = (x0.ceil() as i32 - 1).max(0)..=(x1.floor() as i32);
    let ys = (y0.ceil() as i32 - 1).max(0)..=(y1.floor() as i32);
    for y in ys {
        let bottom = grid.origin_y + f64::from(y) * res;
        for x in xs.clone() {
            if grid.data[y as usize * grid.width as usize + x as usize] == 0 {
                continue;
            }
            let left = grid.origin_x + f64::from(x) * res;
            if hits_rounded_cell(
                from,
                to,
                [(left, left + res), (bottom, bottom + res)],
                radius,
            ) {
                return false;
            }
        }
    }
    true
}

fn hits_rounded_cell(
    from: PathPose,
    to: PathPose,
    [(left, right), (bottom, top)]: [(f64, f64); 2],
    radius: f64,
) -> bool {
    let expanded_x = (left - radius, right + radius);
    let expanded_y = (bottom - radius, top + radius);
    if !hits_rectangle(from, to, [expanded_x, expanded_y]) {
        return false;
    }
    // The swept disk touches the cell iff the center segment crosses a side
    // strip or comes within the radius of one of the four corners.
    if hits_rectangle(from, to, [expanded_x, (bottom, top)])
        || hits_rectangle(from, to, [(left, right), expanded_y])
    {
        return true;
    }
    let (dx, dy) = (to.x - from.x, to.y - from.y);
    let len_sq = dx * dx + dy * dy;
    [(left, bottom), (left, top), (right, bottom), (right, top)]
        .into_iter()
        .any(|(x, y)| {
            let (cx, cy) = (x - from.x, y - from.y);
            let t = if len_sq == 0.0 {
                0.0
            } else {
                ((cx * dx + cy * dy) / len_sq).clamp(0.0, 1.0)
            };
            let (ux, uy) = (cx - t * dx, cy - t * dy);
            ux * ux + uy * uy <= radius * radius
        })
}

fn hits_rectangle(from: PathPose, to: PathPose, axes: [(f64, f64); 2]) -> bool {
    let (mut enter, mut leave) = (0.0_f64, 1.0_f64);
    for ((start, end), (low, high)) in [(from.x, to.x), (from.y, to.y)].into_iter().zip(axes) {
        let delta = end - start;
        if delta == 0.0 {
            if start < low || start > high {
                return false;
            }
            continue;
        }
        let a = (low - start) / delta;
        let b = (high - start) / delta;
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
        if enter > leave {
            return false;
        }
    }
    true
}
