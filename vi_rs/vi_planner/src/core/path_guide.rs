//! Track progress along a checked standalone plan without adding drive actions.

use vi_lib::ctrl::unicycle_step;

use super::{pose_to_cell, Decision, FollowKind, PathPose, PlannerCore, PoseView};

pub struct PathGuide {
    path: Vec<PathPose>,
    distance_along_path: Vec<f64>,
    bends: Vec<(f64, f64)>,
    cursor: usize,
}

impl PathGuide {
    pub fn new(path: Vec<PathPose>) -> Self {
        let distance_along_path: Vec<_> = std::iter::once(0.0)
            .chain(path.windows(2).scan(0.0, |distance, p| {
                *distance += (p[1].x - p[0].x).hypot(p[1].y - p[0].y);
                Some(*distance)
            }))
            .take(path.len())
            .collect();
        let mut bends: Vec<(f64, f64)> = Vec::new();
        for (i, &s) in distance_along_path.iter().enumerate() {
            let at = |meters| path.get(distance_along_path.partition_point(|&p| p < s + meters));
            let (Some(in_end), Some(out_start), Some(out_end)) = (at(2.0), at(4.0), at(6.0)) else {
                break;
            };
            let enter = (in_end.y - path[i].y).atan2(in_end.x - path[i].x);
            let leave = (out_end.y - out_start.y).atan2(out_end.x - out_start.x);
            let angle = leave - enter;
            if angle.sin().atan2(angle.cos()).abs().to_degrees() < 105.0 {
                continue;
            }
            let start = (s - 4.0).max(0.0);
            let end = s + 10.0;
            if let Some(previous) = bends.last_mut().filter(|(_, end)| *end >= start) {
                previous.1 = end;
            } else {
                bends.push((start, end));
            }
        }
        Self {
            path,
            distance_along_path,
            bends,
            cursor: 0,
        }
    }

    fn target(&mut self, pose: PoseView) -> Option<PathPose> {
        const SEARCH_AHEAD_M: f64 = 1.7;
        const LOOK_AHEAD_M: f64 = 0.7;
        let mut nearest = self.cursor;
        let mut distance = f64::INFINITY;
        let mut ahead = 0.0;
        for (offset, p) in self.path.get(self.cursor..)?.iter().enumerate() {
            let index = self.cursor + offset;
            if offset > 0 {
                let prev = self.path[index - 1];
                ahead += (p.x - prev.x).hypot(p.y - prev.y);
            }
            if ahead > SEARCH_AHEAD_M {
                break;
            }
            let d = (p.x - pose.x).hypot(p.y - pose.y);
            if d < distance {
                nearest = index;
                distance = d;
            }
        }
        if distance > LOOK_AHEAD_M {
            return None;
        }
        self.cursor = nearest;
        let mut ahead = 0.0;
        for pair in self.path[nearest..].windows(2) {
            ahead += (pair[1].x - pair[0].x).hypot(pair[1].y - pair[0].y);
            if ahead >= LOOK_AHEAD_M {
                return Some(pair[1]);
            }
        }
        None
    }

    pub fn decide(&mut self, core: &PlannerCore, pose: PoseView) -> Option<Decision> {
        if self.bends.is_empty() {
            return None;
        }
        let goal_radius = core
            .build
            .goal_plan_radius?
            .max(core.build.goal_margin_radius);
        if core.cfg.follow_controller != FollowKind::Greedy
            || core.cfg.scan_collision_radius <= 0.0
            || !core
                .goal_distance(pose.x, pose.y)
                .is_some_and(|d| d > goal_radius.max(3.0))
        {
            return None;
        }
        let vi = &core.local()?.base;
        let target = self.target(pose)?;
        let s = self.distance_along_path[self.cursor];
        if !self
            .bends
            .iter()
            .any(|&(start, end)| start <= s && s <= end)
        {
            return None;
        }
        let (ix, iy, _) = pose_to_cell(vi, pose.x, pose.y, pose.yaw_rad);
        let goal_distance = vi.goal_cell_distance().squared_at(ix, iy);
        let (_, action) = vi
            .actions
            .iter()
            .filter_map(|a| {
                let motion = (a.delta_fw, a.delta_rot);
                if !a.available_at(goal_distance) || !core.action_clear(pose, motion) {
                    return None;
                }
                // Compare the arc the velocity command will drive, not a straight step.
                let (x, y, heading) = unicycle_step(
                    pose.x,
                    pose.y,
                    pose.yaw_rad,
                    motion.0,
                    motion.1.to_radians(),
                    0.6,
                );
                let dx = target.x - x;
                let dy = target.y - y;
                let angle = dy.atan2(dx) - heading;
                let rank = dx.hypot(dy) + 0.35 * angle.sin().atan2(angle.cos()).abs();
                Some((rank, a))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        core.clear_running_action();
        Some(Decision::Action {
            id: usize::try_from(action.id).ok(),
            fw: action.delta_fw,
            rot_deg: action.delta_rot,
        })
    }
}
