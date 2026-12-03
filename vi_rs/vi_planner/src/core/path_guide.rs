//! Track progress along a checked standalone plan without adding drive actions.

use vi_lib::ctrl::unicycle_step;

use super::{pose_to_cell, Decision, FollowKind, PathPose, PlannerCore, PoseView};

pub struct PathGuide {
    path: Vec<PathPose>,
    cursor: usize,
}

impl PathGuide {
    pub fn new(path: Vec<PathPose>) -> Self {
        Self { path, cursor: 0 }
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
