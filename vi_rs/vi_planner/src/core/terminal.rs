//! Continuous arrival inside a compact planning seed.
use std::f64::consts::{PI, TAU};

use vi_lib::ctrl::unicycle_step;

use super::rollout_recovery::{map_motion_free, map_segment_free};
use super::{
    is_final, AtomicBool, Decision, Ordering, PathPose, PlanError, PlannerCore, PoseView,
    ScanCollision, ValueIterator,
};

impl PlannerCore {
    pub(super) fn is_terminal_cell(&self, vi: &ValueIterator, x: i32, y: i32) -> bool {
        self.build.goal_plan_radius.is_some()
            && (0..vi.cell_num_t).any(|heading| is_final(vi, x, y, heading))
    }

    pub(super) fn finish_goal(&self, pose: PoseView, collision: &ScanCollision) -> Decision {
        let Some(goal) = self.cached.as_ref() else {
            return Decision::NoAction;
        };
        let radius = self.cfg.scan_collision_radius;
        let current = PathPose {
            x: pose.x,
            y: pose.y,
            yaw: pose.yaw_rad,
        };
        if !self.permits_segment(current, current)
            || !map_segment_free(&self.build.grid, current, current, radius)
            || collision.overlaps(pose, radius)
        {
            return Decision::NoAction;
        }
        let tolerance = self.build.goal_margin_radius;
        let goal_yaw = f64::from(goal.goal_t_deg).to_radians();
        let yaw_tolerance = f64::from(self.build.goal_margin_theta).to_radians();
        if (goal.goal_x - pose.x).hypot(goal.goal_y - pose.y) <= tolerance
            && angle_error(pose.yaw_rad, goal_yaw) <= yaw_tolerance
        {
            return Decision::Goal;
        }

        let score = |p: PathPose| {
            let (dx, dy) = (goal.goal_x - p.x, goal.goal_y - p.y);
            let distance = dx.hypot(dy);
            if distance <= tolerance {
                (false, angle_error(p.yaw, goal_yaw))
            } else {
                let bearing = dy.atan2(dx);
                let facing = angle_error(p.yaw, bearing);
                (
                    true,
                    (distance - tolerance) + distance * 0.3 * facing.min(PI - facing),
                )
            }
        };
        // Progress from outside to inside must win before comparing heading errors.
        let compare =
            |a: &(bool, f64), b: &(bool, f64)| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1));
        let score_now = score(current);
        self.build
            .actions
            .iter()
            .filter_map(|action| {
                if !action.available_at(0.0) {
                    return None;
                }
                let (fw, rot_deg) = (action.delta_fw, action.delta_rot);
                if !self.permits_motion(pose, fw, rot_deg)
                    || collision.blocks(pose, fw, rot_deg, radius)
                    || !map_motion_free(&self.build.grid, pose, (fw, rot_deg), radius)
                {
                    return None;
                }
                let omega = rot_deg.to_radians();
                const STEP: f64 = 0.25;
                let mut best = score_now;
                for i in 1..=4 {
                    let (x, y, yaw) = unicycle_step(
                        current.x,
                        current.y,
                        current.yaw,
                        fw,
                        omega,
                        f64::from(i) * STEP,
                    );
                    let next = PathPose { x, y, yaw };
                    let projected = score(next);
                    if compare(&projected, &best).is_lt() {
                        best = projected;
                    }
                }
                compare(&best, &score_now).is_lt().then_some((
                    best,
                    Decision::Action {
                        id: usize::try_from(action.id).ok(),
                        fw,
                        rot_deg,
                    },
                ))
            })
            .min_by(|(a, _), (b, _)| compare(a, b))
            .map_or(Decision::NoAction, |(_, action)| action)
    }

    pub(super) fn extend_terminal_path(
        &self,
        poses: &mut Vec<PathPose>,
        collision: &ScanCollision,
        cancel: &AtomicBool,
    ) -> Result<bool, PlanError> {
        // Discard the nominal-goal chord added by the legacy rollout. The
        // terminal controller checks every commanded arc before extending this path.
        poses.pop();
        let Some(mut last) = poses.last().copied() else {
            return Ok(false);
        };
        const STEP: f64 = 0.1;
        for _ in 0..200 {
            if cancel.load(Ordering::Relaxed) {
                return Err(PlanError::Cancelled);
            }
            let pose = PoseView {
                x: last.x,
                y: last.y,
                yaw_rad: last.yaw,
            };
            match self.finish_goal(pose, collision) {
                Decision::Goal => return Ok(true),
                Decision::NoAction => return Ok(false),
                Decision::Action { fw, rot_deg, .. } => {
                    let (x, y, yaw) =
                        unicycle_step(last.x, last.y, last.yaw, fw, rot_deg.to_radians(), STEP);
                    last = PathPose { x, y, yaw };
                    poses.push(last);
                }
            }
        }
        Ok(false)
    }
}

fn angle_error(a: f64, b: f64) -> f64 {
    ((a - b + PI).rem_euclid(TAU) - PI).abs()
}
