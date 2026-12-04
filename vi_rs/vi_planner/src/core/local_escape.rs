//! Bounded motion lookahead for greedy turns that can safely advance.
use vi_lib::ctrl::unicycle_step;
use vi_lib::params::MAX_COST;

use super::{pose_to_cell, Action, Decision, PlannerCore, PolicyView, PoseView, ValueIterator};

struct Step<'a> {
    pose: PoseView,
    first: Option<&'a Action>,
    cost: u64,
    rank: u64,
}

impl PlannerCore {
    pub(super) fn forward_escape(
        &self,
        vi: &ValueIterator,
        start: PoseView,
        stalled_turn: bool,
    ) -> Option<(Decision, bool)> {
        const STEPS: usize = 4;
        const BEAM: usize = 12;
        let cell = |p: PoseView| pose_to_cell(vi, p.x, p.y, p.yaw_rad);
        let (sx, sy, st) = cell(start);
        let goal_distance = vi.goal_cell_distance();
        let start_value = vi.value_at(sx, sy, st);
        let mut best = None;
        // After repeated turning without translation, the return to forward
        // motion can require a temporary increase in the discrete value.
        let mut best_rank = if stalled_turn { MAX_COST } else { start_value };
        let mut frontier = vec![Step {
            pose: start,
            first: None,
            cost: 0,
            rank: start_value,
        }];
        let mut next = Vec::with_capacity(BEAM * vi.actions.len());
        for _ in 0..STEPS {
            for step in &frontier {
                let (ix, iy, _) = cell(step.pose);
                let distance = goal_distance.squared_at(ix, iy);
                for action in &vi.actions {
                    let motion = (action.delta_fw, action.delta_rot);
                    if !action.available_at(distance) || !self.action_clear(step.pose, motion) {
                        continue;
                    }
                    let (x, y, yaw_rad) = unicycle_step(
                        step.pose.x,
                        step.pose.y,
                        step.pose.yaw_rad,
                        motion.0,
                        motion.1.to_radians(),
                        1.0,
                    );
                    let pose = PoseView { x, y, yaw_rad };
                    let (ix, iy, it) = cell(pose);
                    let cost = step.cost.saturating_add(action.cost);
                    let rank = vi.value_at(ix, iy, it).saturating_add(cost);
                    let first = step.first.unwrap_or(action);
                    if motion.0 > 0.0
                        && rank < best_rank
                        && (x - start.x).hypot(y - start.y) >= vi.xy_resolution / 2.0
                    {
                        best_rank = rank;
                        best = Some(first);
                    }
                    next.push(Step {
                        pose,
                        first: Some(first),
                        cost,
                        rank,
                    });
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable_by_key(|step| (step.rank, step.cost));
            next.truncate(BEAM);
            std::mem::swap(&mut frontier, &mut next);
            next.clear();
        }
        let action = best?;
        Some((
            Decision::Action {
                id: usize::try_from(action.id).ok(),
                fw: action.delta_fw,
                rot_deg: action.delta_rot,
            },
            best_rank >= start_value,
        ))
    }
}
