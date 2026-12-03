//! A read-only escape field, independent of the goal field and its solvers.
mod arc;
mod field;
mod grid;
mod motion;

use std::collections::HashMap;
use vi_lib::action::{Action, GoalCellDistance};
use vi_lib::bridge::PoseView;
use vi_lib::msg::OccupancyGrid;
use vi_lib::params::PROB_BASE;
use vi_lib::planner::PolicyView;
use vi_lib::State;

use super::{BuildParams, PlannerCore};
use field::{Field, Motion};
use grid::Grid;
pub use motion::{RecoveryDrive, RecoveryScan};

type Cell = (i32, i32, usize);

#[derive(Clone, Copy, PartialEq)]
enum Terrain {
    Hard,
    Outside,
    Outlet,
    Band,
}

pub(super) struct BoundaryRecovery {
    field: Field,
    physical: OccupancyGrid,
    resolution: f64,
    headings: i32,
}

impl PlannerCore {
    /// The permission mask is aligned with the original map. Only an explicit
    /// `100` may mark a known planning-only exclusion; unknown is never opened.
    pub fn with_boundary_recovery(
        mut self,
        mut physical: OccupancyGrid,
        permission: Option<&[i8]>,
        radius_m: f64,
    ) -> Option<Self> {
        if let Some(mask) = permission {
            if mask.len() != physical.data.len() {
                return None;
            }
            for (v, &allowed) in physical.data.iter_mut().zip(mask) {
                match (allowed, *v) {
                    (0, _) => {}
                    (100, 100) => *v = 0,
                    _ => return None,
                }
            }
        }
        self.boundary_recovery = Some(BoundaryRecovery::build(&self.build, physical, radius_m)?);
        Some(self)
    }

    /// The ordinary controller is still responsible for every pose with its
    /// own action. Without one, greedy neighbor borrowing cannot bypass recovery.
    pub fn boundary_recovery_needed(&self, pose: PoseView) -> bool {
        !self.at_safe_arrival_pose(pose) && self.boundary_recovery.as_ref().is_some_and(|recovery| {
            recovery.cell(pose).is_none()
                || !self.local().is_some_and(|local| {
                    let vi = &local.base;
                    let (x, y, t) = vi_lib::planner::pose_to_cell(vi, pose.x, pose.y, pose.yaw_rad);
                    self.is_terminal_cell(vi, x, y)
                        || super::is_final(vi, x, y, t)
                        || super::action_at(vi, (x, y, t), (x, y)).is_some()
                })
        })
    }

    pub fn clear_running_action(&self) {
        *super::lock(&self.running_action) = None;
    }

    pub fn boundary_drive(&self, pose: PoseView, scan: &RecoveryScan) -> Option<RecoveryDrive> {
        let recovery = self.boundary_recovery.as_ref()?;
        let cell = recovery.cell(pose)?;
        let cached = self.cached.as_ref()?;
        let choose = |policy: &dyn PolicyView| {
            recovery.choose(cell, policy, &self.build.actions, |motion| {
                let drive = recovery.drive(pose, motion)?;
                self.boundary_drive_safe(pose, &drive, drive.duration, scan)
                    .then_some(drive)
            })
        };
        match &cached.field {
            super::Field::Dense(vi) => choose(&vi.base),
            super::Field::Compact(compact) => choose(&compact.policy()),
        }
    }

    pub fn boundary_drive_safe(
        &self,
        pose: PoseView,
        drive: &RecoveryDrive,
        remaining: f64,
        scan: &RecoveryScan,
    ) -> bool {
        let Some(goal) = self.cached.as_ref() else { return false };
        let (dx, dy) = (pose.x - goal.goal_x, pose.y - goal.goal_y);
        if !self.build.actions[drive.action].available_at(dx * dx + dy * dy) {
            return false;
        }
        self.permits_motion(
            pose,
            drive.linear * remaining,
            drive.angular.to_degrees() * remaining,
        ) && self.boundary_recovery.as_ref().is_some_and(|recovery| {
            recovery.safe(pose, drive, remaining, self.cfg.scan_collision_radius, scan)
        })
    }

    /// The destination rank must be strictly lower before another primitive.
    pub fn boundary_drive_progressed(&self, pose: PoseView, drive: &RecoveryDrive) -> bool {
        self.boundary_recovery.as_ref().is_some_and(|recovery| {
            recovery
                .cell(pose)
                .and_then(|cell| recovery.field.rank(cell))
                .is_some_and(|rank| rank < drive.rank)
        })
    }
}

impl BoundaryRecovery {
    fn build(build: &BuildParams, physical: OccupancyGrid, radius_m: f64) -> Option<Self> {
        let grid = &build.grid;
        let resolution = grid.resolution;
        if !(radius_m.is_finite() && radius_m > 0.0 && resolution.is_finite() && resolution > 0.0) {
            return None;
        }
        let geometry = Grid::new(grid)?;
        let physical_grid = Grid::new(&physical)?;
        if grid.origin_x != physical.origin_x
            || grid.origin_y != physical.origin_y
            || build.theta_cell_num <= 0
        {
            return None;
        }
        let margin = (build.map_penalty_radius / resolution).ceil() as i32;
        let radius_cells = radius_m / resolution;
        if radius_cells > 128.0 {
            return None;
        }
        let n = radius_cells.ceil() as i32;
        let offsets = (-(n.min(grid.height))..=n.min(grid.height))
            .flat_map(|y| (-(n.min(grid.width))..=n.min(grid.width)).map(move |x| (x, y)))
            .filter(|&(x, y)| f64::from(x).hypot(f64::from(y)) <= radius_cells + 1e-6)
            .collect::<Vec<_>>();
        let mut terrain = Vec::with_capacity(grid.data.len());
        for y in 0..grid.height {
            for x in 0..grid.width {
                let wx = grid.origin_x + (f64::from(x) + 0.5) * resolution;
                let wy = grid.origin_y + (f64::from(y) + 0.5) * resolution;
                let no_entry = build.static_costmap.as_ref().is_some_and(|map| {
                    geometry
                        .index(x, y)
                        .is_some_and(|index| map.no_entry(index))
                });
                let kind = if no_entry || !physical_grid.free_at(wx, wy) {
                    Terrain::Hard
                } else if geometry.value(x, y) != Some(0)
                    || (margin > 0
                        && State::from_occupancy(
                            x,
                            y,
                            0,
                            grid,
                            margin,
                            build.map_penalty,
                            grid.width,
                        )
                        .penalty
                            > PROB_BASE)
                {
                    Terrain::Band
                } else {
                    Terrain::Outlet
                };
                terrain.push(kind);
            }
        }
        let width = usize::try_from(grid.width).ok()?;
        let mut distant = Vec::new();
        for (index, &kind) in terrain.iter().enumerate() {
            if kind != Terrain::Band {
                continue;
            }
            let x = i32::try_from(index % width).ok()?;
            let y = i32::try_from(index / width).ok()?;
            if !offsets.iter().any(|&(dx, dy)| {
                geometry
                    .index(x + dx, y + dy)
                    .is_some_and(|i| terrain[i] == Terrain::Outlet)
            }) {
                distant.push(index);
            }
        }
        for index in distant {
            terrain[index] = Terrain::Outside;
        }
        let field = Field::build(build, terrain)?;
        Some(Self {
            field,
            physical,
            resolution,
            headings: build.theta_cell_num,
        })
    }

    fn cell(&self, pose: PoseView) -> Option<Cell> {
        if !pose.x.is_finite() || !pose.y.is_finite() || !pose.yaw_rad.is_finite() {
            return None;
        }
        let x = ((pose.x - self.physical.origin_x) / self.resolution).floor() as i32;
        let y = ((pose.y - self.physical.origin_y) / self.resolution).floor() as i32;
        let degrees = 180.0 * pose.yaw_rad / std::f64::consts::PI;
        let t = (degrees.rem_euclid(360.0) / (360.0 / f64::from(self.headings))).floor() as usize;
        Some((
            x,
            y,
            t.min(usize::try_from(self.headings).ok()?.checked_sub(1)?),
        ))
    }

    fn choose(
        &self,
        cell: Cell,
        policy: &dyn PolicyView,
        actions: &[Action],
        mut command: impl FnMut(Motion) -> Option<RecoveryDrive>,
    ) -> Option<RecoveryDrive> {
        let (gx, gy, _) = policy.goal();
        let distance = GoalCellDistance::new(policy.map_origin(), (gx, gy), policy.xy_resolution());
        let mut live = LiveOutlets {
            field: &self.field,
            policy,
            actions,
            distance,
            memo: HashMap::new(),
            budget: 2048,
        };
        self.field
            .descending(cell)
            .find_map(|(motion, successors)| {
                let drive = command(motion)?;
                live.all_live(cell, successors).then_some(drive)
            })
    }
}

/// Walk only the decreasing DAG in the cached band. The outlet goals may
/// change without touching the ranks; cap work under the follow-loop lock.
struct LiveOutlets<'a> {
    field: &'a Field,
    policy: &'a dyn PolicyView,
    actions: &'a [Action],
    distance: GoalCellDistance,
    memo: HashMap<Cell, bool>,
    budget: usize,
}

impl LiveOutlets<'_> {
    fn all_live(&mut self, (x, y, _): Cell, outcomes: &[Cell]) -> bool {
        outcomes
            .iter()
            .all(|&(dx, dy, t)| self.live((x + dx, y + dy, t)))
    }

    fn live(&mut self, cell: Cell) -> bool {
        if let Some(&answer) = self.memo.get(&cell) {
            return answer;
        }
        if self.budget == 0 {
            return false;
        }
        self.budget -= 1;
        let (x, y, heading) = cell;
        let answer = if self.field.rank(cell) == Some(0) {
            self.outlet_live(x, y, heading)
        } else {
            let distance = self.distance.squared_at(x, y);
            self.field
                .descending(cell)
                .any(|(motion, outcomes)| {
                    self.actions[motion.action].available_at(distance)
                        && self.all_live(cell, outcomes)
                })
        };
        self.memo.insert(cell, answer);
        answer
    }

    fn outlet_live(&self, x: i32, y: i32, heading: usize) -> bool {
        let Ok(t) = i32::try_from(heading) else {
            return false;
        };
        let bins = self.policy.cell_num().2;
        let live = |yaw_bin| {
            self.policy.is_final(x, y, yaw_bin) || self.policy.action_index(x, y, yaw_bin).is_some()
        };
        // The recovery bin contains continuous yaw; ordinary pose_to_cell_on
        // truncates signed degrees from atan2 toward zero before wrapping.
        // A bin that includes negative yaw can therefore end in either this
        // ordinary bin or the next one (including 359° -> 0°).
        live(t) && (2 * (t + 1) <= bins || live((t + 1) % bins))
    }
}
