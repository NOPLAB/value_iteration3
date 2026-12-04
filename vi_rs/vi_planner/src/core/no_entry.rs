//! Continuous checks for no-entry cells and the one-way planning extension.

use vi_lib::ctrl::unicycle_step;
use vi_lib::state::MAP_EXTENSION;

use super::*;

impl PlannerCore {
    pub fn has_no_entry(&self) -> bool {
        self.build
            .static_costmap
            .as_ref()
            .is_some_and(|layer| layer.has_no_entry())
    }

    pub fn permits_motion(&self, pose: PoseView, fw: f64, rot_deg: f64) -> bool {
        if fw < 0.0 && self.in_map_extension(pose) {
            return false;
        }
        let rotation = rot_deg.to_radians();
        self.permits_sweep(fw.abs(), pose.yaw_rad, rotation, |t| {
            let (x, y, _) = unicycle_step(pose.x, pose.y, pose.yaw_rad, fw, rotation, t);
            (x, y)
        })
    }

    pub(super) fn permits_segment(&self, start: PathPose, end: PathPose) -> bool {
        let (dx, dy) = (end.x - start.x, end.y - start.y);
        self.permits_sweep(dx.hypot(dy), 0.0, 0.0, |t| (start.x + dx * t, start.y + dy * t))
    }

    pub fn in_map_extension(&self, pose: PoseView) -> bool {
        self.cfg.map_extension && self.map_cell(pose.x, pose.y) == Some(MAP_EXTENSION)
    }

    fn map_cell(&self, x: f64, y: f64) -> Option<i8> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let g = &self.build.grid;
        let ix = ((x - g.origin_x) / g.resolution).floor() as i32;
        let iy = ((y - g.origin_y) / g.resolution).floor() as i32;
        if (0..g.width).contains(&ix) && (0..g.height).contains(&iy) {
            return g.data.get(iy as usize * g.width as usize + ix as usize).copied();
        }
        None
    }

    fn permits_sweep(
        &self,
        length: f64,
        yaw: f64,
        rotation: f64,
        center: impl Fn(f64) -> (f64, f64),
    ) -> bool {
        let layer = self
            .build
            .static_costmap
            .as_ref()
            .filter(|m| m.has_no_entry());
        if layer.is_none() && !self.cfg.map_extension {
            return true;
        }
        let g = &self.build.grid;
        if !yaw.is_finite() || !rotation.is_finite()
            || !length.is_finite()
            || length > g.resolution * f64::from(g.width.max(g.height)) * 2.0
        {
            return false;
        }
        let steps = ((length / (0.5 * g.resolution)).ceil() as u32).max(1);
        if self.cfg.map_extension {
            use std::f64::consts::{FRAC_PI_2, TAU};
            let curved = length > 0.0 && rotation.abs() >= 1e-9;
            if curved && rotation.abs() > TAU {
                return false;
            }
            let grid_center = |t| {
                let (x, y) = center(t);
                [(x - g.origin_x) / g.resolution, (y - g.origin_y) / g.resolution]
            };
            let mut from = 0.0;
            let (x, y) = center(0.0);
            let mut can_use_extension = match self.map_cell(x, y) {
                Some(0) => false,
                Some(MAP_EXTENSION) => true,
                _ => return false,
            };
            // At each quadrant boundary one coordinate changes direction.
            // Between those boundaries both coordinates are monotone.
            let phase = (yaw * rotation.signum()).rem_euclid(FRAC_PI_2);
            let mut extremum = (FRAC_PI_2 - phase) / rotation.abs();
            for step in 1..=steps {
                let end = f64::from(step) / f64::from(steps);
                while curved && extremum < end {
                    if !self.permits_monotone(
                        &grid_center, from, extremum, true, &mut can_use_extension,
                    ) {
                        return false;
                    }
                    from = extremum;
                    extremum += FRAC_PI_2 / rotation.abs();
                }
                if !self.permits_monotone(&grid_center, from, end, curved, &mut can_use_extension) {
                    return false;
                }
                from = end;
            }
        }
        // The swept disk is contained in the union of sampled disks enlarged by
        // half a sample's arc length. This also catches cells touched between samples.
        let radius = self.cfg.scan_collision_radius.max(0.0) + length / (2.0 * f64::from(steps));
        (0..=steps).all(|step| {
            let (x, y) = center(f64::from(step) / f64::from(steps));
            if !x.is_finite() || !y.is_finite() {
                return false;
            }
            let Some(layer) = layer else { return true };
            let x = (x - g.origin_x) / g.resolution;
            let y = (y - g.origin_y) / g.resolution;
            let r = radius / g.resolution;
            let xmin = ((x - r).ceil() as i32).saturating_sub(1).max(0);
            let ymin = ((y - r).ceil() as i32).saturating_sub(1).max(0);
            let xmax = ((x + r).floor() as i32).min(g.width - 1);
            let ymax = ((y + r).floor() as i32).min(g.height - 1);
            for iy in ymin..=ymax {
                for ix in xmin..=xmax {
                    let left = f64::from(ix);
                    let bottom = f64::from(iy);
                    if layer.no_entry((iy * g.width + ix) as usize)
                        && (x - x.clamp(left, left + 1.0)).hypot(y - y.clamp(bottom, bottom + 1.0))
                            <= r
                    {
                        return false;
                    }
                }
            }
            true
        })
    }

    fn permits_monotone(
        &self,
        center: &impl Fn(f64) -> [f64; 2],
        from: f64,
        to: f64,
        curved: bool,
        can_use_extension: &mut bool,
    ) -> bool {
        if from == to {
            return true;
        }
        let g = &self.build.grid;
        let a = center(from);
        let b = center(to);
        let lo = [a[0].min(b[0]).floor(), a[1].min(b[1]).floor()];
        let hi = [a[0].max(b[0]).floor(), a[1].max(b[1]).floor()];
        if a.into_iter().chain(b).any(|v| !v.is_finite())
            || lo[0] < 0.0 || lo[1] < 0.0
            || hi[0] >= f64::from(g.width) || hi[1] >= f64::from(g.height)
        {
            return false;
        }
        let cell = |ix, iy| g.data[(iy * g.width + ix) as usize];
        let mut first_free = f64::INFINITY;
        let mut last_extended = f64::NEG_INFINITY;
        let crossing = |axis: usize, line: f64| {
            if line == a[axis] { return from; }
            if line == b[axis] { return to; }
            if !curved {
                return from + (to - from) * ((line - a[axis]) / (b[axis] - a[axis]));
            }
            let increasing = b[axis] > a[axis];
            let (mut low, mut high) = (from, to);
            for _ in 0..56 {
                let mid = (low + high) * 0.5;
                if (center(mid)[axis] < line) == increasing {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            (low + high) * 0.5
        };
        let axis_interval = |axis: usize, i: i32| {
            let (low, high) = (f64::from(i), f64::from(i + 1));
            if b[axis] >= a[axis] {
                (if a[axis] < low { crossing(axis, low) } else { from },
                 if b[axis] > high { crossing(axis, high) } else { to })
            } else {
                (if a[axis] > high { crossing(axis, high) } else { from },
                 if b[axis] < low { crossing(axis, low) } else { to })
            }
        };
        for iy in lo[1] as i32..=hi[1] as i32 {
            for ix in lo[0] as i32..=hi[0] as i32 {
                let (x_in, x_out) = axis_interval(0, ix);
                let (y_in, y_out) = axis_interval(1, iy);
                let (enter, exit) = (x_in.max(y_in), x_out.min(y_out));
                // Keep single-point contacts, including a vertex emitted by densify.
                if enter > exit + 8.0 * f64::EPSILON {
                    continue;
                }
                match cell(ix, iy) {
                    0 => first_free = first_free.min(enter),
                    MAP_EXTENSION if *can_use_extension => last_extended = last_extended.max(exit),
                    _ => return false,
                }
            }
        }
        if first_free < last_extended {
            return false;
        }
        *can_use_extension &= first_free.is_infinite();
        true
    }
}
