//! Independent map and robot-frame checks for a slow recovery primitive.
use std::f64::consts::TAU;

use vi_lib::bridge::PoseView;
use vi_lib::ctrl::unicycle_step;

use super::{BoundaryRecovery, Grid, Motion, Terrain};

const MAX_LINEAR: f64 = 0.10;
const MAX_ANGULAR: f64 = 0.35;
const SAMPLE_STEP: f64 = 0.025;
// Allow for scan/control age and deceleration after a stop command.
const CLEARANCE_PAD: f64 = 0.15;

impl Motion {
    pub(super) fn duration(self) -> Option<f64> {
        let duration = (self.fw.abs() / MAX_LINEAR).max(self.rot.abs() / MAX_ANGULAR);
        (self.fw.is_finite() && self.rot.is_finite() && 0.0 < duration && duration <= 8.0)
            .then_some(duration)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RecoveryDrive {
    pub linear: f64,
    pub angular: f64,
    pub duration: f64,
    pub(super) rank: u8,
    pub(super) action: usize,
}

/// A complete base-frame observation. A partial or malformed scan never
/// authorizes motion, including backward motion or an in-place turn.
pub struct RecoveryScan {
    hits: Vec<(f64, f64)>,
    unobserved: Vec<(f64, f64)>,
    min: f64,
    max: f64,
    step: f64,
}

impl RecoveryScan {
    pub fn new(
        angle: f32,
        step: f32,
        min: f32,
        max: f32,
        ranges: &[f32],
        rear_blind_rad: f64,
    ) -> Option<Self> {
        let (angle, step, min, max) = (
            f64::from(angle),
            f64::from(step),
            f64::from(min),
            f64::from(max),
        );
        let span = step.abs() * f64::from(u32::try_from(ranges.len()).ok()?);
        if !angle.is_finite()
            || !(0.0 < step.abs() && step.abs() <= 2_f64.to_radians())
            || (span - TAU).abs() > 1.5 * step.abs()
            || !(min >= 0.0 && max.is_finite() && max > min)
        {
            return None;
        }
        let mut hits = Vec::new();
        let mut unobserved = Vec::new();
        for (index, &range) in (0_u32..).zip(ranges) {
            let r = f64::from(range);
            let (sin, cos) = (angle + f64::from(index) * step).sin_cos();
            if (rear_blind_rad > 0.0 && cos <= -(rear_blind_rad * 0.5).cos())
                || !(r == f64::INFINITY || (r.is_finite() && r > 0.0 && r >= min && r <= max))
            {
                unobserved.push((cos, sin));
                continue;
            }
            if r == f64::INFINITY {
                continue;
            }
            hits.push((r * cos, r * sin));
        }
        (!hits.is_empty()).then_some(Self {
            hits,
            unobserved,
            min,
            max,
            step: step.abs(),
        })
    }

    fn clear(&self, x: f64, y: f64, radius: f64) -> bool {
        let displacement = x.hypot(y);
        let reach = displacement + radius;
        if self.min >= radius || reach >= self.max {
            return false;
        }
        let radius = radius + reach * self.step;
        self.hits
            .iter()
            .all(|&(hx, hy)| (hx - x).hypot(hy - y) > radius)
            && (displacement == 0.0
                || self.unobserved.iter().all(|&(cos, sin)| {
                    // With nonpositive projection onto this ray there is no new
                    // swept area beyond the starting disc. Include the whole beam bin.
                    cos * x + sin * y <= -displacement * (self.step * 0.5).sin()
                }))
    }
}

impl BoundaryRecovery {
    pub(super) fn drive(&self, pose: PoseView, motion: Motion) -> Option<RecoveryDrive> {
        let rank = self.field.rank(self.cell(pose)?)?;
        let duration = motion.duration()?;
        Some(RecoveryDrive {
            linear: motion.fw / duration,
            angular: motion.rot / duration,
            duration,
            rank,
            action: motion.action,
        })
    }

    pub(super) fn safe(
        &self,
        pose: PoseView,
        drive: &RecoveryDrive,
        duration: f64,
        radius: f64,
        scan: &RecoveryScan,
    ) -> bool {
        let Some(grid) = Grid::new(&self.physical) else {
            return false;
        };
        if !(radius.is_finite() && radius > 0.0 && duration > 0.0 && duration <= drive.duration)
            || self.cell(pose).is_none()
        {
            return false;
        }
        let spacing = SAMPLE_STEP.min(grid.map.resolution * 0.5);
        let steps = ((drive.linear.abs() * duration / spacing).ceil() as u32).max(1);
        let swept_radius = radius + CLEARANCE_PAD + spacing * 0.5;
        let (s, c) = pose.yaw_rad.sin_cos();
        (0..=steps).all(|i| {
            let t = duration * (f64::from(i) / f64::from(steps));
            let (x, y, yaw) = unicycle_step(0.0, 0.0, 0.0, drive.linear, drive.angular, t);
            let world = PoseView {
                x: pose.x + c * x - s * y,
                y: pose.y + s * x + c * y,
                yaw_rad: pose.yaw_rad + yaw,
            };
            self.cell(world).is_some_and(|(ix, iy, _)| {
                matches!(self.field.terrain(ix, iy), Terrain::Band | Terrain::Outlet)
            }) && grid.disc_free(world.x, world.y, swept_radius)
                && scan.clear(x, y, swept_radius)
        })
    }
}

impl Grid<'_> {
    fn disc_free(&self, x: f64, y: f64, radius: f64) -> bool {
        let res = self.map.resolution;
        let x = x - self.map.origin_x;
        let y = y - self.map.origin_y;
        let x0 = (((x - radius) / res).ceil() as i32).saturating_sub(1);
        let x1 = ((x + radius) / res).floor() as i32;
        let y0 = (((y - radius) / res).ceil() as i32).saturating_sub(1);
        let y1 = ((y + radius) / res).floor() as i32;
        (y0..=y1).all(|iy| {
            let lo = f64::from(iy) * res;
            let dy = y - y.clamp(lo, lo + res);
            (x0..=x1).all(|ix| {
                let lo = f64::from(ix) * res;
                let dx = x - x.clamp(lo, lo + res);
                dx.hypot(dy) > radius || self.value(ix, iy) == Some(0)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blind_sector_disallows_expanding_sweep_toward_the_rear() {
        let mut ranges = [f32::INFINITY; 360];
        ranges[0] = 5.0;
        let scan = RecoveryScan::new(
            0.0,
            1_f32.to_radians(),
            0.0,
            10.0,
            &ranges,
            80_f64.to_radians(),
        )
        .expect("base-frame scan");
        assert!(scan.clear(0.5, 0.0, 0.3));
        assert!(!scan.clear(-0.5, 0.0, 0.3));
    }
}
