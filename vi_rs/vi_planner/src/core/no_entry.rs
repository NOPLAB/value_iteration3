//! Continuous footprint checks for administrative no-entry cells.

use vi_lib::ctrl::unicycle_step;

use super::*;

impl PlannerCore {
    pub fn has_no_entry(&self) -> bool {
        self.build
            .static_costmap
            .as_ref()
            .is_some_and(|layer| layer.has_no_entry())
    }

    pub fn permits_motion(&self, pose: PoseView, fw: f64, rot_deg: f64) -> bool {
        self.permits_sweep(fw.abs(), |t| {
            let (x, y, _) =
                unicycle_step(pose.x, pose.y, pose.yaw_rad, fw, rot_deg.to_radians(), t);
            (x, y)
        })
    }

    pub(super) fn permits_segment(&self, start: PathPose, end: PathPose) -> bool {
        let (dx, dy) = (end.x - start.x, end.y - start.y);
        self.permits_sweep(dx.hypot(dy), |t| (start.x + dx * t, start.y + dy * t))
    }

    fn permits_sweep(&self, length: f64, center: impl Fn(f64) -> (f64, f64)) -> bool {
        let Some(layer) = self
            .build
            .static_costmap
            .as_ref()
            .filter(|m| m.has_no_entry())
        else {
            return true;
        };
        let g = &self.build.grid;
        if !length.is_finite() || length > g.resolution * f64::from(g.width.max(g.height)) * 2.0 {
            return false;
        }
        let steps = ((length / (0.5 * g.resolution)).ceil() as u32).max(1);
        // The swept disk is contained in the union of sampled disks enlarged by
        // half a sample's arc length. This also catches cells touched between samples.
        let radius = self.cfg.scan_collision_radius.max(0.0) + length / (2.0 * f64::from(steps));
        (0..=steps).all(|step| {
            let (x, y) = center(f64::from(step) / f64::from(steps));
            if !x.is_finite() || !y.is_finite() {
                return false;
            }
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
}
