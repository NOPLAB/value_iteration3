//! Supervise one escape attempt; a cached descent is never a velocity lease.
use std::time::{Duration, Instant};

use rclrs::Clock;
use vi_lib::bridge::PoseView;
use vi_lib::ctrl::unicycle_step;
use vi_planner::core::{PlannerCore, RecoveryDrive, RecoveryScan};

const SCAN_AGE: Duration = Duration::from_millis(250);
const MAX_PERIOD: Duration = Duration::from_millis(100);
const STOP_SETTLE: Duration = Duration::from_millis(400);
const ATTEMPT_LIMIT: Duration = Duration::from_secs(20);

pub struct TimedScan {
    scan: RecoveryScan,
    freshness: ScanFreshness,
}

#[derive(Clone, Copy)]
pub struct ScanFreshness {
    stamp: i64,
    received: Instant,
}

impl ScanFreshness {
    pub fn from_msg(msg: &sensor_msgs::msg::LaserScan, clock: &Clock) -> Option<Self> {
        let stamp =
            i64::from(msg.header.stamp.sec) * 1_000_000_000 + i64::from(msg.header.stamp.nanosec);
        if msg.header.stamp.nanosec >= 1_000_000_000 {
            return None;
        }
        Self::at_receipt(stamp, clock_ns(clock)?, Instant::now())
    }

    fn at_receipt(stamp: i64, now: i64, received: Instant) -> Option<Self> {
        stamp_is_fresh(stamp, now).then_some(Self { stamp, received })
    }

    pub(super) fn is_fresh(self, clock: &Clock) -> bool {
        clock_ns(clock).is_some_and(|now| self.is_fresh_at(now, Instant::now()))
    }

    fn is_fresh_at(self, now_ros: i64, now_steady: Instant) -> bool {
        now_steady.saturating_duration_since(self.received) < SCAN_AGE
            && stamp_is_fresh(self.stamp, now_ros)
    }
}

impl TimedScan {
    pub fn from_msg(
        msg: &sensor_msgs::msg::LaserScan,
        freshness: ScanFreshness,
        rear_blind_rad: f64,
    ) -> Option<Self> {
        let scan = RecoveryScan::new(
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            &msg.ranges,
            rear_blind_rad,
        )?;
        Some(Self { scan, freshness })
    }

    pub fn get(&self, clock: &Clock) -> Option<&RecoveryScan> {
        self.freshness.is_fresh(clock).then_some(&self.scan)
    }
}

fn clock_ns(clock: &Clock) -> Option<i64> {
    let (sec, nanos) = clock.now().to_sec_nanosec().ok()?;
    Some(i64::from(sec) * 1_000_000_000 + i64::from(nanos))
}

fn stamp_is_fresh(stamp: i64, now: i64) -> bool {
    stamp > 0 && now.checked_sub(stamp)
        .and_then(|age| u64::try_from(age).ok())
        .is_some_and(|age| Duration::from_nanos(age) < SCAN_AGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_future_scan_is_rejected_at_receipt() {
        let now = Instant::now();
        assert!(ScanFreshness::at_receipt(13_000_000_000, 10_000_000_000, now).is_none());
        assert!(ScanFreshness::at_receipt(0, 10_000_000_000, now).is_none());
        assert!(ScanFreshness::at_receipt(13_000_000_000, 13_100_000_000, now).is_some());
    }

    #[test]
    fn scan_expires_on_either_clock() {
        let received = Instant::now();
        let stamp = 10_000_000_000;
        let scan = ScanFreshness::at_receipt(stamp, stamp, received).expect("fresh at receipt");
        assert!(scan.is_fresh_at(stamp + 240_000_000, received + Duration::from_millis(240)));
        assert!(!scan.is_fresh_at(stamp, received + Duration::from_millis(250)));
        assert!(!scan.is_fresh_at(stamp + 250_000_000, received));
    }
}

#[derive(Default)]
pub enum Attempt {
    #[default]
    Idle,
    Waiting(Instant),
    Driving(Instant, Instant, PoseView, RecoveryDrive),
    Blocked,
}

impl Attempt {
    pub fn active(&self) -> bool {
        !matches!(self, Self::Idle)
    }

    pub fn period(&self, regular: Duration) -> Duration {
        match self {
            Self::Waiting(..) | Self::Driving(..) => regular.min(MAX_PERIOD),
            Self::Idle | Self::Blocked => regular,
        }
    }

    /// After an interruption, do not repeatedly launch a motion from a pose
    /// that failed to make progress. A normal pose resets the episode.
    pub fn interrupt(&mut self) {
        if matches!(self, Self::Driving(..)) {
            *self = Self::Blocked;
        }
    }

    pub fn next(
        &mut self,
        core: &PlannerCore,
        pose: PoseView,
        scan: Option<&RecoveryScan>,
    ) -> Option<RecoveryDrive> {
        let now = Instant::now();
        match *self {
            Self::Idle => {
                core.clear_running_action();
                *self = Self::Waiting(now);
                None
            }
            Self::Waiting(begin) => {
                if now.duration_since(begin) > ATTEMPT_LIMIT {
                    *self = Self::Blocked;
                    return None;
                }
                if now.duration_since(begin) < STOP_SETTLE {
                    return None;
                }
                let drive = core.boundary_drive(pose, scan?)?;
                *self = Self::Driving(begin, now, pose, drive);
                Some(drive)
            }
            Self::Driving(begin, started, initial, drive) => {
                let elapsed = now.duration_since(started).as_secs_f64();
                if now.duration_since(begin) > ATTEMPT_LIMIT
                    || !tracks(pose, initial, &drive, elapsed)
                {
                    *self = Self::Blocked;
                    return None;
                }
                let remaining = drive.duration - elapsed;
                if remaining <= 0.0 {
                    *self = if core.boundary_drive_progressed(pose, &drive) {
                        Self::Waiting(begin)
                    } else {
                        Self::Blocked
                    };
                    return None;
                }
                if scan.is_some_and(|scan| core.boundary_drive_safe(pose, &drive, remaining, scan))
                {
                    Some(drive)
                } else {
                    *self = Self::Blocked;
                    None
                }
            }
            Self::Blocked => None,
        }
    }
}

fn tracks(pose: PoseView, start: PoseView, drive: &RecoveryDrive, elapsed: f64) -> bool {
    let (x, y, yaw) = unicycle_step(
        start.x,
        start.y,
        start.yaw_rad,
        drive.linear,
        drive.angular,
        elapsed.min(drive.duration),
    );
    let angle = pose.yaw_rad - yaw;
    (pose.x - x).hypot(pose.y - y) <= 0.10 && angle.sin().atan2(angle.cos()).abs() <= 0.20
}
