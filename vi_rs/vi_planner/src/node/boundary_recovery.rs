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
    stamp: i64,
    received: Instant,
}

impl TimedScan {
    pub fn from_msg(
        msg: &sensor_msgs::msg::LaserScan,
        clock: &Clock,
        rear_blind_rad: f64,
    ) -> Option<Self> {
        let stamp =
            i64::from(msg.header.stamp.sec) * 1_000_000_000 + i64::from(msg.header.stamp.nanosec);
        let received = Instant::now();
        if !fresh(stamp, clock) {
            return None;
        }
        let scan = RecoveryScan::new(
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            &msg.ranges,
            rear_blind_rad,
        )?;
        Some(Self {
            scan,
            stamp,
            received,
        })
    }

    pub fn get(&self, clock: &Clock) -> Option<&RecoveryScan> {
        (self.received.elapsed() < SCAN_AGE && fresh(self.stamp, clock)).then_some(&self.scan)
    }
}

pub(super) fn fresh(stamp: i64, clock: &Clock) -> bool {
    let Ok((sec, nanos)) = clock.now().to_sec_nanosec() else {
        return false;
    };
    let now = i64::from(sec) * 1_000_000_000 + i64::from(nanos);
    stamp > 0 && u64::try_from(now - stamp).is_ok_and(|age| Duration::from_nanos(age) < SCAN_AGE)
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
