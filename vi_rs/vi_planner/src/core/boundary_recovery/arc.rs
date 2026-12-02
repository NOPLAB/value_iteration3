use std::f64::consts::{FRAC_PI_2, PI};
use std::ops::RangeInclusive;

use super::Motion;

/// The chord length is monotone over this primitive (|rot| < pi); its
/// direction rotates by half the yaw change. Bound both over the interval.
pub(super) fn arc_bounds(
    motion: Motion,
    yaw: RangeInclusive<f64>,
    time: RangeInclusive<f64>,
    res: f64,
) -> ((f64, f64), (f64, f64)) {
    let (start, stop) = time.into_inner();
    let start_turn = motion.rot * start * 0.5;
    let stop_turn = motion.rot * stop * 0.5;
    let chord = |time: f64, half_turn: f64| {
        let sinc = if half_turn.abs() < 1e-9 {
            1.0
        } else {
            half_turn.sin() / half_turn
        };
        motion.fw.abs() * time * sinc / res
    };
    let lengths = [chord(start, start_turn), chord(stop, stop_turn)];
    let phase = if motion.fw < 0.0 { PI } else { 0.0 };
    let lo = yaw.start() + phase + start_turn.min(stop_turn);
    let hi = yaw.end() + phase + start_turn.max(stop_turn);
    let axis = |offset| {
        let (min, max) = cosine_bounds(lo - offset, hi - offset);
        (
            (min * lengths[0]).min(min * lengths[1]),
            (max * lengths[0]).max(max * lengths[1]),
        )
    };
    (axis(0.0), axis(FRAC_PI_2))
}

fn cosine_bounds(lo: f64, hi: f64) -> (f64, f64) {
    let mut min = lo.cos().min(hi.cos());
    let mut max = lo.cos().max(hi.cos());
    for turn in (lo / PI).ceil() as i32..=(hi / PI).floor() as i32 {
        if turn % 2 == 0 {
            max = 1.0;
        } else {
            min = -1.0;
        }
    }
    (min, max)
}
