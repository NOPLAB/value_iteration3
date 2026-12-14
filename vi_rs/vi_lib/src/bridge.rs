//! ROS-free conversion layer between ROS message views and vi_lib types.
//!
//! Bridge functions take "view" structs (plain borrowed POD) rather than ROS
//! message types. ROS nodes (vi_ros2/vi_node, vi_ros2/vi_global_planner) pull fields
//! out of `nav_msgs::msg::OccupancyGrid` / `geometry_msgs::msg::PoseStamped`
//! and construct these views, so this module stays pure and host-testable —
//! and is shared by every embedding (ROS2 nodes, future FFI).
//!
//! (旧 vi_ros2/vi_node/src/bridge.rs から移設。vi_global_planner と共有するため
//! vi_lib 本体に置く。)
//!
//! In the u64 (本家忠実) port the penalty field and goal mask are not built
//! here — `ValueIterator::set_map_with_occupancy_grid` + `set_goal` compute
//! them internally (in 18-bit fixed point). This module only (a) turns an
//! occupancy view into a `vi_lib::OccupancyGrid` the iterator can ingest,
//! and (b) renders a value slice to an `OccupancyGrid` `data[]` for publishing.

use crate::msg::{OccupancyGrid, Quaternion};
use crate::params::{MAX_COST, PROB_BASE};

#[derive(Debug, Clone, Copy)]
pub struct OccupancyGridView<'a> {
    pub width: u32,
    pub height: u32,
    pub resolution: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub data: &'a [i8],
}

#[derive(Debug, Clone, Copy)]
pub struct PoseView {
    pub x: f64,
    pub y: f64,
    pub yaw_rad: f64,
}

/// `yaw_rad` → goal heading in degrees, wrapped into `[0, 360)`, truncated to an
/// `i32` for `ValueIterator::set_goal` (本家 `executeVi`: `int t = yaw*180/π`).
pub fn yaw_to_goal_theta_deg(yaw_rad: f64) -> i32 {
    yaw_rad.to_degrees().rem_euclid(360.0) as i32
}

/// Build a `vi_lib::OccupancyGrid` from an occupancy view.
///
/// `ValueIterator` treats `data == 0` as free and any non-zero as blocked, and
/// applies the safety-radius inflation itself, so this only needs to produce a
/// binary obstacle grid: free cells → `0`, blocked cells → `100`.
///
/// A nav `OccupancyGrid` cell is `0` free, `100` occupied, `-1` unknown. A cell
/// is blocked iff `v >= 100` or (`v < 0` and `unknown_as_obstacle`).
pub fn occupancy_view_to_vi_grid(
    grid: &OccupancyGridView,
    unknown_as_obstacle: bool,
) -> OccupancyGrid {
    let w = grid.width as usize;
    let h = grid.height as usize;
    assert_eq!(grid.data.len(), w * h, "OccupancyGrid data length mismatch");
    let data: Vec<i8> = grid
        .data
        .iter()
        .map(|&v| {
            let blocked = v >= 100 || (v < 0 && unknown_as_obstacle);
            if blocked {
                100
            } else {
                0
            }
        })
        .collect();
    OccupancyGrid {
        width: grid.width as i32,
        height: grid.height as i32,
        resolution: grid.resolution,
        origin_x: grid.origin_x,
        origin_y: grid.origin_y,
        origin_quat: Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
        data,
    }
}

/// `OccupancyGrid` を整数倍でダウンサンプルする (障害物優先プーリング)。
///
/// 出力寸法は `ceil(dim/scale)`、解像度は `resolution*scale`、原点は不変。ブロック内に 1 つでも
/// 非 free があれば出力セルは占有 (`100`) = 保守的。`scale <= 1` は入力のクローン。
///
/// VI はゴールごとに `nx·ny·theta_cell_num` の状態空間を扱うので、地図の解像度が計算量・メモリを
/// 直接支配する。津田沼のような広域地図 (5888x4000 @0.05m = 14 億状態) を 0.05 m のまま解くのは
/// 非現実的なので、**プランナ内部だけ**粗くする (map_server / costmap / emcl2 は元解像度のまま)。
/// scale=3 (0.15 m) は Ueda et al. 2023 の津田沼評価と同じセルサイズ。
///
/// 障害物優先なので通路は片側最大 `(scale-1)·resolution` 細る。ロボット半径・安全半径に対して
/// 通路が細すぎないかは適用時に確認すること。
pub fn downsample_occupancy(grid: &OccupancyGrid, scale: i32) -> OccupancyGrid {
    downsample(grid, scale, false)
}

/// `downsample_occupancy` の楽観版。ブロック内に 1 つでも free があれば出力セルを free にする。
///
/// 本家の `downsample_occupancy` は障害物優先なので通路が片側最大 `(scale-1)·resolution` 細る。
/// map_tsudanuma は unknown が 68% あり、`map_scale >= 4` では free **面積**は数 % しか減らないのに
/// **通路のセル幅**が落ちる。VI の遷移はサブセルサンプリングによる約 2 セル幅の分布なので、
/// 散り先に 1 つでも未到達セルがあると期待値が MAX_COST 側に張り付き、波がゴール近傍で止まる。
///
/// 安全余裕を地図に焼き込んではいけない。VI の `safety_radius` は硬い壁ではなく秒/セルのソフトな
/// ペナルティで、膨張として焼き込むと scale 3 でも波が死ぬ (実測)。ここでは通路を開けるだけにする。
pub fn downsample_occupancy_optimistic(grid: &OccupancyGrid, scale: i32) -> OccupancyGrid {
    downsample(grid, scale, true)
}

/// Extend the planning state space by a Euclidean radius around the original free cells.
/// `eligible` rejects unknown or explicitly forbidden cells in the source map.
pub fn extend_planning_grid(
    grid: &mut OccupancyGrid,
    radius_m: f64,
    eligible: impl Fn(usize) -> bool,
) {
    let radius = radius_m / grid.resolution;
    if !radius.is_finite() || radius < 1.0 - 1e-6 {
        return;
    }
    let (width, height) = (grid.width, grid.height);
    let reach = (radius.ceil() as i32).min(width.max(height));
    let limit = radius + 1e-6;
    let offsets: Vec<_> = (-reach..=reach)
        .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
        .filter(|&(dx, dy)| f64::from(dx).hypot(f64::from(dy)) <= limit)
        .collect();
    let index = |x, y| {
        if (0..width).contains(&x) && (0..height).contains(&y) {
            Some((y as usize) * (width as usize) + x as usize)
        } else {
            None
        }
    };
    for y in 0..height {
        for x in 0..width {
            let i = y as usize * width as usize + x as usize;
            if grid.data[i] != 0 || !eligible(i) {
                continue;
            }
            if [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().all(|&(dx, dy)| {
                index(x + dx, y + dy).is_none_or(|n| grid.data[n] == 0)
            }) {
                continue;
            }
            for &(dx, dy) in &offsets {
                if let Some(n) = index(x + dx, y + dy) {
                    if grid.data[n] == 100 && eligible(n) {
                        grid.data[n] = crate::state::MAP_EXTENSION;
                    }
                }
            }
        }
    }
}

/// 両ダウンサンプルの共通本体。ブロック内に述語 (`optimistic`: free==0 が 1 つでも /
/// 保守: 非 free が 1 つでも) を満たすセルがあるかで出力セルを決める。
fn downsample(grid: &OccupancyGrid, scale: i32, optimistic: bool) -> OccupancyGrid {
    if scale <= 1 {
        return grid.clone();
    }
    let (w, h, s) = (grid.width as usize, grid.height as usize, scale as usize);
    let (ow, oh) = (w.div_ceil(s), h.div_ceil(s));
    let mut data = vec![0i8; ow * oh];
    for oy in 0..oh {
        for ox in 0..ow {
            let mut hit = false;
            'blk: for dy in 0..s {
                let iy = oy * s + dy;
                if iy >= h {
                    break;
                }
                for dx in 0..s {
                    let ix = ox * s + dx;
                    if ix >= w {
                        break;
                    }
                    let free = grid.data[iy * w + ix] == 0;
                    if free == optimistic {
                        hit = true;
                        break 'blk;
                    }
                }
            }
            // optimistic: hit(free あり) → 0。保守: hit(障害物あり) → 100。
            data[oy * ow + ox] = if hit == optimistic { 0 } else { 100 };
        }
    }
    OccupancyGrid {
        width: ow as i32,
        height: oh as i32,
        resolution: grid.resolution * scale as f64,
        origin_x: grid.origin_x,
        origin_y: grid.origin_y,
        origin_quat: grid.origin_quat.clone(),
        data,
    }
}

/// total_cost slice (row-major `value[iy*width + ix]`, length `width*height`) →
/// `OccupancyGrid` `data[]` (same length/order).
///
/// - `total_cost == MAX_COST` (never reached) → `-1` (unknown).
/// - cost `0` → `0` (free / goal).
/// - otherwise `display = total_cost / PROB_BASE` (本家 int-division), linearly
///   mapped `0..=threshold_steps` → `0..=100`, clamped.
///
/// `threshold_steps` is `cost_drawing_threshold` in step (≈second) units, the
/// same unit 本家 `valueFunctionWriter` uses after dividing by PROB_BASE.
pub fn value_slice_to_occupancy(
    value: &[u64],
    width: usize,
    height: usize,
    threshold_steps: u64,
) -> Vec<i8> {
    assert_eq!(value.len(), width * height, "value slice length mismatch");
    value
        .iter()
        .map(|&c| {
            if c >= MAX_COST {
                -1
            } else {
                let display = c / PROB_BASE;
                if threshold_steps == 0 {
                    if display == 0 {
                        0
                    } else {
                        100
                    }
                } else {
                    let scaled = display.saturating_mul(100) / threshold_steps;
                    if scaled >= 100 {
                        100
                    } else {
                        scaled as i8
                    }
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_wraps_into_zero_to_360() {
        assert_eq!(yaw_to_goal_theta_deg(-std::f64::consts::FRAC_PI_2), 270);
        assert_eq!(yaw_to_goal_theta_deg(std::f64::consts::FRAC_PI_2), 90);
        assert_eq!(yaw_to_goal_theta_deg(0.0), 0);
    }

    fn view(w: u32, h: u32, data: &[i8]) -> OccupancyGridView<'_> {
        OccupancyGridView { width: w, height: h, resolution: 0.05, origin_x: 0.0, origin_y: 0.0, data }
    }

    #[test]
    fn occupied_and_unknown_become_blocked() {
        let data = [0i8, 100, -1, 0];
        let g = occupancy_view_to_vi_grid(&view(2, 2, &data), true);
        assert_eq!(g.data, vec![0, 100, 100, 0]); // unknown -> blocked
        assert_eq!((g.width, g.height), (2, 2));
    }

    #[test]
    fn unknown_free_when_flag_unset() {
        let data = [-1i8, 0];
        let g = occupancy_view_to_vi_grid(&view(2, 1, &data), false);
        assert_eq!(g.data, vec![0, 0]); // unknown -> free
    }

    #[test]
    fn downsample_is_obstacle_priority_and_ceils_dims() {
        // 3x3 のうち 1 セルだけ占有 → scale 2 の出力は 2x2、左上ブロックだけ占有。
        // 端 (奇数) は範囲内セルのみで判定する (bench_map::build_occupancy と同じ規約)。
        let g = OccupancyGrid {
            width: 3,
            height: 3,
            resolution: 0.05,
            origin_x: -1.0,
            origin_y: 2.0,
            origin_quat: Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
            data: vec![0, 100, 0, 0, 0, 0, 0, 0, 0],
        };
        let d = downsample_occupancy(&g, 2);
        assert_eq!((d.width, d.height), (2, 2));
        assert_eq!(d.data, vec![100, 0, 0, 0]);
        assert!((d.resolution - 0.10).abs() < 1e-12);
        assert_eq!((d.origin_x, d.origin_y), (-1.0, 2.0));
        // scale<=1 は素通し。
        assert_eq!(downsample_occupancy(&g, 1).data, g.data);
    }

    #[test]
    fn value_max_cost_renders_as_minus_one() {
        let d = value_slice_to_occupancy(&[MAX_COST], 1, 1, 60);
        assert_eq!(d[0], -1);
    }

    #[test]
    fn value_zero_renders_zero() {
        let d = value_slice_to_occupancy(&[0u64; 6], 3, 2, 60);
        assert!(d.iter().all(|&x| x == 0));
    }

    #[test]
    fn value_above_threshold_clamps_to_100() {
        // display = 100 steps, threshold 60 -> scaled 166 -> clamp 100.
        let d = value_slice_to_occupancy(&[100 * PROB_BASE], 1, 1, 60);
        assert_eq!(d[0], 100);
    }

    #[test]
    fn value_mid_scales_linearly() {
        // display = 30 steps, threshold 60 -> 30*100/60 = 50.
        let d = value_slice_to_occupancy(&[30 * PROB_BASE], 1, 1, 60);
        assert_eq!(d[0], 50);
    }
}
