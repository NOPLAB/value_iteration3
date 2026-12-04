//! 本家 `ValueIterator` 忠実移植 (モデル: 状態・遷移・per-cell Bellman 更新)。
//! 本家の走査実行 (`valueIterationWorker` 単/マルチスレッド経路) は
//! `solvers::original::worker` に住み、`ValueIterator` のメソッドとして生える。

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::action::{Action, GoalCellDistance};
use crate::msg::{OccupancyGrid, Quaternion};
use crate::params::{MAX_COST, PROB_BASE, PROB_BASE_BIT, RESOLUTION_T_BIT, RESOLUTION_XY_BIT};
use crate::state::State;
use crate::state_transition::StateTransition;

/// `ValueIterator` が保持する本家スイープワーカーの進捗。
#[derive(Clone, Debug, PartialEq)]
pub struct SweepWorkerStatus {
    pub finished: bool,
    pub sweep_step: i32,
    pub delta: f64,
}

impl Default for SweepWorkerStatus {
    fn default() -> Self {
        Self {
            finished: false,
            sweep_step: 0,
            delta: MAX_COST as f64,
        }
    }
}

pub struct ValueIterator {
    pub states: Vec<State>,
    pub actions: Vec<Action>,
    pub sweep_orders: Vec<Vec<i32>>,
    pub thread_status: BTreeMap<i32, SweepWorkerStatus>,
    pub status: String,

    pub goal_x: f64,
    pub goal_y: f64,
    pub goal_margin_radius: f64,
    pub goal_t: i32,
    pub goal_margin_theta: i32,
    pub thread_num: i32,

    pub xy_resolution: f64,
    pub t_resolution: f64,
    pub cell_num_x: i32,
    pub cell_num_y: i32,
    pub cell_num_t: i32,
    pub map_origin_x: f64,
    pub map_origin_y: f64,
    pub map_origin_quat: Quaternion,
}

impl ValueIterator {
    /// 本家 `ValueIterator(std::vector<Action> &actions, int thread_num)`。
    pub fn new(actions: Vec<Action>, thread_num: i32) -> Self {
        Self {
            states: Vec::new(),
            actions,
            sweep_orders: Vec::new(),
            thread_status: BTreeMap::new(),
            status: "init".to_string(),
            goal_x: 0.0,
            goal_y: 0.0,
            goal_margin_radius: 0.0,
            goal_t: 0,
            goal_margin_theta: 0,
            thread_num,
            xy_resolution: 0.0,
            t_resolution: 0.0,
            cell_num_x: 0,
            cell_num_y: 0,
            cell_num_t: 0,
            map_origin_x: 0.0,
            map_origin_y: 0.0,
            map_origin_quat: Quaternion::default(),
        }
    }

    /// 本家 `toIndex(ix,iy,it) = it + ix*cell_num_t_ + iy*(cell_num_t_*cell_num_x_)`。
    pub fn to_index(&self, ix: i32, iy: i32, it: i32) -> i32 {
        to_index_raw(ix, iy, it, self.cell_num_x, self.cell_num_t)
    }

    /// 本家 `inMapArea`。
    pub fn in_map_area(&self, ix: i32, iy: i32) -> bool {
        ix >= 0 && ix < self.cell_num_x && iy >= 0 && iy < self.cell_num_y
    }

    /// 本家 `setStateTransition`。θ ごとに 1 スレッドで遷移生成 (書き込み先が
    /// θ 独立なので結果は決定的)。各 action の `state_transitions[it]` を埋める。
    pub(crate) fn set_state_transition(&mut self) {
        let cell_num_t = self.cell_num_t;
        let xy_resolution = self.xy_resolution;
        let t_resolution = self.t_resolution;

        for a in self.actions.iter_mut() {
            a.state_transitions = vec![Vec::new(); cell_num_t as usize];
        }

        let action_params: Vec<(f64, f64)> =
            self.actions.iter().map(|a| (a.delta_fw, a.delta_rot)).collect();

        // per_theta[it][a] を θ 並列で計算。
        let per_theta: Vec<Vec<Vec<StateTransition>>> = std::thread::scope(|scope| {
            let ap = &action_params;
            let handles: Vec<_> = (0..cell_num_t)
                .map(|it| {
                    scope.spawn(move || {
                        ap.iter()
                            .map(|&(fw, rot)| {
                                compute_theta_transitions(fw, rot, it, xy_resolution, t_resolution)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (it, per_action) in per_theta.into_iter().enumerate() {
            for (a, list) in per_action.into_iter().enumerate() {
                self.actions[a].state_transitions[it] = list;
            }
        }
    }

    /// 本家 `setMapWithOccupancyGrid`。
    pub fn set_map_with_occupancy_grid(
        &mut self,
        map: &OccupancyGrid,
        theta_cell_num: i32,
        safety_radius: f64,
        safety_radius_penalty: f64,
        goal_margin_radius: f64,
        goal_margin_theta: i32,
    ) {
        self.cell_num_t = theta_cell_num;
        self.goal_margin_radius = goal_margin_radius;
        self.goal_margin_theta = goal_margin_theta;
        self.cell_num_x = map.width;
        self.cell_num_y = map.height;
        self.xy_resolution = map.resolution;
        // ★整数除算後に f64 化 (本家 `t_resolution_ = 360/cell_num_t_;`)。
        self.t_resolution = (360 / self.cell_num_t) as f64;
        self.map_origin_x = map.origin_x;
        self.map_origin_y = map.origin_y;
        self.map_origin_quat = map.origin_quat.clone();

        self.set_state(map, safety_radius, safety_radius_penalty);
        self.set_state_transition();
        self.set_sweep_orders();
    }

    /// geometry（cell_num_*/resolution/origin）と遷移テーブルだけを設定し、`states`（O(total)）も
    /// `sweep_orders`（O(total)）も**作らない**。アウトオブコアの `solve_compact_mapped` 用：states を
    /// 持たずに `Geom::build` / `displacement` / `MapSource` を構成できるだけの最小状態を整える。
    pub fn set_map_geometry_no_states(
        &mut self,
        map: &OccupancyGrid,
        theta_cell_num: i32,
        goal_margin_radius: f64,
        goal_margin_theta: i32,
    ) {
        self.cell_num_t = theta_cell_num;
        self.goal_margin_radius = goal_margin_radius;
        self.goal_margin_theta = goal_margin_theta;
        self.cell_num_x = map.width;
        self.cell_num_y = map.height;
        self.xy_resolution = map.resolution;
        self.t_resolution = (360 / self.cell_num_t) as f64;
        self.map_origin_x = map.origin_x;
        self.map_origin_y = map.origin_y;
        self.map_origin_quat = map.origin_quat.clone();
        self.set_state_transition();
        // set_state / set_sweep_orders は呼ばない（compact は states/sweep_orders を使わない）。
    }

    /// 本家 `setState`。
    fn set_state(&mut self, map: &OccupancyGrid, safety_radius: f64, safety_radius_penalty: f64) {
        let margin = (safety_radius / self.xy_resolution).ceil() as i32;
        let (nx, ny, nt) = (self.cell_num_x, self.cell_num_y, self.cell_num_t);
        let n = nx as usize * ny as usize * nt as usize;
        if n == 0 {
            self.states = Vec::new();
            return;
        }
        // 行バンド並列で states を構築。本家の push 順 (y,x,t) を index=((y*nx+x)*nt+t) として
        // そのまま再現するので本家と bit-exact (各 State は map+座標から独立決定。巨大マップでは
        // この per-cell penalty 計算が単一スレッドだと数十秒かかるため並列化する)。
        let per_row = nx as usize * nt as usize; // y 固定 1 行あたりの states 数
        let mut states: Vec<State> = Vec::with_capacity(n);
        let spare = states.spare_capacity_mut();
        let nthr = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, ny as usize);
        let rows_per = (ny as usize).div_ceil(nthr).max(1);
        std::thread::scope(|s| {
            for (band, chunk) in spare.chunks_mut(rows_per * per_row).enumerate() {
                let y0 = (band * rows_per) as i32;
                s.spawn(move || {
                    let rows = (chunk.len() / per_row) as i32;
                    let mut k = 0usize;
                    for r in 0..rows {
                        let y = y0 + r;
                        for x in 0..nx {
                            for t in 0..nt {
                                chunk[k].write(State::from_occupancy(
                                    x, y, t, map, margin, safety_radius_penalty, nx,
                                ));
                                k += 1;
                            }
                        }
                    }
                });
            }
        });
        // SAFETY: 各バンドが重複なく担当行を埋め、全 n 要素を一度ずつ初期化済み。
        unsafe { states.set_len(n) };
        self.states = states;
    }

    /// 本家 `setSweepOrders`。6 種の走査順を生成。既に生成済みなら何もしない。
    /// ★[4]=[0]全体+[1]後半、[5]=[1]前半 というアンバランス/重複を逐語再現。
    pub(crate) fn set_sweep_orders(&mut self) {
        if !self.sweep_orders.is_empty() {
            return;
        }
        let (nx, ny, nt) = (self.cell_num_x, self.cell_num_y, self.cell_num_t);

        // [0]: y, x, t 順
        let mut o0 = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                for t in 0..nt {
                    o0.push(self.to_index(x, y, t));
                }
            }
        }
        // [1]: x, y, t 順
        let mut o1 = Vec::new();
        for x in 0..nx {
            for y in 0..ny {
                for t in 0..nt {
                    o1.push(self.to_index(x, y, t));
                }
            }
        }
        let o2: Vec<i32> = o0.iter().rev().cloned().collect();
        let o3: Vec<i32> = o1.iter().rev().cloned().collect();
        self.sweep_orders.push(o0); // 0
        self.sweep_orders.push(o1); // 1
        self.sweep_orders.push(o2); // 2
        self.sweep_orders.push(o3); // 3

        // [4],[5]: 本家 `for(i=0;i<2;i++){ push(前半[i]); [4].append(後半[i]); }`
        let half = self.sweep_orders[0].len() / 2;
        // i=0
        let o0_first: Vec<i32> = self.sweep_orders[0][..half].to_vec();
        self.sweep_orders.push(o0_first); // index 4 = [0]前半
        let o0_second: Vec<i32> = self.sweep_orders[0][half..].to_vec();
        self.sweep_orders[4].extend(o0_second); // [4] = [0]全体
        // i=1
        let o1_first: Vec<i32> = self.sweep_orders[1][..half].to_vec();
        self.sweep_orders.push(o1_first); // index 5 = [1]前半
        let o1_second: Vec<i32> = self.sweep_orders[1][half..].to_vec();
        self.sweep_orders[4].extend(o1_second); // [4] = [0]全体 + [1]後半
    }

    /// 本家 `actionCost`。
    pub fn action_cost(&self, s: &State, a: &Action) -> u64 {
        if !a.available_at(self.goal_cell_distance().squared_at(s.ix, s.iy)) {
            return MAX_COST;
        }
        action_cost_raw(
            &self.states,
            a,
            s,
            self.cell_num_x,
            self.cell_num_y,
            self.cell_num_t,
        )
    }

    pub fn goal_cell_distance(&self) -> GoalCellDistance {
        GoalCellDistance::new(
            (self.map_origin_x, self.map_origin_y),
            (self.goal_x, self.goal_y),
            self.xy_resolution,
        )
    }

    /// Compute a Bellman update for a live policy without accepting unreached successors.
    pub fn bellman_update(&self, idx: usize) -> Option<(u64, Option<usize>)> {
        let state = &self.states[idx];
        min_action_cost::<true>(
            &self.states,
            &self.actions,
            idx,
            (self.cell_num_x, self.cell_num_y, self.cell_num_t),
            self.goal_cell_distance().squared_at(state.ix, state.iy),
        )
    }

    /// Apply the same live-policy update in place for a serial sweep.
    pub fn value_iteration_at(&mut self, idx: usize) -> u64 {
        let update = self.bellman_update(idx);
        apply_bellman_update(&mut self.states[idx], update)
    }

    /// 本家 `setGoal`。goal_t を [0,360) に正規化し、final_state を再計算。
    pub fn set_goal(&mut self, goal_x: f64, goal_y: f64, goal_t: i32) {
        let gt = goal_t.rem_euclid(360);
        self.goal_x = goal_x;
        self.goal_y = goal_y;
        self.goal_t = gt;

        self.thread_status.clear();
        self.set_state_values();
        self.status = "calculating".to_string();
    }

    /// 本家 `setStateValues`。距離 + 向き判定で final_state を決め、値を初期化。
    fn set_state_values(&mut self) {
        let (xy_res, ox, oy) = (self.xy_resolution, self.map_origin_x, self.map_origin_y);
        let (gx, gy, gt, gm) = (self.goal_x, self.goal_y, self.goal_t, self.goal_margin_theta);
        let r2 = self.goal_margin_radius * self.goal_margin_radius;
        let t_res = self.t_resolution;

        for s in self.states.iter_mut() {
            let x0 = s.ix as f64 * xy_res + ox;
            let y0 = s.iy as f64 * xy_res + oy;
            s.final_state = s.free
                && !s.extended
                && final_xy(x0, y0, xy_res, gx, gy, r2)
                && final_t(s.it, t_res, gt, gm);
        }

        for s in self.states.iter_mut() {
            s.total_cost = if s.final_state { 0 } else { MAX_COST };
            s.local_penalty = 0;
            s.optimal_action = None;
        }
    }

    /// 能動的再定位用の多目標版 `setGoal`: 世界座標点集合の周囲 `radius` [m]
    /// (セル中心距離) の free セルを**全 θ** で final_state にし、値を初期化する。
    /// 本家忠実版 (`set_goal` / `set_state_values`) はゴール 1 点 + 方位条件 —
    /// こちらは再定位の行き先マーキング専用で、セル全体の距離判定や θ 量子化を
    /// 行わない。`goal_x/goal_y` は先頭の点を指す (rollout の終端表示用)。
    pub fn set_goal_region(&mut self, points: &[(f64, f64)], radius: f64) {
        self.goal_x = points.first().map_or(0.0, |p| p.0);
        self.goal_y = points.first().map_or(0.0, |p| p.1);
        self.goal_t = 0;
        self.thread_status.clear();
        let (xy_res, ox, oy) = (self.xy_resolution, self.map_origin_x, self.map_origin_y);
        let r2 = radius * radius;
        let (nx, nt) = (self.cell_num_x, self.cell_num_t);
        for iy in 0..self.cell_num_y {
            let cy = (iy as f64 + 0.5) * xy_res + oy;
            for ix in 0..nx {
                let cx = (ix as f64 + 0.5) * xy_res + ox;
                let near = points.iter().any(|&(px, py)| {
                    let (dx, dy) = (cx - px, cy - py);
                    dx * dx + dy * dy <= r2
                });
                for it in 0..nt {
                    let s = &mut self.states[to_index_raw(ix, iy, it, nx, nt) as usize];
                    s.final_state = near && s.free && !s.extended;
                    s.total_cost = if s.final_state { 0 } else { MAX_COST };
                    s.local_penalty = 0;
                    s.optimal_action = None;
                }
            }
        }
        self.status = "calculating".to_string();
    }

    /// 本家 `valueFunctionWriter`。各 θ 層に `total_cost_/prob_base_`。
    /// ★本家は uint64/uint64 の **整数除算** で小数を切り捨てる
    /// (`map.at(...) = s.total_cost_/prob_base_;`)。`make_value_function_map` 側の
    /// `(double)total_cost_/prob_base_` (浮動小数除算) とは非対称なので注意。
    pub fn value_function_writer(&self) -> GridLayers {
        let (nx, ny, nt) = (self.cell_num_x, self.cell_num_y, self.cell_num_t);
        let mut layers = vec![vec![0f64; (nx * ny) as usize]; nt as usize];
        for t in 0..nt {
            let mut i = t;
            while (i as usize) < self.states.len() {
                let s = &self.states[i as usize];
                layers[t as usize][(s.iy * nx + s.ix) as usize] =
                    (s.total_cost / PROB_BASE) as f64;
                i += nt;
            }
        }
        GridLayers { cell_num_x: nx, cell_num_y: ny, cell_num_t: nt, layers }
    }

    /// 本家 `policyWriter`。各 θ 層に optimal_action の id (None は -1)。
    pub fn policy_writer(&self) -> GridLayers {
        let (nx, ny, nt) = (self.cell_num_x, self.cell_num_y, self.cell_num_t);
        let mut layers = vec![vec![0f64; (nx * ny) as usize]; nt as usize];
        for t in 0..nt {
            let mut i = t;
            while (i as usize) < self.states.len() {
                let s = &self.states[i as usize];
                let v = match s.optimal_action {
                    None => -1.0,
                    Some(ai) => self.actions[ai].id as f64,
                };
                layers[t as usize][(s.iy * nx + s.ix) as usize] = v;
                i += nt;
            }
        }
        GridLayers { cell_num_x: nx, cell_num_y: ny, cell_num_t: nt, layers }
    }

    /// 本家 `makeValueFunctionMap`。i8 への push ラップ (250→-6, 255→-1) を再現。
    pub fn make_value_function_map(
        &self,
        threshold: i32,
        _x: f64,
        _y: f64,
        yaw_rad: f64,
    ) -> OccupancyGrid {
        let (nx, ny) = (self.cell_num_x, self.cell_num_y);
        let it = ((((yaw_rad / PI * 180.0) as i32 + 360 * 100) % 360) as f64 / self.t_resolution)
            .floor() as i32;
        let mut data: Vec<i8> = Vec::with_capacity((nx * ny) as usize);
        for y in 0..ny {
            for x in 0..nx {
                let index = self.to_index(x, y, it) as usize;
                let cost = self.states[index].total_cost as f64 / PROB_BASE as f64;
                let val: i32 = if cost < threshold as f64 {
                    (cost / threshold as f64 * 250.0) as i32
                } else if self.states[index].free {
                    250
                } else {
                    255
                };
                data.push(val as u8 as i8); // ★i8 ラップ
            }
        }
        OccupancyGrid {
            width: nx,
            height: ny,
            resolution: self.xy_resolution,
            origin_x: self.map_origin_x,
            origin_y: self.map_origin_y,
            origin_quat: self.map_origin_quat.clone(),
            data,
        }
    }

    pub fn set_cancel(&mut self) {
        self.status = "canceled".to_string();
    }
    pub fn end_of_trial(&self) -> bool {
        self.status == "canceled" || self.status == "goal"
    }
    pub fn set_calculated(&mut self) {
        if self.status != "canceled" {
            self.status = "calculated".to_string();
        }
    }
    pub fn is_calculated(&self) -> bool {
        self.status == "calculated"
    }
}

// ── コア free 関数 (単スレッド経路とマルチスレッド経路で共有) ──

#[inline]
pub(crate) fn to_index_raw(ix: i32, iy: i32, it: i32, cell_num_x: i32, cell_num_t: i32) -> i32 {
    it + ix * cell_num_t + iy * (cell_num_t * cell_num_x)
}

/// 本家 `cellDelta`。`it` は絶対インデックス (負正規化しない)。
pub(crate) fn cell_delta(
    x: f64,
    y: f64,
    t: f64,
    xy_resolution: f64,
    t_resolution: f64,
) -> (i32, i32, i32) {
    let mut ix = (x.abs() / xy_resolution).floor() as i32;
    if x < 0.0 {
        ix = -ix - 1;
    }
    let mut iy = (y.abs() / xy_resolution).floor() as i32;
    if y < 0.0 {
        iy = -iy - 1;
    }
    let it = (t / t_resolution).floor() as i32;
    (ix, iy, it)
}

/// 本家 `noNoiseStateTransition`。`to_t` は負方向しか正規化しない (>=360 は残す)。
pub(crate) fn no_noise_state_transition(
    delta_fw: f64,
    delta_rot: f64,
    from_x: f64,
    from_y: f64,
    from_t: f64,
) -> (f64, f64, f64) {
    let ang = from_t / 180.0 * PI;
    let to_x = from_x + delta_fw * ang.cos();
    let to_y = from_y + delta_fw * ang.sin();
    let mut to_t = from_t + delta_rot;
    while to_t < 0.0 {
        to_t += 360.0;
    }
    (to_x, to_y, to_t)
}

/// 本家 `setStateTransitionWorkerSub` の 1 (action, theta) 分。
/// サブセルサンプリングで遷移先バケットを集計する。`dit` は絶対 θ。
pub(crate) fn compute_theta_transitions(
    delta_fw: f64,
    delta_rot: f64,
    it: i32,
    xy_resolution: f64,
    t_resolution: f64,
) -> Vec<StateTransition> {
    let theta_origin = it as f64 * t_resolution;
    let xy_sample_num = 1i32 << RESOLUTION_XY_BIT; // 64
    let t_sample_num = 1i32 << RESOLUTION_T_BIT; // 64
    let xy_step = xy_resolution / xy_sample_num as f64;
    let t_step = t_resolution / t_sample_num as f64;

    let mut out: Vec<StateTransition> = Vec::new();

    // 本家 `for(double o=0.5*step; o<limit; o+=step)` の f64 累積を忠実再現。
    let mut oy = 0.5 * xy_step;
    while oy < xy_resolution {
        let mut ox = 0.5 * xy_step;
        while ox < xy_resolution {
            let mut ot = 0.5 * t_step;
            while ot < t_resolution {
                let (dx, dy, dt) =
                    no_noise_state_transition(delta_fw, delta_rot, ox, oy, ot + theta_origin);
                let (dix, diy, dit) = cell_delta(dx, dy, dt, xy_resolution, t_resolution);

                let mut exist = false;
                for s in out.iter_mut() {
                    if s.dix == dix && s.diy == diy && s.dit == dit {
                        s.prob += 1;
                        exist = true;
                        break;
                    }
                }
                if !exist {
                    out.push(StateTransition::new(dix, diy, dit, 1));
                }
                ot += t_step;
            }
            ox += xy_step;
        }
        oy += xy_step;
    }
    out
}

/// セル全体がゴールから半径内か判定する (`r2` は半径の 2 乗)。
pub(crate) fn final_xy(x0: f64, y0: f64, xy_res: f64, gx: f64, gy: f64, r2: f64) -> bool {
    let dx = (x0 - gx).abs().max((x0 + xy_res - gx).abs());
    let dy = (y0 - gy).abs().max((y0 + xy_res - gy).abs());
    dx * dx + dy * dy < r2
}

/// 本家 `setStateValues` の向き判定 (t0/t1 は f64→i32 切り捨て)。`gt` は [0,360)。
pub(crate) fn final_t(it: i32, t_res: f64, gt: i32, gm: i32) -> bool {
    let t0 = (it as f64 * t_res) as i32;
    let t1 = ((it + 1) as f64 * t_res) as i32;
    let goal_t_2 = if gt > 180 { gt - 360 } else { gt + 360 };
    (gt - gm <= t0 && t1 <= gt + gm) || (goal_t_2 - gm <= t0 && t1 <= goal_t_2 + gm)
}

/// ゴール圏から値が外へ広がる設定か。
///
/// 1 手の値は行き先 (サブセルで数セルに散る) の確率加重和なので、行き先が 1 つでも
/// 未到達 (`MAX_COST`) なら値は付かない ([`action_cost_raw`])。値がゴール圏の外へ出るには、
/// どれかの行動の行き先がまるごとゴール圏に収まらなければならない。ゴール圏が 1 手の
/// 散らばりより小さいと、solve は値の場をほぼ空のまま「収束」し、機体はどこからも動けない
/// (津田沼: 0.2 m/セル・前進 0.4/0.8 m で半径 0.25 m)。
///
/// 障害物の無い平面にゴールを置き、セル内の位置 4 通りと向き 15° おきのどれでも、値が
/// ゴール圏から 2 手ぶん外まで届くかを見る。値そのものは要らないので、「行き先が全部
/// 到達済みの行動を持つ状態は到達済み」の最小不動点を求める (Bellman で有限になる
/// 状態の集合と同じ)。各遷移は行き先が到達済みになったときに逆引きで 1 回だけ数える。
pub fn goal_region_spreads(
    actions: &[Action],
    xy_resolution: f64,
    theta_cell_num: i32,
    goal_margin_radius: f64,
    goal_margin_theta: i32,
) -> bool {
    let mut vi = ValueIterator::new(actions.to_vec(), 1);
    vi.cell_num_t = theta_cell_num;
    vi.xy_resolution = xy_resolution;
    vi.t_resolution = (360 / theta_cell_num) as f64;
    vi.set_state_transition();

    let (nt, na) = (theta_cell_num, vi.actions.len());
    // 行き先の θ ごとの逆引き (行動, 元の θ, dix, diy) と、(元の θ, 行動) ごとの行き先の数。
    let mut rev = vec![Vec::new(); nt as usize];
    let mut need = vec![0u32; nt as usize * na];
    for (a, act) in vi.actions.iter().enumerate() {
        for it in 0..nt {
            for t in act.state_transitions[it as usize].iter().filter(|t| t.prob > 0) {
                rev[((t.dit + nt) % nt) as usize].push((a, it, t.dix, t.diy));
                need[it as usize * na + a] += 1;
            }
        }
    }
    let reach = vi.actions.iter().flat_map(|a| a.state_transitions.iter().flatten());
    let reach = reach.map(|t| t.dix.abs().max(t.diy.abs())).max().unwrap_or(0).max(1);
    let far = (goal_margin_radius / xy_resolution).ceil() as i32 + 2 * reach;
    let half = far + reach + 1; // 境界の外へ出る行き先が far までを塞がない幅
    let n = 2 * half + 1;
    let idx = |ix: i32, iy: i32, it: i32| ((iy * n + ix) * nt + it) as usize;
    let r2 = goal_margin_radius * goal_margin_radius;

    let spreads_from = |gx: f64, gy: f64, gt: i32| {
        let mut reached = vec![false; (n * n * nt) as usize];
        let mut left: Vec<u32> = (0..n * n).flat_map(|_| need.iter().copied()).collect();
        let mut queue = Vec::new();
        for iy in 0..n {
            for ix in 0..n {
                let (x0, y0) = (ix as f64 * xy_resolution, iy as f64 * xy_resolution);
                if !final_xy(x0, y0, xy_resolution, gx, gy, r2) {
                    continue;
                }
                for it in (0..nt).filter(|&it| final_t(it, vi.t_resolution, gt, goal_margin_theta)) {
                    reached[idx(ix, iy, it)] = true;
                    queue.push((ix, iy, it));
                }
            }
        }
        while let Some((ix, iy, it)) = queue.pop() {
            for &(a, pt, dix, diy) in &rev[it as usize] {
                let (px, py) = (ix - dix, iy - diy);
                if px < 0 || py < 0 || px >= n || py >= n || reached[idx(px, py, pt)] {
                    continue;
                }
                let l = &mut left[idx(px, py, pt) * na + a];
                *l -= 1;
                if *l == 0 {
                    if (px - half).abs().max((py - half).abs()) >= far {
                        return true;
                    }
                    reached[idx(px, py, pt)] = true;
                    queue.push((px, py, pt));
                }
            }
        }
        false
    };

    let cell = |f: f64| (half as f64 + f) * xy_resolution;
    (0..360).step_by(15).all(|gt| {
        [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]
            .iter()
            .all(|&(fx, fy)| spreads_from(cell(fx), cell(fy), gt))
    })
}

/// 本家 `actionCost`。★u64 オーバーフロー折り返しを `wrapping_*` で再現。
/// `dit` は絶対 θ なので `(dit + nt) % nt` で wrap (s.it は足さない)。
pub(crate) fn action_cost_raw(
    states: &[State],
    a: &Action,
    s: &State,
    cell_num_x: i32,
    cell_num_y: i32,
    cell_num_t: i32,
) -> u64 {
    action_cost::<false>(states, a, s, cell_num_x, cell_num_y, cell_num_t)
}

fn action_cost<const REJECT_UNREACHED: bool>(
    states: &[State],
    a: &Action,
    s: &State,
    cell_num_x: i32,
    cell_num_y: i32,
    cell_num_t: i32,
) -> u64 {
    let mut cost: u64 = 0;
    let mut live_cost = 0u128;
    let mut stay = 0u128;
    for tran in &a.state_transitions[s.it as usize] {
        let ix = s.ix + tran.dix;
        if ix < 0 || ix >= cell_num_x {
            return MAX_COST;
        }
        let iy = s.iy + tran.diy;
        if iy < 0 || iy >= cell_num_y {
            return MAX_COST;
        }
        let it = (tran.dit + cell_num_t) % cell_num_t;
        let after = &states[to_index_raw(ix, iy, it, cell_num_x, cell_num_t) as usize];
        if !after.free || (after.extended && !s.extended) {
            return MAX_COST;
        }
        let weight = tran.prob as u64;
        if REJECT_UNREACHED {
            let weight = u128::from(weight);
            if (ix, iy, it) == (s.ix, s.iy, s.it) {
                stay += weight;
            } else if after.total_cost >= MAX_COST {
                return MAX_COST;
            } else {
                live_cost += u128::from(after.total_cost) * weight;
            }
            live_cost += (u128::from(after.penalty) + u128::from(after.local_penalty)) * weight;
        } else {
            cost = cost.wrapping_add(
                after
                    .total_cost
                    .wrapping_add(after.penalty)
                    .wrapping_add(after.local_penalty)
                    .wrapping_mul(weight),
            );
        }
    }
    if REJECT_UNREACHED {
        // Solve V = cost + p(stay)*V. A pure self-loop cannot reach a goal.
        let base = u128::from(PROB_BASE);
        if stay >= base {
            return MAX_COST;
        }
        let adjusted = (live_cost + u128::from(a.cost) * base).saturating_sub(base * base);
        let value = if stay == 0 { adjusted >> PROB_BASE_BIT } else { adjusted / (base - stay) };
        return u64::try_from(value).unwrap_or(MAX_COST).min(MAX_COST);
    }
    // State.penalty already includes the original one-second action cost.
    // Replace it after averaging; probabilities sum to PROB_BASE, so the
    // constant shift is exact and the default preserves the original arithmetic.
    (cost >> PROB_BASE_BIT).wrapping_add(a.cost.wrapping_sub(PROB_BASE))
}

/// 本家 `valueIteration`。free でない/final_state なら 0 を返し更新しない。
/// `final_state`/非 `free` セルは `None`。それ以外は **書き込まずに** min over アクションの
/// `(min_cost, optimal_action)` を返す。u64 高速ソルバの近似版（Tau の非書込閾値判定等）で使う。
pub(crate) fn min_action_cost<const REJECT_UNREACHED: bool>(
    states: &[State],
    actions: &[Action],
    idx: usize,
    (cell_num_x, cell_num_y, cell_num_t): (i32, i32, i32),
    goal_distance_squared: f64,
) -> Option<(u64, Option<usize>)> {
    if !states[idx].free || states[idx].final_state {
        return None;
    }
    let mut min_cost: u64 = MAX_COST;
    let mut min_action: Option<usize> = None;
    let s = &states[idx];
    for (ai, a) in actions.iter().enumerate() {
        if REJECT_UNREACHED && !a.available_at(goal_distance_squared) {
            continue;
        }
        let c = action_cost::<REJECT_UNREACHED>(states, a, s, cell_num_x, cell_num_y, cell_num_t);
        if c < min_cost {
            min_cost = c;
            min_action = Some(ai);
        }
    }
    Some((min_cost, min_action))
}

pub(crate) fn value_iteration_raw(
    states: &mut [State],
    actions: &[Action],
    idx: usize,
    cell_num_x: i32,
    cell_num_y: i32,
    cell_num_t: i32,
) -> u64 {
    let update =
        min_action_cost::<false>(states, actions, idx, (cell_num_x, cell_num_y, cell_num_t), 0.0);
    apply_bellman_update(&mut states[idx], update)
}

fn apply_bellman_update(state: &mut State, update: Option<(u64, Option<usize>)>) -> u64 {
    let Some((cost, action)) = update else {
        return 0;
    };
    let delta = cost.abs_diff(state.total_cost);
    state.total_cost = cost;
    state.optimal_action = action;
    delta
}

/// 本家 `valueFunctionWriter` / `policyWriter` 相当のプレーンデータ。
/// `layers[t]` は長さ `cell_num_x*cell_num_y`、索引 `iy*cell_num_x + ix`。
pub struct GridLayers {
    pub cell_num_x: i32,
    pub cell_num_y: i32,
    pub cell_num_t: i32,
    pub layers: Vec<Vec<f64>>,
}

#[cfg(test)]
#[path = "value_iterator_tests.rs"]
mod tests;
