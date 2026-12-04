//! Local field access, scan updates, refinement, and control decisions.
use super::*;
use vi_lib::State;

impl PlannerCore {
    pub(super) fn clear_running_action(&self) {
        *lock(&self.running_action) = None;
    }

    // ──────────────────────────────────────────────────────────────────────
    // 狭域が読み書きする密な局所 VI
    //
    // 密経路は全域の ValueIteratorLocal そのもの、compact 経路はハイドレート済み
    // パッチ。追従側 (observe_scan / refine_* / decide / window_value_grid) は
    // この 2 つを区別しない。
    // ──────────────────────────────────────────────────────────────────────

    pub(super) fn local(&self) -> Option<&ValueIteratorLocal> {
        match &self.cached.as_ref()?.field {
            Field::Dense(vi) => Some(vi),
            Field::Compact(_) => {
                let p = self.patch.as_ref()?;
                p.at.map(|_| &p.vi)
            }
        }
    }

    pub(super) fn local_mut(&mut self) -> Option<&mut ValueIteratorLocal> {
        let compact = matches!(self.cached.as_ref()?.field, Field::Compact(_));
        if compact {
            let p = self.patch.as_mut()?;
            p.at?;
            return Some(&mut p.vi);
        }
        match &mut self.cached.as_mut()?.field {
            Field::Dense(vi) => Some(vi),
            Field::Compact(_) => None,
        }
    }

    /// ローカルウィンドウをロボット位置中心へ移動 (本家 `setLocalWindow`)。
    /// compact 経路では、必要ならその前にパッチを置き直して compact の場から
    /// 起こし直す。前の位置での成果は `commit_window` が毎 tick sink へ返して
    /// あるので、置き直しで失われるものは無い。
    pub fn set_window(&mut self, pose: PoseView) {
        let old_origin = self.patch.as_ref().and_then(|p| p.at);
        // build / cached / patch / penalty は別フィールドなので分割して借りられる。
        let build = &self.build;
        let patch = &mut self.patch;
        let overlay = self.penalty.as_ref();
        let Some(c) = self.cached.as_mut() else { return };
        match &mut c.field {
            Field::Dense(vi) => vi.set_local_window(pose.x, pose.y, pose.yaw_rad),
            Field::Compact(f) => {
                let Some(p) = patch.as_mut() else { return };
                let res = f.resolution;
                let gx = ((pose.x - f.origin.0) / res).floor() as i32;
                let gy = ((pose.y - f.origin.1) / res).floor() as i32;
                if p.needs_recenter(gx, gy) {
                    let origin = (gx - p.half, gy - p.half);
                    p.hydrate(f, build, overlay, origin);
                    if self.cfg.sigma_margin_gain > 0.0
                        && build.static_costmap.as_ref().is_some_and(|map| map.has_no_entry())
                    {
                        p.vi.set_obstacle_dist_from_map(&build.grid, origin);
                    }
                }
                p.vi.set_local_window(pose.x, pose.y, pose.yaw_rad);
            }
        }
        if self.patch.as_ref().and_then(|p| p.at) != old_origin {
            self.invalidate_local_window();
        }
        self.update_local_ownership();
    }

    /// スキャンのヒット点周辺に local_penalty を注入 (本家 `setLocalCost`)。
    /// `set_window` 後に呼ぶこと (ウィンドウ外のヒットは無視される)。
    pub fn observe_scan(&mut self, scan: &LaserScan, pose: PoseView) {
        self.observe_scan_gated(scan, pose, 0);
    }

    /// 品質ゲート付きの [`Self::observe_scan`]: 注入 penalty を `scan_penalty >> shift` に
    /// 減衰する。自己位置のフィットが怪しい tick は localizer 自身がそれを
    /// `quality()` で知っている — そのスキャンの投影は地図とずれており、満額で
    /// 塗るとゴースト壁がロボットを global 勾配との間に挟んで止める。shift は
    /// [`quality_shift`] で quality から量子化する。0 は `observe_scan` と同一。
    pub fn observe_scan_gated(&mut self, scan: &LaserScan, pose: PoseView, shift: u32) {
        self.observe_scan_gated_from(scan, pose, Some(pose), shift);
    }

    /// Process a queued scan. Costs retain their follow-window projection, but
    /// collision hits use the observation pose, not the later control pose.
    pub fn observe_scan_gated_from(
        &mut self,
        scan: &LaserScan,
        pose: PoseView,
        observation_pose: Option<PoseView>,
        shift: u32,
    ) {
        if self.cfg.follow_controller == FollowKind::Greedy && self.cfg.scan_collision_radius > 0.0 {
            if let Some(observation_pose) = observation_pose {
                self.scan_collision.observe(scan, observation_pose);
            }
        }
        let map_clear = self.cfg.map_clear_from_scan;
        let radius = self.cfg.scan_penalty_radius;
        let penalty = self.cfg.scan_penalty;
        let before = self.local_inputs();
        if let Some(vi) = self.local_mut() {
            vi.clear_map_from_scan = map_clear;
            vi.scan_penalty_radius = radius;
            vi.scan_penalty = penalty;
            vi.set_local_cost_attenuated(scan, pose.x, pose.y, pose.yaw_rad, shift);
        }
        self.harvest_penalties();
        self.invalidate_local_inputs(before);
    }

    /// 自己位置の広がり `sigma_m` [m] に応じて壁際のマージンを広げる
    /// (上田ら 2023 4·2·2 のマージン膨張 — [`PlanConfig::sigma_margin_gain`])。
    /// `set_window` の後、`refine_for` の前に 1 tick 1 回呼ぶ。
    ///
    /// 膨張量はウィンドウの**最小**半軸でクランプする。窓が丸ごと帯になると
    /// ロボットが出口を失い、`decide` が NoAction を返し続けて停止するため。
    /// 異方・変形する形状では一番細い方向が先に埋まるので、そこで測る。
    pub fn inflate_by_sigma(&mut self, sigma_m: f64) {
        let gain = self.cfg.sigma_margin_gain;
        if gain <= 0.0 || sigma_m <= 0.0 {
            return;
        }
        let extra = (sigma_m * gain).min(self.build.local_shape.min_radius_m());
        let before = self.local_inputs();
        if let Some(vi) = self.local_mut() {
            vi.inflate_by_sigma(extra);
        }
        self.harvest_penalties();
        self.invalidate_local_inputs(before);
    }

    /// ローカルウィンドウ内の価値反復を `budget` の範囲で回す (本家
    /// `localValueIterationWorker` の常駐スレッドを制御周期内の時間予算に
    /// 置き換えたもの)。1 パスの Δ 合計が 0 になったら予算を残して早期リターン
    /// する。戻り値は最後のパスの Δ 合計。
    pub fn refine_for(&mut self, budget: Duration) -> u64 {
        let t0 = Instant::now();
        loop {
            let (pass_delta, stopped) = self.refine_pass_until(|| t0.elapsed() >= budget);
            if pass_delta > 0 {
                self.global.certified = false;
            }
            // 狭域が共有場を動かした。全域掃きに伝播させる仕事があると印を付ける。
            // compact は窓を書き戻して初めて共有場が動くので、印は `commit_window`
            // が (書けた範囲を待ち行列へ入れるのと同時に) 立てる。ここで立てると、
            // 書き戻す先が無い Δ でも掃きスレッドを起こしてしまう。
            if pass_delta > 0 && !self.cfg.use_compact() {
                self.dirty = true;
                // ponytail: `global_sweep: false` だと掃きスレッドが立たないので、
                // ここで積んだ種は誰も引き取らない。地図 1 枚ぶんのビットボード
                // (19F scale 2 で 16 KB) が飽和するだけの有界な空振りなので、
                // `dirty` を立てるほうと揃えてそのままにしてある。気になるなら
                // 両方まとめて `cfg.global_sweep` で塞ぐこと。
                self.seed_sweep_window();
            }
            if stopped || pass_delta == 0 {
                // compact 経路は窓を sink へ返して初めて共有場になる。予算切れでも
                // 返す (次の tick で続きから精密化する)。密経路では何もしない。
                self.commit_window();
                if !stopped && pass_delta == 0 {
                    self.certify_local();
                }
                return pass_delta;
            }
        }
    }

    /// ウィンドウ全体を `n` パス回す (決定的テスト用)。
    #[cfg(test)]
    pub fn refine_passes(&mut self, n: usize) {
        for _ in 0..n {
            let (delta, stopped) = self.refine_pass_until(|| false);
            if delta > 0 {
                self.global.certified = false;
            }
            if delta > 0 && !self.cfg.use_compact() {
                self.dirty = true;
                self.seed_sweep_window();
            }
            if !stopped && delta == 0 {
                self.certify_local();
            }
        }
        self.commit_window();
    }

    /// ウィンドウ 1 パス。`should_stop` は x 列ごとに観測し、途中打ち切り時は
    /// `(それまでの Δ 合計, true)` を返す。
    pub(super) fn refine_pass_until(&mut self, should_stop: impl Fn() -> bool) -> (u64, bool) {
        let Some(vi) = self.local_mut() else {
            return (0, true);
        };
        let nt = vi.base.cell_num_t;
        let mut delta = 0u64;
        let mut stopped = false;
        for iix in vi.local_ix_min..=vi.local_ix_max {
            if should_stop() {
                stopped = true;
                break;
            }
            for iiy in vi.local_iy_min..=vi.local_iy_max {
                // 窓の形は `in_local_area` 一点で決まる (スキャン注入と同じ判定)。
                if !vi.in_local_area(iix, iiy) {
                    continue;
                }
                for iit in 0..nt {
                    let i = vi.base.to_index(iix, iiy, iit) as usize;
                    delta = delta.saturating_add(vi.value_iteration_local(i));
                }
            }
        }
        (delta, stopped)
    }

    /// 現在姿勢の判断 (読み取り専用)。実体は [`PlanConfig::follow_controller`] で
    /// 選んだ [`FollowController`] — 既定の greedy は本家 `ViNode::decision` の
    /// `posToAction` 相当 (方策が無ければ近傍借用)、dwa は連続行動。
    /// compact 経路では `set_window` でパッチを起こしてから呼ぶこと。
    pub fn decide(&self, pose: PoseView) -> Decision {
        self.decide_with_turn_recovery(pose, false).0
    }

    fn decide_with_turn_recovery(&self, pose: PoseView, stalled_turn: bool) -> (Decision, bool) {
        if self.at_safe_arrival_pose(pose) {
            return (Decision::Goal, false);
        }
        let Some(local) = self.local() else { return (Decision::NoAction, false) };
        let (x, y, t) = pose_to_cell(&local.base, pose.x, pose.y, pose.yaw_rad);
        let vi = &local.base;
        if self.is_terminal_cell(vi, x, y) {
            return (self.finish_goal(pose, &self.scan_collision), false);
        }
        if is_final(vi, x, y, t) {
            return (Decision::Goal, false);
        }
        let radius = self.cfg.scan_collision_radius;
        let greedy = self.cfg.follow_controller == FollowKind::Greedy && radius > 0.0;
        let mut decision = self.follow.decide(vi, &self.cfg, pose);
        match decision {
            Decision::Goal => return (decision, false),
            Decision::Action { fw, rot_deg, .. } if self.action_clear(pose, (fw, rot_deg)) => {}
            Decision::NoAction if !greedy => return (decision, false),
            Decision::NoAction | Decision::Action { .. } => {
                if !vi.in_map_area(x, y) {
                    return (Decision::NoAction, false);
                }
                let state = &vi.states[vi.to_index(x, y, t) as usize];
                if !state.free {
                    return (Decision::NoAction, false);
                }
                decision = vi
                    .actions
                    .iter()
                    .filter_map(|action| {
                        let (fw, rot_deg) = (action.delta_fw, action.delta_rot);
                        let cost = self.safe_cost(vi, state, (x, y, t), pose, action)?;
                        Some((
                            cost,
                            Decision::Action {
                                id: Some(action.id as usize),
                                fw,
                                rot_deg,
                            },
                        ))
                    })
                    .min_by_key(|&(rank, _)| rank)
                    .map_or(Decision::NoAction, |(_, alternative)| alternative);
            }
        }
        if greedy
            && self.build.goal_plan_radius.is_some()
            && matches!(decision, Decision::Action { fw: 0.0, .. })
        {
            if let Some(escape) = self.forward_escape(vi, pose, stalled_turn) {
                return escape;
            }
        }
        (decision, false)
    }

    /// 制御ループの 1 tick 分の判断。[`Self::decide`] に加え、greedy の行動を
    /// モデルどおり 1 秒 (`1 / dwa_tick_s` tick) 続ける。1 tick に 1 回だけ呼ぶこと。
    pub fn decide_tick(&self, pose: PoseView) -> Decision {
        self.decide_tick_with_turn_recovery(pose, false, false).0
    }

    /// The returned flag marks an action whose authorization expires with the scan.
    pub fn decide_tick_with_turn_recovery(
        &self,
        pose: PoseView,
        stalled_turn: bool,
        fresh_scan: bool,
    ) -> (Decision, bool) {
        let (decision, uphill) = self.decide_with_turn_recovery(pose, stalled_turn && fresh_scan);
        if self.cfg.follow_controller != FollowKind::Greedy {
            return (decision, uphill);
        }
        // Each action models one second of motion, but the loop decides every
        // tick. Re-deciding mid-action lets two neighboring cells undo each
        // other's choice, so finish the action unless it stops being safe.
        let ticks = (1.0 / self.cfg.dwa_tick_s).round() as u32;
        let mut running = lock(&self.running_action);
        let prior = running.filter(|&(_, _, uphill)| !uphill || fresh_scan);
        if let (Decision::Action { id: Some(next), .. }, Some((prev, done, held_uphill))) = (decision, prior)
        {
            if next != prev && done < ticks {
                if let Some(kept) = self.continue_action(pose, prev) {
                    *running = Some((prev, done + 1, held_uphill));
                    return (kept, held_uphill);
                }
            }
        }
        *running = match (decision, prior) {
            (Decision::Action { id: Some(id), .. }, Some((prev, done, _))) if prev == id => {
                Some((id, done + 1, uphill))
            }
            (Decision::Action { id: Some(id), .. }, _) => Some((id, 1, uphill)),
            _ => None,
        };
        (decision, uphill)
    }

    /// The running action, if it is still collision-free from the actual cell.
    fn continue_action(&self, pose: PoseView, id: usize) -> Option<Decision> {
        let vi = &self.local()?.base;
        let (x, y, t) = pose_to_cell(vi, pose.x, pose.y, pose.yaw_rad);
        if !vi.in_map_area(x, y) || is_final(vi, x, y, t) || self.is_terminal_cell(vi, x, y) {
            return None;
        }
        let state = &vi.states[vi.to_index(x, y, t) as usize];
        let action = vi.actions.iter().find(|a| a.id as usize == id)?;
        if !state.free {
            return None;
        }
        self.safe_cost(vi, state, (x, y, t), pose, action)?;
        Some(Decision::Action { id: Some(id), fw: action.delta_fw, rot_deg: action.delta_rot })
    }

    /// Cost of a collision-free action whose successors all have usable values.
    fn safe_cost(
        &self,
        vi: &ValueIterator,
        state: &State,
        (x, y, t): (i32, i32, i32),
        pose: PoseView,
        action: &Action,
    ) -> Option<u64> {
        if !self.action_clear(pose, (action.delta_fw, action.delta_rot)) {
            return None;
        }
        // Neither discard a candidate because the current policy was
        // cleared nor let an unreached successor wrap into a finite cost.
        if action.state_transitions[t as usize].iter().any(|tr| {
            if tr.prob == 0 {
                return false;
            }
            let (nx, ny) = (x + tr.dix, y + tr.diy);
            if !vi.in_map_area(nx, ny) {
                return true;
            }
            let next = &vi.states[vi.to_index(nx, ny, tr.dit.rem_euclid(vi.cell_num_t)) as usize];
            !next.free || next.total_cost >= MAX_COST
        }) {
            return None;
        }
        let cost = vi.action_cost(state, action);
        (cost < MAX_COST).then_some(cost)
    }

    pub(super) fn action_clear(&self, pose: PoseView, motion: (f64, f64)) -> bool {
        let radius = self.cfg.scan_collision_radius;
        self.permits_motion(pose, motion.0, motion.1)
            && !self.scan_collision.blocks(pose, motion.0, motion.1, radius)
            && (self.build.goal_plan_radius.is_none()
                || super::rollout_recovery::map_motion_free(&self.build.grid, pose, motion, radius))
    }

    /// belief 仮説集合での判断 (QMDP — [`qmdp_decide`])。読む場は [`Self::decide`]
    /// と同じ密な局所場 (compact 経路では `set_window` 済みパッチ — パッチ外の
    /// 仮説は評価対象外)。仮説が割れていても「どの仮説でも悪くない行動」を選び、
    /// 有意な仮説が衝突と言う行動しか無ければ `NoAction` (停止)。
    /// `follow_controller` (dwa/mppi) は経由しない — 多峰時は離散 QMDP が優先で、
    /// 単峰時は呼び出し側が [`Self::decide`] へフォールバックする分担。
    pub fn decide_qmdp(&self, hyps: &[(PoseView, f64)]) -> Decision {
        let Some(local) = self.local() else { return Decision::NoAction };
        match qmdp_decide(&local.base, hyps) {
            QmdpDecision::Goal => Decision::Goal,
            QmdpDecision::Action(ai) => {
                let a = &local.base.actions[ai];
                if hyps.iter().any(|&(pose, weight)| {
                    weight > 0.0 && !self.permits_motion(pose, a.delta_fw, a.delta_rot)
                }) {
                    return Decision::NoAction;
                }
                Decision::Action { id: Some(a.id as usize), fw: a.delta_fw, rot_deg: a.delta_rot }
            }
            QmdpDecision::NoAction => Decision::NoAction,
        }
    }}
