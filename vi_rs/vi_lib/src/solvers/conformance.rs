//! 全 `U64Solver` 変種の共通 conformance テスト。散在していた per-solver
//! `parity_standard_maps_*` テストの置き換えで、**全ソルバ**を同じ観点でゲートする:
//!
//! 1. **収束**: 標準 3 マップ (empty / obstacle / sentinel) で `converged`。
//! 2. **正しさ** (caps 駆動):
//!    - `caps().exact` → Reference 固定点と bit-exact (値 + 方策)。
//!    - 近似 (`exact == false`) → Reference が到達する全セルへ到達し、
//!      `partial == UpperBound` なら全セルで V ≥ v* (妥当な Bellman 更新のみ =
//!      上界不変条件)。
//! 3. **境界観測**: `boundary` が少なくとも 1 回呼ばれ、`iters` が単調非減少で、
//!    プローブの場が Partiality の不変条件 (UpperBound: V ≥ v* / ExactPrefix:
//!    V ∈ {v*, MAX_COST}) を**solve の途中でも**満たす。
//! 4. **cancel 即時性**: 最初の境界で `Cancel` → `cancelled=true` で即座に戻る
//!    (priority 系は従来これが不可能だった)。
//! 5. **Stop 健全性 (early_start)**: 「起点からゴールへ方策が繋がった」時点で `Stop`
//!    した場の上で、実際に `rollout_path_on` がゴールへ着く。
//! 6. **掃き直し** (`caps().resweep`): 収束後の場に `local_penalty` を足して同じ
//!    ソルバを再度回すと、全走査で同じことをした場と一致する (値が**上がる**向きの
//!    伝播)。false を宣言したソルバは対象外。
//!
//! Reference 固定点 (本家全走査) が全ソルバ共通のオラクル。

use crate::params::MAX_COST;
use crate::planner::rollout_path_on;
use crate::solvers::observe::{SolveFlow, SolveObserver, SolveProbe};
use crate::solvers::test_support::{make_vi, run_reference_to_fixed_point, standard_maps, REACH};
use crate::solvers::{solve, solve_observed, Partiality, U64Solver};
use crate::value_iterator::ValueIterator;

/// テスト対象の全変種。
fn all_solvers() -> Vec<(&'static str, U64Solver)> {
    U64Solver::NAMED_DEFAULTS.to_vec()
}

fn exact_fixed_point(w: i32, h: i32, occ: &[i8]) -> ValueIterator {
    let mut vi = make_vi(w, h, occ.to_vec());
    run_reference_to_fixed_point(&mut vi);
    vi
}

/// 到達可能セルの最遠点 (Reference 固定点で最大値) をセル中心のポーズにして返す。
/// Stop 健全性テストのロールアウト起点。
fn farthest_reachable_pose(exact: &ValueIterator) -> (f64, f64, f64) {
    let s = exact
        .states
        .iter()
        .filter(|s| s.free && !s.final_state && s.total_cost < REACH)
        .max_by_key(|s| s.total_cost)
        .expect("到達可能セルが存在するはず");
    let res = exact.xy_resolution;
    let x = exact.map_origin_x + (s.ix as f64 + 0.5) * res;
    let y = exact.map_origin_y + (s.iy as f64 + 0.5) * res;
    let yaw = (s.it as f64 * exact.t_resolution).to_radians();
    (x, y, yaw)
}

const MAX_ITER: u32 = 4000;
const ROLLOUT_STEPS: usize = 4000;
const START_TOL: i32 = 2;

// ──────────────────────────────────────────────────────────────────────────────
// 1+2. 収束と正しさ (caps 駆動)
// ──────────────────────────────────────────────────────────────────────────────

#[test]
fn conformance_converges_and_matches_caps() {
    for (map_name, w, h, occ) in standard_maps() {
        let exact = exact_fixed_point(w, h, &occ);
        for (name, solver) in all_solvers() {
            let caps = solver.caps();
            let mut vi = make_vi(w, h, occ.clone());
            let stats = solve(&mut vi, solver, MAX_ITER);
            assert!(stats.converged, "{name}@{map_name}: must converge");

            let mut n_reach = 0u64;
            for i in 0..exact.states.len() {
                let a = &exact.states[i];
                let b = &vi.states[i];
                if a.total_cost < REACH {
                    n_reach += 1;
                    if caps.exact {
                        assert_eq!(
                            a.total_cost, b.total_cost,
                            "{name}@{map_name}: total_cost mismatch @ state {i} \
                             (ix={},iy={},it={})",
                            a.ix, a.iy, a.it
                        );
                        assert_eq!(
                            a.optimal_action, b.optimal_action,
                            "{name}@{map_name}: policy mismatch @ state {i} \
                             (ix={},iy={},it={})",
                            a.ix, a.iy, a.it
                        );
                    } else {
                        // 近似でも「Reference が到達する集合」へは到達すること。
                        assert!(
                            b.total_cost < REACH,
                            "{name}@{map_name}: 近似ソルバが到達可能セルへ未到達 @ {i} \
                             (ix={},iy={},it={})",
                            a.ix, a.iy, a.it
                        );
                    }
                }
                // 上界不変条件 (UpperBound を宣言する全ソルバ、近似含む)。
                if caps.partial == Partiality::UpperBound {
                    assert!(
                        b.total_cost >= a.total_cost,
                        "{name}@{map_name}: V < v* (上界破れ) @ state {i}: {} < {}",
                        b.total_cost,
                        a.total_cost
                    );
                }
            }
            assert!(n_reach > 0, "{map_name}: 到達可能セルが存在するはず");
        }
    }
}

#[test]
fn conformance_stochastic_cycle_in_obstacle_margin() {
    use crate::params::PROB_BASE;
    use crate::{Action, OccupancyGrid, State, StateTransition};

    let fixture = || {
        // At x=1 two headings depend on each other, but either can move to the goal
        // (x=0) with probability 1023/1024. The wall at x=2 penalizes the cycle, not the goal.
        let mut action = Action::new("escape", 1.0, 0.0, 0);
        let p = (PROB_BASE / 1024) as i32;
        action.state_transitions = (0..2)
            .map(|it| {
                vec![
                    StateTransition::new(0, 0, 1 - it, p),
                    StateTransition::new(-1, 0, 0, 1023 * p),
                ]
            })
            .collect();
        let map = OccupancyGrid {
            width: 5,
            height: 1,
            resolution: 1.0,
            origin_x: 0.0,
            origin_y: 0.0,
            origin_quat: Default::default(),
            data: vec![0, 0, 100, 100, 0],
        };
        let mut vi = ValueIterator::new(vec![action], 1);
        vi.cell_num_x = 5;
        vi.cell_num_y = 1;
        vi.cell_num_t = 2;
        vi.xy_resolution = 1.0;
        vi.t_resolution = 180.0;
        vi.states = (0..5)
            .flat_map(|x| (0..2).map(move |it| (x, it)))
            .map(|(x, it)| State::from_occupancy(x, 0, it, &map, 1, 30.0, 5))
            .collect();
        assert!(vi.states[2].penalty > PROB_BASE);
        for s in &mut vi.states[..2] {
            s.final_state = true;
            s.total_cost = 0;
        }
        vi.set_sweep_orders();
        vi
    };
    let mut exact = fixture();
    assert!(solve(&mut exact, U64Solver::Reference, MAX_ITER).converged);
    assert!(exact.states[2..4].iter().all(|s| s.total_cost < REACH));
    assert!(exact.states[8..].iter().all(|s| s.total_cost == MAX_COST));
    let mut mismatches = Vec::new();
    for (name, solver) in all_solvers() {
        if !matches!(
            solver,
            U64Solver::Frontier2DPar
                | U64Solver::Frontier2DParUnsafe
                | U64Solver::Frontier2DFused
                | U64Solver::Frontier2DSparse
                | U64Solver::Frontier2DSparseCompact { .. }
        ) {
            continue;
        }
        let mut vi = fixture();
        let converged = solve(&mut vi, solver, MAX_ITER).converged;
        for (i, (want, got)) in exact.states.iter().zip(&vi.states).enumerate() {
            if want.total_cost != got.total_cost || !converged {
                mismatches.push((name, i, want.total_cost, got.total_cost, converged));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "(solver, state, expected, actual, converged): {mismatches:?}"
    );
}

#[test]
fn conformance_upper_bound_weighted_sum_does_not_wrap() {
    use crate::params::PROB_BASE;
    use crate::solvers::frontier2d_fused::action_cost_fused;
    use crate::solvers::frontier2d_pad::{action_cost_pad, ActionTransitions};

    let hot = [[MAX_COST, 9], [MAX_COST, 2], [0, PROB_BASE]];
    let cp = [MAX_COST + 9, MAX_COST + 2, PROB_BASE];
    let quarter = PROB_BASE / 4;
    let mixed = ActionTransitions {
        buckets: vec![(0, quarter), (1, quarter), (2, 2 * quarter)],
        cost_adjustment: (PROB_BASE / 2).wrapping_sub(PROB_BASE),
    };
    // Both quarter-weighted products fit individually; their sum does not.
    // Fractional penalties must be carried across buckets before rounding.
    let q = |action: &ActionTransitions| {
        [
            action_cost_pad(&hot[..], &[true; 3], action, 0),
            action_cost_fused(&cp[..], action, 0),
        ]
    };
    assert_eq!(q(&mixed), [MAX_COST / 2 + 2; 2], "pad, fused");
    let closed = ActionTransitions {
        buckets: vec![(0, PROB_BASE)],
        cost_adjustment: 0,
    };
    assert_eq!(q(&closed), [MAX_COST; 2], "pad, fused");
}

#[test]
fn conformance_action_costs_choose_cheaper_action_and_keep_penalties() {
    use crate::params::PROB_BASE;
    use crate::{Action, OccupancyGrid, StateTransition};

    for (name, solver) in all_solvers() {
        let actions = [2.0, 0.5]
            .into_iter()
            .map(|seconds| {
                let mut action = Action::new("forward", 1.0, 0.0, 0)
                    .with_cost_seconds(seconds)
                    .unwrap();
                action.state_transitions = vec![vec![StateTransition::new(
                    0,
                    1,
                    0,
                    i32::try_from(PROB_BASE).unwrap(),
                )]];
                action
            })
            .collect();
        let mut vi = ValueIterator::new(actions, 1);
        let map = OccupancyGrid {
            width: 3,
            height: 9,
            resolution: 1.0,
            origin_x: 0.0,
            origin_y: 0.0,
            origin_quat: Default::default(),
            data: [100, 0, 100].repeat(9),
        };
        vi.cell_num_x = 3;
        vi.cell_num_y = 9;
        vi.cell_num_t = 1;
        vi.xy_resolution = 1.0;
        vi.t_resolution = 360.0;
        vi.states = (0..9)
            .flat_map(|y| (0..3).map(move |x| (x, y)))
            .map(|(x, y)| crate::State::from_occupancy(x, y, 0, &map, 0, 0.0, 3))
            .collect();
        vi.set_sweep_orders();
        // With one row of padding, the transition from row 6 to 7 crosses
        // an 8-row compact block boundary.
        let index = |y: usize| 3 * y + 1;
        let upstream = index(6);
        let before_goal = index(7);
        let goal = index(8);
        vi.states[before_goal].penalty = 4 * PROB_BASE;
        vi.states[before_goal].local_penalty = 2 * PROB_BASE;
        vi.states[goal].final_state = true;
        vi.states[goal].total_cost = 0;

        let stats = solve(&mut vi, solver, MAX_ITER);

        assert!(stats.converged, "{name}");
        assert_eq!(vi.states[upstream].total_cost, 6 * PROB_BASE, "{name}: upstream");
        assert_eq!(vi.states[before_goal].total_cost, PROB_BASE / 2, "{name}: goal step");
        assert_eq!(
            vi.states[upstream].optimal_action,
            Some(1),
            "{name}: upstream policy"
        );
        assert_eq!(vi.states[before_goal].optimal_action, Some(1), "{name}: goal policy");
        assert_eq!(vi.states[goal].total_cost, 0, "{name}: pinned goal");
    }
}

#[test]
fn conformance_nonuniform_costs_match_reference_on_stochastic_transitions() {
    let costs = [1.0, 2.0, 0.5, 1.5, 0.75, 3.0];
    let (w, h) = (23, 20);
    let mut occ = vec![0; (w * h) as usize];
    for row in occ.chunks_exact_mut(w as usize).take(13) {
        row[5..11].fill(100);
    }
    let configured = || {
        let mut vi = make_vi(w, h, occ.clone());
        vi.actions = vi
            .actions
            .into_iter()
            .zip(costs)
            .map(|(action, seconds)| action.with_cost_seconds(seconds).unwrap())
            .collect();
        vi
    };
    let mut exact = configured();
    run_reference_to_fixed_point(&mut exact);
    assert!(exact.states.iter().any(|s| s.iy >= 16 && s.total_cost < REACH));
    assert!(exact.states.iter().any(|s| s.ix >= 11 && s.total_cost < REACH));
    for (name, solver) in all_solvers() {
        let mut vi = configured();
        let stats = solve(&mut vi, solver, MAX_ITER);
        assert!(stats.converged, "{name}");
        for (i, (expected, actual)) in exact.states.iter().zip(&vi.states).enumerate() {
            if expected.total_cost < REACH {
                assert!(actual.total_cost < REACH, "{name}: reachable @ {i}");
                if solver.caps().exact {
                    assert_eq!(actual.total_cost, expected.total_cost, "{name}: value @ {i}");
                    assert_eq!(actual.optimal_action, expected.optimal_action, "{name}: policy @ {i}");
                }
            } else if !expected.free {
                assert_eq!(actual.total_cost, MAX_COST, "{name}: obstacle @ {i}");
                assert_eq!(actual.optimal_action, None, "{name}: obstacle policy @ {i}");
            }
        }
    }
}

/// 並列ソルバは行バンド分割・work stealing が効く広いマップでも parity を確認する
/// (旧 fused/sparse/par_unsafe の larger-map テストの置き換え)。
#[test]
fn conformance_parallel_solvers_larger_map() {
    let (w, h) = (32, 24);
    let occ = vec![0i8; (w * h) as usize];
    let exact = exact_fixed_point(w, h, &occ);
    for (name, solver) in all_solvers() {
        if !solver.caps().parallel {
            continue;
        }
        let mut vi = make_vi(w, h, occ.clone());
        let stats = solve(&mut vi, solver, MAX_ITER);
        assert!(stats.converged, "{name}: must converge");
        for i in 0..exact.states.len() {
            let a = &exact.states[i];
            if a.total_cost < REACH {
                assert_eq!(a.total_cost, vi.states[i].total_cost, "{name}: value @ {i}");
                assert_eq!(
                    a.optimal_action, vi.states[i].optimal_action,
                    "{name}: policy @ {i}"
                );
            }
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 3. 境界観測 (プローブの場が途中でも不変条件を満たす)
// ──────────────────────────────────────────────────────────────────────────────

struct InvariantObserver<'a> {
    exact: &'a ValueIterator,
    partial: Partiality,
    calls: u32,
    prev_iters: u32,
    violations: Vec<String>,
}

impl SolveObserver for InvariantObserver<'_> {
    fn interval(&self) -> u32 {
        1
    }
    fn boundary(&mut self, probe: &mut dyn SolveProbe) -> SolveFlow {
        self.calls += 1;
        let iters = probe.iters();
        if iters < self.prev_iters {
            self.violations
                .push(format!("iters 逆行: {} -> {}", self.prev_iters, iters));
        }
        self.prev_iters = iters;

        // 場の不変条件は数回に 1 回だけ検証 (毎境界で具現化すると O(n·境界数) が嵩む)。
        if self.calls % 3 != 1 {
            return SolveFlow::Continue;
        }
        let p = probe.policy();
        let (nx, ny, nt) = p.cell_num();
        for iy in 0..ny {
            for ix in 0..nx {
                for it in 0..nt {
                    let idx = (it + ix * nt + iy * nt * nx) as usize;
                    let a = self.exact.states[idx].total_cost;
                    let b = p.value_at(ix, iy, it);
                    let ok = match self.partial {
                        Partiality::UpperBound => b >= a,
                        Partiality::ExactPrefix => b == MAX_COST || b == a,
                    };
                    if !ok {
                        self.violations.push(format!(
                            "boundary#{}: ({ix},{iy},{it}) exact={a} probe={b} ({:?})",
                            self.calls, self.partial
                        ));
                        if self.violations.len() > 4 {
                            return SolveFlow::Cancel; // 打ち切って早期報告
                        }
                    }
                }
            }
        }
        SolveFlow::Continue
    }
}

#[test]
fn conformance_boundary_observation() {
    let (_, w, h, occ) = standard_maps().remove(0); // empty
    let exact = exact_fixed_point(w, h, &occ);
    for (name, solver) in all_solvers() {
        let mut vi = make_vi(w, h, occ.clone());
        let mut obs = InvariantObserver {
            exact: &exact,
            partial: solver.caps().partial,
            calls: 0,
            prev_iters: 0,
            violations: Vec::new(),
        };
        let out = solve_observed(&mut vi, solver, MAX_ITER, &mut obs);
        assert!(
            obs.violations.is_empty(),
            "{name}: 境界不変条件違反: {:?}",
            obs.violations
        );
        assert!(out.converged, "{name}: must converge (cancelled={})", out.cancelled);
        assert!(obs.calls >= 1, "{name}: boundary が一度も呼ばれていない");
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 4. cancel 即時性
// ──────────────────────────────────────────────────────────────────────────────

struct CancelAtFirstBoundary {
    calls: u32,
}

impl SolveObserver for CancelAtFirstBoundary {
    fn interval(&self) -> u32 {
        1
    }
    fn boundary(&mut self, _probe: &mut dyn SolveProbe) -> SolveFlow {
        self.calls += 1;
        SolveFlow::Cancel
    }
}

#[test]
fn conformance_cancel_is_prompt() {
    let (_, w, h, occ) = standard_maps().remove(0); // empty
    for (name, solver) in all_solvers() {
        // 完走時の反復数 (単位はソルバ固有だが、同一ソルバ内では比較可能)。
        let mut vi_full = make_vi(w, h, occ.clone());
        let full = solve(&mut vi_full, solver, MAX_ITER);
        assert!(full.converged, "{name}: full run must converge");

        let mut vi = make_vi(w, h, occ.clone());
        let mut obs = CancelAtFirstBoundary { calls: 0 };
        let out = solve_observed(&mut vi, solver, MAX_ITER, &mut obs);
        assert_eq!(obs.calls, 1, "{name}: 最初の境界で止まるはず");
        assert!(out.cancelled, "{name}: cancelled が立つはず");
        assert!(!out.converged && !out.stopped, "{name}: cancel は converge/stop と排他");
        assert!(
            out.iters <= full.iters,
            "{name}: cancel 後の反復 {} が完走 {} を超えている",
            out.iters,
            full.iters
        );
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// 5. Stop 健全性 (early_start の核心不変条件)
// ──────────────────────────────────────────────────────────────────────────────

struct StopWhenReachable {
    start: (f64, f64, f64),
    stopped_at: Option<u32>,
}

impl SolveObserver for StopWhenReachable {
    fn interval(&self) -> u32 {
        1
    }
    fn boundary(&mut self, probe: &mut dyn SolveProbe) -> SolveFlow {
        let p = probe.policy();
        let r = rollout_path_on(p, self.start.0, self.start.1, self.start.2, ROLLOUT_STEPS, START_TOL);
        if r.reached_goal() {
            self.stopped_at = Some(probe.iters());
            SolveFlow::Stop
        } else {
            SolveFlow::Continue
        }
    }
}

#[test]
fn conformance_stop_yields_rollout_ready_field() {
    for (map_name, w, h, occ) in standard_maps() {
        let exact = exact_fixed_point(w, h, &occ);
        let start = farthest_reachable_pose(&exact);
        for (name, solver) in all_solvers() {
            let mut vi = make_vi(w, h, occ.clone());
            let mut obs = StopWhenReachable { start, stopped_at: None };
            let out = solve_observed(&mut vi, solver, MAX_ITER, &mut obs);
            assert!(
                out.stopped || out.converged,
                "{name}@{map_name}: stop も converge もしなかった"
            );
            // Stop した場 (または収束した場) の上で、実際に使う経路が引けること。
            // これは vi_planner の early_start が依存する不変条件そのもの。
            let r = rollout_path_on(&vi, start.0, start.1, start.2, ROLLOUT_STEPS, START_TOL);
            assert!(
                r.reached_goal(),
                "{name}@{map_name}: stopped={} の場からロールアウトが失敗: {:?}",
                out.stopped,
                r.status
            );
        }
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// caps の明示的な期待 (実装とドキュメントのずれ検知)
// ──────────────────────────────────────────────────────────────────────────────

#[test]
fn caps_expectations() {
    use U64Solver::*;
    assert!(Reference.caps().exact);
    assert!(!PriorityLabelSetting.caps().exact);
    assert!(PriorityLabelCorrecting.caps().exact);
    let compact = Frontier2DSparseCompact { band: 0 }.caps();
    assert!(compact.exact && compact.out_of_core);
    assert_eq!(compact.partial, Partiality::ExactPrefix);
    assert!(Frontier2DSparse.caps().parallel);
    assert!(!Frontier2D.caps().out_of_core);
}

// ──────────────────────────────────────────────────────────────────────────────
// 6. 掃き直し: 収束後の場に後から入った penalty を伝播できるか (caps().resweep)
// ──────────────────────────────────────────────────────────────────────────────

/// 掃き直しで建てる壁の列と強さ。ゴール (セル (2,2)) の向こう側を塞ぐので、
/// その先のセルは迂回できず値が必ず上がる。
const RESWEEP_WALL_IX: i32 = 3;
const RESWEEP_BUMP: u64 = crate::params::PROB_BASE * 2048;

/// 素の場を `solver` で解く → 壁を建てる → **同じ solver でもう一度解く**。
/// 戻り値は `(掃き直した場, 壁を建てる前の値)`。
fn resweep_with(w: i32, h: i32, occ: &[i8], solver: U64Solver) -> (ValueIterator, Vec<u64>) {
    let mut vi = make_vi(w, h, occ.to_vec());
    solve(&mut vi, solver, MAX_ITER);
    let clean: Vec<u64> = vi.states.iter().map(|s| s.total_cost).collect();
    for s in vi.states.iter_mut() {
        if s.ix == RESWEEP_WALL_IX {
            s.local_penalty = RESWEEP_BUMP;
        }
    }
    solve(&mut vi, solver, MAX_ITER);
    (vi, clean)
}

/// **収束後の場に後から `local_penalty` が入っても、全走査と同じところまで
/// 掃き直せること** ([`crate::solvers::SolverCaps::resweep`])。
///
/// これは白紙から解く能力とは別の性質で、走行中のロボットが要求するのはこちら。
/// 伝播条件が「値が下がったときだけ」のソルバは、1 ラウンド目で活性集合が空に
/// なって**黙って**古い値を残すので、ここで落ちる。
///
/// # オラクルは「同じ場を全走査で掃き直したもの」
///
/// 「最初から壁を建てて解いた場」と比べては**いけない**。Bellman 作用素は
/// `cost >> PROB_BASE_BIT` で切り捨てるため、循環依存のあるセルでは不動点が
/// 1 LSB 幅の区間になり、上から降りてきたときと下から上がってきたときで最終値が
/// 1〜2 単位 (3e9 のうち) 食い違う。切り捨ての性質であって伝播の問題ではないので、
/// 比較は**同じ向きから寄せた場どうし**で行う。
#[test]
fn conformance_resweep_propagates_a_raised_penalty() {
    for (map_name, w, h, occ) in standard_maps() {
        let (truth, clean) = resweep_with(w, h, &occ, U64Solver::Reference);

        // 前提: 壁で実際に値が上がっていること。ここが空振りすると、下の一致は
        // 「どちらも何も伝播しなかった」でも通ってしまう。
        let risen = (0..truth.states.len())
            .filter(|&i| truth.states[i].total_cost < REACH)
            .filter(|&i| truth.states[i].total_cost > clean[i])
            .count();
        assert!(risen > 0, "[{map_name}] 壁で値が上がっていない — この試験は何も見ていない");

        for (name, solver) in all_solvers() {
            if !solver.caps().resweep {
                continue;
            }
            let (got, _) = resweep_with(w, h, &occ, solver);
            let bad = (0..truth.states.len())
                .filter(|&i| truth.states[i].total_cost < REACH)
                .filter(|&i| truth.states[i].total_cost != got.states[i].total_cost)
                .count();
            assert_eq!(
                bad, 0,
                "[{map_name}/{name}] 掃き直しが全走査に届いていないセルが {bad} 個                  (値を上げる向きの伝播が落ちている)"
            );
        }
    }
}
