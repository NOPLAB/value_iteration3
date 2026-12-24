//! `value_iterator.rs` のユニットテスト。`#[path]` で value_iterator の
//! サブモジュールとして取り込まれる（`super` は value_iterator を指す）。
//! 本家ワーカー実行経路 (`value_iteration_worker` / `run_value_iteration` /
//! `finished`) のテストは `solvers/original/tests.rs` にある。

use super::*;

#[test]
fn to_index_layout() {
    // cell_num_x=4, cell_num_t=60。
    assert_eq!(to_index_raw(0, 0, 0, 4, 60), 0);
    assert_eq!(to_index_raw(0, 0, 5, 4, 60), 5);
    assert_eq!(to_index_raw(1, 0, 0, 4, 60), 60);
    assert_eq!(to_index_raw(0, 1, 0, 4, 60), 240);
}

#[test]
fn cell_delta_negative_correction() {
    // xy_res=0.05。x=-0.01 → |x|/res=0.2 → floor 0 → x<0 → -0-1 = -1。
    let (ix, _, _) = cell_delta(-0.01, 0.0, 0.0, 0.05, 6.0);
    assert_eq!(ix, -1);
    // x=0.06 → 1.2 → floor 1。
    let (ix2, _, _) = cell_delta(0.06, 0.0, 0.0, 0.05, 6.0);
    assert_eq!(ix2, 1);
}

#[test]
fn cell_delta_theta_absolute_not_normalized() {
    // t=366, t_res=6 → floor(61) = 61 (絶対、wrap しない)。
    let (_, _, it) = cell_delta(0.0, 0.0, 366.0, 0.05, 6.0);
    assert_eq!(it, 61);
}

#[test]
fn no_noise_negative_theta_normalized_once() {
    // from_t=10, rot=-20 → to_t=-10 → +360 = 350。
    let (_, _, to_t) = no_noise_state_transition(0.0, -20.0, 0.0, 0.0, 10.0);
    assert!((to_t - 350.0).abs() < 1e-9);
}

#[test]
fn no_noise_over_360_not_normalized() {
    // from_t=350, rot=20 → to_t=370 (>=360 は残す)。
    let (_, _, to_t) = no_noise_state_transition(0.0, 20.0, 0.0, 0.0, 350.0);
    assert!((to_t - 370.0).abs() < 1e-9);
}

#[test]
fn no_noise_forward_uses_cos_sin() {
    // fw=0.3, from_t=0 → to_x=0.3, to_y=0。
    let (to_x, to_y, _) = no_noise_state_transition(0.3, 0.0, 0.0, 0.0, 0.0);
    assert!((to_x - 0.3).abs() < 1e-9);
    assert!(to_y.abs() < 1e-9);
}

fn free_grid(w: i32, h: i32) -> OccupancyGrid {
    OccupancyGrid {
        width: w,
        height: h,
        resolution: 0.05,
        origin_x: 0.0,
        origin_y: 0.0,
        origin_quat: Default::default(),
        data: vec![0; (w * h) as usize],
    }
}

#[test]
fn set_map_occupancy_populates_states_and_transitions() {
    let actions = vec![Action::new("forward", 0.3, 0.0, 0)];
    let mut vi = ValueIterator::new(actions, 1);
    let map = free_grid(3, 2);
    vi.set_map_with_occupancy_grid(&map, 60, 0.2, 30.0, 0.2, 10);

    assert_eq!(vi.cell_num_x, 3);
    assert_eq!(vi.cell_num_y, 2);
    assert_eq!(vi.cell_num_t, 60);
    assert_eq!(vi.t_resolution, 6.0);
    assert_eq!(vi.states.len(), 3 * 2 * 60);
    // 各 action の θ ごとに遷移が生成されている。
    assert_eq!(vi.actions[0].state_transitions.len(), 60);
    let total: i64 = vi.actions[0].state_transitions[0]
        .iter()
        .map(|s| s.prob as i64)
        .sum();
    assert_eq!(total, super::PROB_BASE as i64);
}

#[test]
fn sweep_orders_structure() {
    let actions = vec![Action::new("forward", 0.3, 0.0, 0)];
    let mut vi = ValueIterator::new(actions, 1);
    let map = free_grid(2, 2);
    vi.set_map_with_occupancy_grid(&map, 4, 0.2, 30.0, 0.2, 10); // 小さい cell_num_t=4
    let total = (2 * 2 * 4) as usize;
    assert_eq!(vi.sweep_orders.len(), 6);
    assert_eq!(vi.sweep_orders[0].len(), total);
    assert_eq!(vi.sweep_orders[1].len(), total);
    // [2],[3] は逆順
    let rev0: Vec<i32> = vi.sweep_orders[0].iter().rev().cloned().collect();
    assert_eq!(vi.sweep_orders[2], rev0);
    // ★[4] = [0]全体 + [1]後半 (size = total + (total - half))
    let half = total / 2;
    assert_eq!(vi.sweep_orders[4].len(), total + (total - half));
    assert_eq!(&vi.sweep_orders[4][..total], &vi.sweep_orders[0][..]);
    assert_eq!(&vi.sweep_orders[4][total..], &vi.sweep_orders[1][half..]);
    // ★[5] = [1]前半
    assert_eq!(vi.sweep_orders[5], vi.sweep_orders[1][..half].to_vec());
}

#[test]
fn sweep_orders_idempotent() {
    let actions = vec![Action::new("forward", 0.3, 0.0, 0)];
    let mut vi = ValueIterator::new(actions, 1);
    let map = free_grid(2, 2);
    vi.set_map_with_occupancy_grid(&map, 4, 0.2, 30.0, 0.2, 10);
    let len_before = vi.sweep_orders.len();
    vi.set_sweep_orders(); // 2 回目は no-op
    assert_eq!(vi.sweep_orders.len(), len_before);
}

#[test]
fn prob_sum_equals_prob_base() {
    // 任意 action・θで prob 総和 = 64^3 = 262144 = PROB_BASE。
    let list = compute_theta_transitions(0.3, 0.0, 0, 0.05, 6.0);
    let total: i64 = list.iter().map(|s| s.prob as i64).sum();
    assert_eq!(total, super::PROB_BASE as i64);
}

#[test]
fn forward_theta0_moves_in_x() {
    // 前進 fw=0.3, θ=0, res=0.05 → 主に dix≈6, diy=0, dit=0。
    let list = compute_theta_transitions(0.3, 0.0, 0, 0.05, 6.0);
    // 最頻バケット (prob 最大) を確認。
    let top = list.iter().max_by_key(|s| s.prob).unwrap();
    assert_eq!(top.diy, 0);
    assert_eq!(top.dit, 0, "θ=0 の前進は絶対 θ=0");
    assert!(top.dix >= 5 && top.dix <= 6, "dix was {}", top.dix);
}

#[test]
fn rotation_dit_is_absolute_theta() {
    // 左回転 rot=+20, θ=0, t_res=6 → to_t≈20 → dit≈3 (絶対)、dix=diy=0。
    let list = compute_theta_transitions(0.0, 20.0, 0, 0.05, 6.0);
    let top = list.iter().max_by_key(|s| s.prob).unwrap();
    assert_eq!(top.dix, 0);
    assert_eq!(top.diy, 0);
    assert_eq!(top.dit, 3, "rot+20 → 絶対 θ index 3");
}

#[test]
fn rotation_dit_absolute_at_theta30() {
    // θ=30 (index 5, t_res=6 → θ_origin=30°), 左回転 +20 → to_t≈50 → dit≈8 (絶対)。
    let list = compute_theta_transitions(0.0, 20.0, 5, 0.05, 6.0);
    let top = list.iter().max_by_key(|s| s.prob).unwrap();
    assert_eq!(top.dit, 8, "θ_origin30 + rot20 = 50° → index 8 (絶対)");
}

fn mk_state(ix: i32, iy: i32, it: i32, free: bool, total: u64, penalty: u64) -> State {
    State {
        total_cost: total,
        penalty,
        local_penalty: 0,
        ix,
        iy,
        it,
        free,
        extended: false,
        final_state: false,
        optimal_action: None,
    }
}

fn single_action(dix: i32, diy: i32, dit: i32, nt: usize) -> Action {
    let mut a = Action::new("a", 0.0, 0.0, 0);
    a.state_transitions = vec![Vec::new(); nt];
    for it in 0..nt {
        a.state_transitions[it].push(StateTransition::new(dix, diy, dit, super::PROB_BASE as i32));
    }
    a
}

#[test]
fn action_cost_deterministic_neighbor() {
    // 2x1 マップ、θ=0。dix=+1 で隣 (free, total=5*PROB_BASE, penalty=PROB_BASE)。
    // cost = (5*PB + PB)*PB >>18 = 6*PB。
    let nt = 1usize;
    let nx = 2;
    let ny = 1;
    let states = vec![
        mk_state(0, 0, 0, true, super::MAX_COST, super::PROB_BASE),
        mk_state(1, 0, 0, true, 5 * super::PROB_BASE, super::PROB_BASE),
    ];
    let a = single_action(1, 0, 0, nt);
    let s = states[0].clone();
    let c = super::action_cost_raw(&states, &a, &s, nx, ny, nt as i32);
    assert_eq!(c, 6 * super::PROB_BASE);
}

#[test]
fn action_cost_replaces_base_second_and_preserves_environment_penalties() {
    let mut states = vec![
        mk_state(0, 0, 0, true, MAX_COST, PROB_BASE),
        mk_state(1, 0, 0, true, 5 * PROB_BASE, 4 * PROB_BASE),
    ];
    states[1].local_penalty = 2 * PROB_BASE;
    for (seconds, expected) in [(0.5, 21 * PROB_BASE / 2), (2.0, 12 * PROB_BASE)] {
        let a = single_action(1, 0, 0, 1)
            .with_cost_seconds(seconds)
            .unwrap();
        assert_eq!(action_cost_raw(&states, &a, &states[0], 2, 1, 1), expected);
    }
}

#[test]
fn action_cost_out_of_map_returns_max() {
    let nt = 1usize;
    let states = vec![mk_state(0, 0, 0, true, 0, 0)];
    let a = single_action(-1, 0, 0, nt); // dix=-1 → 範囲外
    let s = states[0].clone();
    let c = super::action_cost_raw(&states, &a, &s, 1, 1, nt as i32);
    assert_eq!(c, super::MAX_COST);
}

#[test]
fn action_cost_obstacle_neighbor_returns_max() {
    let nt = 1usize;
    let states = vec![
        mk_state(0, 0, 0, true, 0, 0),
        mk_state(1, 0, 0, false, 0, 0), // not free
    ];
    let a = single_action(1, 0, 0, nt);
    let s = states[0].clone();
    let c = super::action_cost_raw(&states, &a, &s, 2, 1, nt as i32);
    assert_eq!(c, super::MAX_COST);
}

#[test]
fn action_cost_overflow_wraps() {
    // 未到達 free 隣接 (total=MAX_COST) → MAX_COST*PROB_BASE が u64 を折り返す。
    // 期待値: (MAX_COST + PROB_BASE) を PROB_BASE 倍して wrap し >>18。
    let nt = 1usize;
    let penalty = super::PROB_BASE;
    let states = vec![
        mk_state(0, 0, 0, true, super::MAX_COST, penalty),
        mk_state(1, 0, 0, true, super::MAX_COST, penalty),
    ];
    let a = single_action(1, 0, 0, nt);
    let s = states[0].clone();
    let c = super::action_cost_raw(&states, &a, &s, 2, 1, nt as i32);
    // 手計算: term = (MAX_COST + PROB_BASE) wrapping_mul PROB_BASE; result = term >> 18。
    let term = (super::MAX_COST.wrapping_add(penalty)).wrapping_mul(super::PROB_BASE);
    let expected = term >> super::PROB_BASE_BIT;
    assert_eq!(c, expected);
    // 折り返しにより MAX_COST 未満になることを確認 (固有挙動)。
    assert!(c < super::MAX_COST, "overflow wrap should yield value < MAX_COST, got {c}");
}

#[test]
fn bellman_update_rejects_actions_with_unreached_successors() {
    let mut mixed = single_action(1, 0, 0, 1);
    let half = i32::try_from(PROB_BASE / 2).unwrap();
    mixed.state_transitions[0] =
        vec![StateTransition::new(1, 0, 0, half), StateTransition::new(-1, 0, 0, half)];
    for (actions, left, expected) in [
        (vec![single_action(1, 0, 0, 1)], MAX_COST, (MAX_COST, None)),
        (vec![mixed.clone()], 4 * PROB_BASE, (MAX_COST, None)),
        (vec![mixed, single_action(-1, 0, 0, 1)], 4 * PROB_BASE, (5 * PROB_BASE, Some(1))),
    ] {
        let mut vi = ValueIterator::new(actions, 1);
        vi.cell_num_x = 3;
        vi.cell_num_y = 1;
        vi.cell_num_t = 1;
        vi.states = vec![
            mk_state(0, 0, 0, true, left, PROB_BASE),
            mk_state(1, 0, 0, true, MAX_COST, PROB_BASE),
            mk_state(2, 0, 0, true, MAX_COST, PROB_BASE),
        ];

        assert_eq!(vi.bellman_update(1), Some(expected));
        vi.value_iteration_at(1);
        assert_eq!((vi.states[1].total_cost, vi.states[1].optimal_action), expected);
    }
}

#[test]
fn bellman_update_solves_self_transitions_only_with_a_reachable_exit() {
    let half = i32::try_from(PROB_BASE / 2).unwrap();
    for (transitions, exit, expected) in [
        (
            vec![StateTransition::new(0, 0, 0, half), StateTransition::new(1, 0, 0, half)],
            0,
            (7 * PROB_BASE, Some(0)),
        ),
        (
            vec![StateTransition::new(0, 0, 0, half), StateTransition::new(1, 0, 0, half)],
            MAX_COST,
            (MAX_COST, None),
        ),
        (
            vec![StateTransition::new(0, 0, 0, half * 2)],
            0,
            (MAX_COST, None),
        ),
    ] {
        let mut action = single_action(0, 0, 0, 1).with_cost_seconds(0.5).unwrap();
        action.state_transitions[0] = transitions;
        let mut vi = ValueIterator::new(vec![action], 1);
        vi.cell_num_x = 2;
        vi.cell_num_y = 1;
        vi.cell_num_t = 1;
        vi.states = vec![
            mk_state(0, 0, 0, true, MAX_COST, 3 * PROB_BASE),
            mk_state(1, 0, 0, true, exit, 4 * PROB_BASE),
        ];
        // The extra penalties on staying and exiting are both 3s; add
        // 0.5s per action and divide by the 1/2 chance of leaving.
        vi.states[0].local_penalty = PROB_BASE;
        assert_eq!(vi.bellman_update(0), Some(expected));
        vi.value_iteration_at(0);
        assert_eq!((vi.states[0].total_cost, vi.states[0].optimal_action), expected);
        assert_eq!(vi.value_iteration_at(0), 0);
    }
}

#[test]
fn value_iteration_picks_min_and_records_action() {
    // 3x1 マップ θ=0。中央 (idx=1) から action0:dix=+1(隣 total=9), action1:dix=-1(隣 total=4)。
    let nt = 1usize;
    let nx = 3;
    let ny = 1;
    let mut states = vec![
        mk_state(0, 0, 0, true, 4 * super::PROB_BASE, super::PROB_BASE),
        mk_state(1, 0, 0, true, super::MAX_COST, super::PROB_BASE),
        mk_state(2, 0, 0, true, 9 * super::PROB_BASE, super::PROB_BASE),
    ];
    let a0 = single_action(1, 0, 0, nt); // → 右 (total=9)
    let a1 = single_action(-1, 0, 0, nt); // → 左 (total=4)
    let actions = vec![a0, a1];
    let mid = 1usize;
    let d = super::value_iteration_raw(&mut states, &actions, mid, nx, ny, nt as i32);
    // 左 (4*PB + PB)*PB >>18 = 5*PB。右 = 10*PB。min = 5*PB、action1。
    assert_eq!(states[mid].total_cost, 5 * super::PROB_BASE);
    assert_eq!(states[mid].optimal_action, Some(1));
    // delta = |5*PB - MAX_COST|
    assert_eq!(d, super::MAX_COST - 5 * super::PROB_BASE);
}

#[test]
fn value_iteration_skips_final_and_obstacle() {
    let nt = 1usize;
    let mut s_final = mk_state(0, 0, 0, true, super::MAX_COST, super::PROB_BASE);
    s_final.final_state = true;
    let mut states = vec![s_final];
    let actions: Vec<Action> = vec![single_action(1, 0, 0, nt)];
    let d = super::value_iteration_raw(&mut states, &actions, 0, 1, 1, nt as i32);
    assert_eq!(d, 0);
    assert_eq!(states[0].total_cost, super::MAX_COST); // 未更新
}

#[test]
fn set_goal_normalizes_theta() {
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    let map = free_grid(3, 3);
    vi.set_map_with_occupancy_grid(&map, 60, 0.2, 30.0, 0.2, 10);
    vi.set_goal(0.0, 0.0, -10);
    assert_eq!(vi.goal_t, 350);
    vi.set_goal(0.0, 0.0, 370);
    assert_eq!(vi.goal_t, 10);
    assert_eq!(vi.status, "calculating");
}

#[test]
fn set_state_values_pins_goal_cell() {
    // goal をグリッド角 (0.5,0.5) に置く。final_state は「セルの両角がゴール半径内」
    // を要求するため、角を共有する 4 セルの遠い角 (距離 √2*0.05≈0.0707m) を包む
    // R=0.08 を使う。margin_theta=360 で全θ許容。
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    let map = free_grid(20, 20); // res=0.05 → 範囲 1.0m
    vi.set_map_with_occupancy_grid(&map, 60, 0.2, 30.0, 0.08, 360);
    vi.set_goal(0.5, 0.5, 0); // セル角 (10,10)=(0.5,0.5)
    // (ix=10,iy=10): 左下角=ゴール(r0=0)、右上角 r1=0.005 < 0.08^2=0.0064 → final。
    let idx = vi.to_index(10, 10, 0) as usize;
    assert!(vi.states[idx].final_state);
    assert_eq!(vi.states[idx].total_cost, 0);
    // 遠方セル (0,0) は距離 ≫ R → final でない。
    let far = vi.to_index(0, 0, 0) as usize;
    assert!(!vi.states[far].final_state);
    assert_eq!(vi.states[far].total_cost, super::MAX_COST);
}

#[test]
fn a_cell_extending_past_the_goal_radius_is_not_terminal() {
    let map = OccupancyGrid { resolution: 0.20, ..free_grid(4, 4) };
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    vi.set_map_with_occupancy_grid(&map, 60, 0.0, 0.0, 0.4, 20);

    vi.set_goal(0.38, 0.02, 0);

    // The checked diagonal is inside the circle, but the northwest corner is outside it.
    let index = vi.to_index(0, 0, 0) as usize;
    assert!(!vi.states[index].final_state);
}

#[test]
fn make_value_function_map_wraps_to_i8() {
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    let map = free_grid(2, 2);
    vi.set_map_with_occupancy_grid(&map, 60, 0.2, 30.0, 0.2, 10);
    // set_goal を呼ばない → 全セル free・total_cost=MAX_COST のまま。
    // cost=MAX_COST/PROB_BASE ≫ threshold(60) かつ free → 250 → i8 にラップして -6。
    let og = vi.make_value_function_map(60, 0.0, 0.0, 0.0);
    assert_eq!(og.width, 2);
    assert_eq!(og.height, 2);
    assert!(og.data.iter().all(|&v| v == (250u8 as i8)));
    assert_eq!(250u8 as i8, -6);
}

#[test]
fn status_transitions() {
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    assert_eq!(vi.status, "init");
    vi.set_calculated();
    assert!(vi.is_calculated());
    vi.set_cancel();
    assert!(vi.end_of_trial());
    vi.set_calculated(); // canceled からは変えない
    assert_eq!(vi.status, "canceled");
}

#[test]
fn policy_writer_marks_unset_as_minus_one() {
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    let map = free_grid(2, 2);
    vi.set_map_with_occupancy_grid(&map, 60, 0.2, 30.0, 0.2, 10);
    vi.set_goal(0.0, 0.0, 0);
    let pol = vi.policy_writer();
    assert_eq!(pol.layers.len(), 60);
    // 未計算なので全 -1。
    assert!(pol.layers[0].iter().all(|&v| v == -1.0));
}

#[test]
fn value_function_writer_truncates_substep() {
    // ★本家 valueFunctionWriter は total_cost_/prob_base_ の整数除算で小数を切り捨てる。
    // total_cost = 1.5 step (PROB_BASE + PROB_BASE/2) → 報告値は floor = 1.0。
    let mut vi = ValueIterator::new(vec![Action::new("f", 0.3, 0.0, 0)], 1);
    let map = free_grid(2, 2);
    vi.set_map_with_occupancy_grid(&map, 4, 0.2, 30.0, 0.2, 10);
    let idx = vi.to_index(0, 0, 0) as usize;
    vi.states[idx].total_cost = super::PROB_BASE + super::PROB_BASE / 2; // 1.5 step
    let gl = vi.value_function_writer();
    // layer[theta=0] の (iy=0,ix=0) = floor(1.5) = 1.0 (浮動小数除算なら 1.5 になる)。
    assert_eq!(gl.layers[0][0], 1.0);
}

/// 津田沼の行動集合 (前進 0.4/0.8 m、据え切り 45°)。0.2 m/セルで 1 手が 2〜4 セル飛ぶ。
fn tsudanuma_actions() -> Vec<Action> {
    let fw = [0.8, -0.4, 0.0, 0.4, 0.8, 0.0, 0.4, 0.8];
    let rot = [0.0, 0.0, -45.0, -45.0, -20.0, 45.0, 45.0, 20.0];
    (0..8).map(|i| Action::new(&format!("a{i}"), fw[i], rot[i], i as i32)).collect()
}

/// 半径 0.25 m (≈1 セル) のゴール圏にはどの行動の行き先も収まらず、値が外へ広がらない。
/// 1.0 m なら広がる。2026-11-25 の津田沼で初回ソルブが空の場のまま止まった設定。
#[test]
fn a_goal_region_smaller_than_one_step_does_not_spread() {
    assert!(!goal_region_spreads(&tsudanuma_actions(), 0.2, 60, 0.25, 20));
    assert!(goal_region_spreads(&tsudanuma_actions(), 0.2, 60, 1.0, 20));
}

/// 小さいゴール圏は有限手数を保証できないが、確率的 Bellman 解には有限コストが存在する。
#[test]
fn the_spread_check_is_conservative_about_stochastic_cycles() {
    use crate::solvers::{solve, U64Solver};
    let n = 41;
    let grid = OccupancyGrid {
        width: n,
        height: n,
        resolution: 0.2,
        origin_x: 0.0,
        origin_y: 0.0,
        origin_quat: Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
        data: vec![0; (n * n) as usize],
    };
    for (radius, certified) in [(0.25, false), (1.0, true)] {
        let run = |solver| {
            let mut vi = ValueIterator::new(tsudanuma_actions(), 1);
            vi.set_map_with_occupancy_grid(&grid, 60, 0.0, 0.0, radius, 20);
            vi.set_goal(4.15, 4.15, 0); // セル (20, 20) の中
            assert!(solve(&mut vi, solver, 100_000).converged);
            vi.states
                .iter()
                .filter(|s| (s.ix - 20).abs().max((s.iy - 20).abs()) >= 12)
                .map(|s| s.total_cost)
                .min()
                .unwrap()
        };
        assert_eq!(
            goal_region_spreads(&tsudanuma_actions(), 0.2, 60, radius, 20),
            certified
        );
        let expected = run(U64Solver::Reference);
        assert!(
            expected < MAX_COST,
            "both radii admit stochastic paths to the goal"
        );
        assert_eq!(run(U64Solver::Frontier2DSparse), expected, "{radius}");
    }
}
