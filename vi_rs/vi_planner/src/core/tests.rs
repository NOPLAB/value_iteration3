use super::compact::{transition_reach, PenaltyOverlay};
use super::*;
use std::sync::atomic::AtomicBool;
// compact 側だけが使う型は core::compact へ移したので、テストからは直接入れる。
use vi_lib::msg::Quaternion;
use vi_lib::{LocalShape, LocalShapeConfig};
use vi_lib::params::{MAX_COST, PROB_BASE_BIT};
use vi_lib::solvers::frontier2d_sparse_compact::{CompactSink, RamSink};

mod map_extension;
mod terminal_contract;

const RES: f64 = 0.05;

fn actions() -> Vec<Action> {
    vec![
        Action::new("forward", 0.3, 0.0, 0),
        Action::new("back", -0.2, 0.0, 1),
        Action::new("right", 0.0, -20.0, 2),
        Action::new("rightfw", 0.2, -20.0, 3),
        Action::new("left", 0.0, 20.0, 4),
        Action::new("leftfw", 0.2, 20.0, 5),
    ]
}

fn build(size: i32) -> BuildParams {
    BuildParams {
        static_costmap: None,
        grid: OccupancyGrid {
            width: size,
            height: size,
            resolution: RES,
            origin_x: 0.0,
            origin_y: 0.0,
            origin_quat: Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
            data: vec![0i8; (size * size) as usize],
        },
        actions: actions(),
        theta_cell_num: 60,
        map_penalty_radius: 0.1,
        map_penalty: 30.0,
        goal_margin_radius: 0.2,
        goal_plan_radius: None,
        goal_margin_theta: 180.0,
        local_xy_range: 1.0,
        local_shape: LocalShapeConfig { range_m: 1.0, ..Default::default() },
        patch_slack_cells: 2,
        repair_interior_cells: 16,
    }
}

fn cfg() -> PlanConfig {
    PlanConfig {
        scan_penalty_radius: 0.1,
        scan_penalty: 10_000,
        scan_collision_radius: 0.2,
        map_extension: false,
        solver: U64Solver::Frontier2DSparse,
        max_solve_iter: 100_000,
        solve_chunk: 16,
        max_rollout_steps: 10_000,
        start_tolerance_cells: 10,
        path_spacing: RES,
        action_tolerance_cells: 4,
        follow_controller: FollowKind::Greedy,
        sigma_margin_gain: 0.0,
        map_clear_from_scan: false,
        dwa_tick_s: 0.1,
        dwa_horizon_s: 1.0,
        dwa_n_v: 7,
        dwa_n_w: 11,
        dwa_lethal_penalty: 0.0,
        mppi_samples: 256,
        mppi_lambda: 1.0,
        mppi_sigma_v: 0.0,
        mppi_sigma_w_deg: 0.0,
        compact_sink_dir: None,
        compact_sink_gen: None,
        vi_threads: 1,
        prefetch_poll_ms: 50,
        global_sweep: true,
        early_start: false,
    }
}

/// アウトオブコア経路 (states を作らない) の設定。
fn cfg_compact() -> PlanConfig {
    PlanConfig { solver: U64Solver::Frontier2DSparseCompact { band: 0 }, ..cfg() }
}

fn pose(x: f64, y: f64, yaw: f64) -> PoseView {
    PoseView { x, y, yaw_rad: yaw }
}

#[test]
fn compact_rollout_and_follow_switch_to_slower_actions_near_the_goal() {
    let mut b = build(60);
    b.actions[0] = Action::new("fast forward", 0.4, 0.0, 0).with_goal_exclusion(1.0);
    b.actions.push(Action::new("slow forward", 0.2, 0.0, 6));
    let cfg = PlanConfig { path_spacing: 0.0, ..cfg_compact() };
    let mut core = PlannerCore::new(b, cfg);
    let start = pose(0.725, 1.525, 0.0);
    let near = pose(1.925, 1.525, 0.0);
    let goal = pose(2.525, 1.525, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("solve");

    let rollout = core.rollout(start);
    assert!(rollout.reached_goal(), "{:?}", rollout.status);
    assert!(rollout.poses.windows(2).any(|p| (p[1].x - p[0].x).hypot(p[1].y - p[0].y) > 0.3));
    for p in rollout.poses.windows(2).take(rollout.poses.len() - 2) {
        if (goal.x - p[0].x).hypot(goal.y - p[0].y) < 0.96 {
            assert!((p[1].x - p[0].x).hypot(p[1].y - p[0].y) < 0.21);
        }
    }

    core.set_window(start);
    assert!(matches!(core.decide_tick(start), Decision::Action { id: Some(0), .. }));
    core.set_window(near);
    assert!(matches!(
        core.decide_tick(near),
        Decision::Action { fw, .. } if fw.abs() <= 0.2
    ));
}

#[test]
fn compact_rollout_and_follow_use_disjoint_goal_action_sets() {
    let mut b = build(60);
    b.actions[0] = Action::new("outside forward", 0.4, 0.0, 0);
    b.actions = b.actions.into_iter().map(|a| a.with_goal_exclusion(1.0)).collect();
    b.actions.extend([
        Action::new("inside forward", 0.2, 0.0, 6).with_goal_inclusion(1.0),
        Action::new("inside back", -0.2, 0.0, 7).with_goal_inclusion(1.0),
        Action::new("inside right", 0.0, -20.0, 8).with_goal_inclusion(1.0),
        Action::new("inside left", 0.0, 20.0, 9).with_goal_inclusion(1.0),
    ]);
    let cfg = PlanConfig { path_spacing: 0.0, ..cfg_compact() };
    let mut core = PlannerCore::new(b, cfg);
    let start = pose(0.725, 1.525, 0.0);
    let near = pose(1.925, 1.525, 0.0);
    let goal = pose(2.525, 1.525, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("solve");

    let rollout = core.rollout(start);
    assert!(rollout.reached_goal(), "{:?}", rollout.status);
    let steps: Vec<_> = rollout.poses.windows(2).map(|p| p[1].x - p[0].x).collect();
    assert!(steps.iter().any(|step| *step > 0.39));
    assert!(steps.iter().rev().skip(1).take(2).all(|step| step.abs() <= 0.201));

    core.set_window(start);
    let outside = core.decide_tick(start);
    assert!(matches!(outside, Decision::Action { id: Some(0..=5), .. }), "{outside:?}");
    core.set_window(near);
    let inside = core.decide_tick(near);
    assert!(matches!(inside, Decision::Action { id: Some(6..=9), .. }), "{inside:?}");
}

fn looping_plan(blocked: bool) -> (PlannerCore, PoseView, PoseView) {
    let mut b = build(12);
    b.grid.resolution = 0.3;
    b.theta_cell_num = 12;
    b.map_penalty = 10_000.0;
    b.actions = vec![
        Action::new("right arc", 0.3, -60.0, 0),
        Action::new("left turn", 0.0, 60.0, 1),
        Action::new("reverse", -0.3, 0.0, 2),
        Action::new("forward", 0.9, 0.0, 3),
    ];
    let start = pose(1.72, 2.05, 0.0);
    let goal = pose(2.62, 2.05, 0.0);
    let mut field = ValueIteratorLocal::new(b.actions.clone(), 1);
    field.base.set_map_with_occupancy_grid(&b.grid, b.theta_cell_num, 0.0, 0.0, 0.0, 0);
    field.base.set_goal(goal.x, goal.y, 0);
    for (x, heading, action) in [(5, 0, Some(0)), (6, 10, Some(1)), (6, 0, Some(2)), (8, 0, None)] {
        let i = field.base.to_index(x, 6, heading) as usize;
        let state = &mut field.base.states[i];
        state.optimal_action = action;
        state.final_state = action.is_none();
        state.total_cost = if state.final_state { 0 } else { 10 << PROB_BASE_BIT };
    }
    if blocked {
        // The only forward exit has free endpoints but crosses this occupied column.
        for row in b.grid.data.chunks_exact_mut(12) {
            row[7] = 100;
        }
    }
    let mut core = PlannerCore::new(b, cfg());
    core.cached = Some(CachedGoal {
        goal_x: goal.x,
        goal_y: goal.y,
        goal_t_deg: 0,
        goal_yaw_rad: 0.0,
        field: Field::Dense(Box::new(field)),
        partial: false,
    });
    (core, start, goal)
}

#[test]
fn plan_reaches_goal_when_the_greedy_actions_return_to_the_same_pose() {
    let (mut core, start, goal) = looping_plan(false);
    let (path, _) = core.plan(start, goal, &AtomicBool::new(false)).expect("escape via forward");
    assert_eq!(path.first().map(|p| (p.x, p.y)), Some((start.x, start.y)));
    assert_eq!(path.last().map(|p| (p.x, p.y)), Some((goal.x, goal.y)));
}

#[test]
fn plan_does_not_escape_by_jumping_a_wall_between_free_endpoints() {
    let (mut core, start, goal) = looping_plan(true);
    assert!(matches!(
        core.plan(start, goal, &AtomicBool::new(false)),
        Err(PlanError::Rollout(RolloutStatus::LoopDetected)),
    ));
}

fn grazing_rollout(wall_after_first_action: bool) -> (PlannerCore, PoseView, PoseView) {
    let mut b = build(12);
    b.grid.resolution = 0.3;
    let wall_column = if wall_after_first_action { 8 } else { 6 };
    b.grid.data[5 * 12 + wall_column] = 100;
    b.goal_plan_radius = Some(0.625);
    b.goal_margin_radius = 0.3;
    b.theta_cell_num = 12;
    b.actions = vec![
        Action::new("long forward", 1.2, 0.0, 0),
        Action::new("short forward", 0.6, 0.0, 1),
        Action::new("left turn", 0.0, 90.0, 2),
        Action::new("right turn", 0.0, -90.0, 3),
    ];
    let start = pose(1.45, 2.05, 0.0);
    let goal = pose(3.25, 2.05, 0.0);
    let mut field = ValueIteratorLocal::new(b.actions.clone(), 1);
    field.base.set_map_with_occupancy_grid(&b.grid, b.theta_cell_num, 0.0, 0.0, 0.0, 0);
    field.base.set_goal(goal.x, goal.y, 0);
    for (x, y, t) in [
        (4, 6, 0),
        (6, 6, 0),
        (8, 6, 0),
        (4, 6, 3),
        (4, 8, 3),
        (4, 8, 0),
        (8, 8, 0),
        (10, 8, 0),
        (10, 8, 9),
        (10, 6, 9),
    ] {
        let i = usize::try_from(field.base.to_index(x, y, t)).expect("fixture cell");
        field.base.states[i].total_cost = 10 << PROB_BASE_BIT;
    }
    for (x, action) in [(4, usize::from(wall_after_first_action)), (6, 0), (8, 1)] {
        let i = usize::try_from(field.base.to_index(x, 6, 0)).expect("policy cell");
        field.base.states[i].optimal_action = Some(action);
    }
    let terminal = usize::try_from(field.base.to_index(10, 6, 0)).expect("goal cell");
    field.base.states[terminal].total_cost = 0;
    field.base.states[terminal].final_state = true;
    let mut core = PlannerCore::new(b, PlanConfig { scan_collision_radius: 0.3, ..cfg() });
    core.cached = Some(CachedGoal {
        goal_x: goal.x,
        goal_y: goal.y,
        goal_t_deg: 0,
        goal_yaw_rad: 0.0,
        field: Field::Dense(Box::new(field)),
        partial: false,
    });
    (core, start, goal)
}

#[test]
fn split_goal_plan_reroutes_a_successful_rollout_that_grazes_a_wall() {
    let (mut core, start, goal) = grazing_rollout(false);
    let (path, _) = core.plan(start, goal, &AtomicBool::new(false)).expect("a clear detour exists");

    assert!(path.iter().any(|p| p.y > 2.5), "plan took the direct line 0.25 m from the wall");
    let last = path.last().expect("nonempty plan");
    assert!((last.x - goal.x).hypot(last.y - goal.y) <= 0.3);
}

#[test]
fn split_goal_plan_reconsiders_the_prefix_when_the_detour_must_start_earlier() {
    let (mut core, start, goal) = grazing_rollout(true);

    let (path, _) = core.plan(start, goal, &AtomicBool::new(false)).expect("a clear detour exists");

    assert!(
        path.iter().any(|p| p.x < 1.5 && p.y > 2.5),
        "the safe route must turn before reaching the wall"
    );
}

#[test]
fn split_goal_plan_recovers_when_the_policy_runs_out_of_actions() {
    let (mut core, start, goal) = grazing_rollout(false);
    let Some(CachedGoal { field: Field::Dense(field), .. }) = core.cached.as_mut() else {
        panic!("the fixture supplies a dense policy");
    };
    let missing = usize::try_from(field.base.to_index(8, 6, 0)).expect("policy cell");
    field.base.states[missing].optimal_action = None;

    let (path, _) = core.plan(start, goal, &AtomicBool::new(false)).expect("a safe branch exists");

    let last = path.last().expect("nonempty plan");
    assert!((last.x - goal.x).hypot(last.y - goal.y) <= 0.3);
    assert!(path.iter().any(|p| p.y > 2.5), "plan must use the clear alternate branch");
}

#[test]
fn split_goal_follow_turns_away_when_a_forward_action_grazes_a_wall_without_scan_hits() {
    let (mut core, start, _) = grazing_rollout(false);
    core.set_window(start);

    let action = core.decide_tick(start);

    assert!(
        matches!(action, Decision::Action { id: Some(2), .. }),
        "expected an in-place turn away from the wall, got {action:?}"
    );
}

#[test]
fn split_goal_greedy_turns_toward_a_reachable_forward_exit() {
    let (mut core, start, _) = grazing_rollout(false);
    let Some(CachedGoal { field: Field::Dense(field), .. }) = core.cached.as_mut() else {
        panic!("the fixture supplies a dense policy");
    };
    let start_cell = usize::try_from(field.base.to_index(4, 6, 0)).expect("start cell");
    let exit_cell = usize::try_from(field.base.to_index(4, 8, 3)).expect("north exit");
    field.base.states[start_cell].optimal_action = Some(3);
    field.base.states[exit_cell].total_cost = 3 << PROB_BASE_BIT;
    core.set_window(start);

    let action = core.decide_tick(start);

    assert!(
        matches!(action, Decision::Action { fw: 0.0, rot_deg, .. } if rot_deg > 0.0),
        "turn toward the north exit, not the wall: {action:?}"
    );
}

#[test]
fn stalled_turn_recovery_can_take_a_checked_uphill_exit() {
    let (mut core, start, _) = grazing_rollout(false);
    let Some(CachedGoal { field: Field::Dense(field), .. }) = core.cached.as_mut() else {
        panic!("the fixture supplies a dense policy");
    };
    let start_cell = field.base.to_index(4, 6, 0) as usize;
    field.base.states[start_cell].total_cost = 1;
    core.set_window(start);

    let vi = &core.local().expect("local policy is present").base;
    assert_eq!(core.forward_escape(vi, start, false), None);
    assert!(matches!(
        core.forward_escape(vi, start, true),
        Some((Decision::Action { fw: 0.0, rot_deg: 90.0, .. }, true))
    ));
}

#[test]
fn split_goal_greedy_uses_a_clear_forward_exit_instead_of_turning_in_place() {
    let (mut core, start, _) = grazing_rollout(false);
    core.build.grid.data[5 * 12 + 6] = 0;
    let Some(CachedGoal { field: Field::Dense(field), .. }) = core.cached.as_mut() else {
        panic!("the fixture supplies a dense policy");
    };
    let start_cell = usize::try_from(field.base.to_index(4, 6, 0)).expect("start cell");
    let exit_cell = usize::try_from(field.base.to_index(8, 6, 0)).expect("forward exit");
    field.base.states[start_cell].optimal_action = Some(3);
    field.base.states[exit_cell].total_cost = 3 << PROB_BASE_BIT;
    core.set_window(start);

    let action = core.decide_tick(start);

    assert!(
        matches!(action, Decision::Action { fw, .. } if fw > 0.0),
        "prefer the clear forward exit over turning in place: {action:?}"
    );
}

#[test]
fn split_goal_greedy_looks_ahead_when_blocked_forward_falls_back_to_a_turn() {
    let (mut core, start, _) = grazing_rollout(false);
    let Some(CachedGoal { field: Field::Dense(field), .. }) = core.cached.as_mut() else {
        panic!("the fixture supplies a dense policy");
    };
    let turn_cell = usize::try_from(field.base.to_index(4, 6, 9)).expect("south turn");
    let exit_cell = usize::try_from(field.base.to_index(4, 4, 9)).expect("south exit");
    field.base.states[turn_cell].total_cost = 20 << PROB_BASE_BIT;
    field.base.states[exit_cell].total_cost = 3 << PROB_BASE_BIT;
    core.set_window(start);

    let action = core.decide_tick(start);

    assert!(
        matches!(action, Decision::Action { id: Some(3), .. }),
        "turn toward the safe forward exit after rejecting the blocked action: {action:?}"
    );
}

#[test]
fn circular_footprint_uses_euclidean_clearance_at_an_occupied_cell_corner() {
    let mut b = build(12);
    b.grid.resolution = 0.3;
    b.grid.data[4 * 12 + 4] = 100;
    let from = PathPose { x: 0.92, y: 0.96, yaw: 0.0 };

    for (end_x, expected_clear) in [(0.97, true), (1.05, false)] {
        let to = PathPose { x: end_x, ..from };
        assert_eq!(
            super::rollout_recovery::map_segment_free(&b.grid, from, to, 0.3),
            expected_clear,
            "the blocked square starts at (1.2, 1.2); segment ends at ({end_x}, 0.96)"
        );
    }
}

#[test]
fn plan_recovery_checks_unprocessed_scan_at_its_observation_pose() {
    let (mut core, start, goal) = looping_plan(false);
    let cancel = AtomicBool::new(false);
    let scan = LaserScan { ranges: vec![1.0], ..LaserScan::default() };
    let observed_at = pose(2.32, 1.05, std::f64::consts::FRAC_PI_2);
    let result = core.plan_with_recovery_scan(start, goal, PlanEndpoint::ArrivalRegion, &cancel, &mut |_| {}, || {
        Some((scan, observed_at))
    });
    assert!(matches!(result, Err(PlanError::Rollout(RolloutStatus::LoopDetected))));
    assert!(core.plan(start, goal, &cancel).is_ok(), "the plan-only scan must not modify the core");
}

#[test]
fn cancelled_loop_recovery_does_not_publish_a_path() {
    let (mut core, start, goal) = looping_plan(false);
    assert!(matches!(
        core.plan(start, goal, &AtomicBool::new(true)),
        Err(PlanError::Cancelled),
    ));
}

#[test]
fn compact_goal_with_no_goal_states_is_rejected_without_caching() {
    let mut b = build(40);
    for row in b.grid.data.chunks_exact_mut(40).skip(16).take(9) {
        row[16..25].fill(100);
    }
    let goal = pose(1.025, 1.025, 0.0);
    let mut core = PlannerCore::new(b, cfg_compact());

    let result = core.prepare_goal(goal, &AtomicBool::new(false));

    assert!(
        matches!(result, Err(PlanError::NoGoalStates)),
        "an empty value field cannot be used for following: {result:?}"
    );
    assert!(!core.is_cached_goal(goal));
}

#[test]
fn compact_goal_with_only_goal_states_can_finish_in_place() {
    let mut b = build(40);
    b.grid.data.fill(100);
    b.grid.data[20 * 40 + 20] = 0;
    let goal = pose(1.025, 1.025, 0.0);
    let mut core = PlannerCore::new(b, cfg_compact());

    assert!(core.plan(goal, goal, &AtomicBool::new(false)).is_ok());
}

#[test]
fn compact_follow_does_not_report_arrival_from_an_occupied_cell_outside_goal_circle() {
    let mut b = build(12);
    b.grid.resolution = 0.3;
    b.grid.data.fill(100);
    b.grid.data[6 * 12 + 6] = 0;
    b.goal_margin_radius = 0.3;
    let mut core = PlannerCore::new(b, cfg_compact());
    let goal = pose(1.95, 1.95, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("goal cell has a seed");
    let outside = pose(1.62, 1.95, 0.0);
    core.set_window(outside);

    assert_eq!(core.decide_tick(outside), Decision::NoAction);
}

#[test]
fn compact_plans_to_a_grid_corner_with_a_one_cell_arrival_radius() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.6);
    let start = pose(1.35, 2.38, 0.0);
    let goal = pose(2.4, 2.4, 0.0);
    let mut core = PlannerCore::new(b, cfg_compact());

    let (path, _) = core.plan(start, goal, &AtomicBool::new(false)).expect("plan to goal");

    let last = path.last().expect("nonempty path");
    assert!((last.x - goal.x).hypot(last.y - goal.y) <= 0.3, "{last:?}");
}

#[test]
fn compact_plan_does_not_append_a_goal_inside_an_occupied_cell() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.grid.data[8 * 16 + 8] = 100;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.6);
    let start = pose(2.12, 2.44, 0.0);
    let goal = pose(2.45, 2.45, 0.0);
    let mut core = PlannerCore::new(b, cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(goal, &cancel).expect("free planning seeds around the obstacle");

    if let Ok((path, _)) = core.plan(start, goal, &cancel) {
        assert!(
            path.iter().all(|p| p.x < 2.4 || p.x >= 2.7 || p.y < 2.4 || p.y >= 2.7),
            "the path enters the occupied goal cell"
        );
    }
}

#[test]
fn compact_follow_does_not_confuse_a_planning_seed_with_arrival() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.6);
    let mut core = PlannerCore::new(b, cfg_compact());
    let goal = pose(2.45, 2.45, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("plan seeds must exist");
    let outside = pose(2.11, 2.44, 0.0);
    core.set_window(outside);

    assert_ne!(core.decide_tick(outside), Decision::Goal);
}

#[test]
fn compact_follow_uses_a_near_action_to_cross_the_actual_arrival_boundary() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.6);
    b.actions[0] = Action::new("cruise", 0.8, 0.0, 0).with_goal_exclusion(5.0);
    b.actions.push(Action::new("approach", 0.25, 0.0, 6).with_goal_inclusion(5.0));
    let mut core = PlannerCore::new(b, cfg_compact());
    let goal = pose(2.45, 2.45, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("plan seeds must exist");
    let outside = pose(2.11, 2.44, 0.0);
    core.set_window(outside);

    match core.decide_tick(outside) {
        Decision::Action { id: Some(6), fw, rot_deg } => {
            let (x, y, yaw) = vi_lib::ctrl::unicycle_step(
                outside.x, outside.y, outside.yaw_rad, fw, rot_deg.to_radians(), 0.2,
            );
            let inside = pose(x, y, yaw);
            core.set_window(inside);
            assert_eq!(core.decide_tick(inside), Decision::Goal);
        }
        other => panic!("expected the configured approach action, got {other:?}"),
    }
}

#[test]
fn compact_terminal_approach_stops_for_a_scan_hit_inside_the_swept_footprint() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.6);
    // Keep reverse and turning actions so the compact solve can converge. A
    // forward-only field tests solver convergence instead of this scan check.
    b.actions[0] = Action::new("cruise", 0.8, 0.0, 0).with_goal_exclusion(5.0);
    b.actions.push(Action::new("approach", 0.25, 0.0, 6).with_goal_inclusion(5.0));
    let mut core = PlannerCore::new(b, cfg_compact());
    let goal = pose(2.45, 2.45, 0.0);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("plan seeds must exist");
    let outside = pose(2.11, 2.44, 0.0);
    core.set_window(outside);
    assert!(matches!(core.decide(outside), Decision::Action { id: Some(6), .. }));

    core.observe_scan(&LaserScan { ranges: vec![0.31], ..LaserScan::default() }, outside);

    assert!(!core.scan_collision.overlaps(outside, core.cfg.scan_collision_radius));
    assert_eq!(core.decide_tick(outside), Decision::NoAction);
}

#[test]
fn compact_terminal_approach_enters_the_circle_before_finishing_the_heading() {
    let mut b = build(16);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.3;
    b.goal_plan_radius = Some(0.625);
    b.goal_margin_theta = 20.0;
    b.actions = vec![
        Action::new("approach", 0.25, 0.0, 0).with_goal_inclusion(5.0),
        Action::new("right", 0.0, -30.0, 1).with_goal_inclusion(5.0),
        Action::new("left", 0.0, 30.0, 2).with_goal_inclusion(5.0),
    ];
    let mut core = PlannerCore::new(b, cfg_compact());
    let goal = pose(2.336, 2.517, (-177.0_f64).to_radians());
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("plan seeds must exist");
    let mut robot = pose(2.52988, 2.26337, 126.404_f64.to_radians());
    for _ in 0..40 {
        core.set_window(robot);
        match core.decide_tick(robot) {
            Decision::Goal => {
                assert!((goal.x - robot.x).hypot(goal.y - robot.y) <= 0.3);
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                let (x, y, yaw) = vi_lib::ctrl::unicycle_step(
                    robot.x, robot.y, robot.yaw_rad, fw, rot_deg.to_radians(), 0.1,
                );
                robot = pose(x, y, yaw);
            }
            Decision::NoAction => panic!("approach stopped at {robot:?}"),
        }
    }
    panic!("approach did not finish at {robot:?}");
}

#[test]
fn compact_terminal_approach_turns_before_leaving_a_tangent_arrival_circle() {
    let mut b = build(20);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.4;
    b.goal_plan_radius = Some(1.05);
    b.goal_margin_theta = 20.0;
    b.actions = [
        (0.8, 0.0), (0.8, -12.0), (0.8, 12.0), (0.0, -30.0), (0.0, 30.0),
        (-0.25, 0.0), (0.25, 0.0), (0.25, -30.0), (0.25, 30.0), (0.35, 0.0),
    ]
    .into_iter()
    .enumerate()
    .map(|(id, (fw, rot))| Action::new("approach", fw, rot, id as i32).with_goal_inclusion(5.0))
    .collect();
    let mut cfg = cfg_compact();
    cfg.scan_collision_radius = 0.3;
    cfg.dwa_tick_s = 0.05;
    let mut core = PlannerCore::new(b, cfg);
    // Translate the WP6 stop and goal together by whole 0.30 m grid cells.
    let goal = pose(2.4883, 2.6943, (-40.0_f64).to_radians());
    let mut robot = pose(goal.x + 0.323185895, goal.y - 0.265460348, -5.712440262);
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("plan seeds must exist");
    for _ in 0..160 {
        core.set_window(robot);
        match core.decide_tick(robot) {
            Decision::Goal => {
                assert!((goal.x - robot.x).hypot(goal.y - robot.y) <= 0.4);
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                let (x, y, yaw) = vi_lib::ctrl::unicycle_step(
                    robot.x, robot.y, robot.yaw_rad, fw, rot_deg.to_radians(), 0.05,
                );
                robot = pose(x, y, yaw);
            }
            Decision::NoAction => panic!("terminal approach stopped at {robot:?}"),
        }
    }
    panic!("terminal approach did not settle at {robot:?}");
}

#[test]
fn try_lock_until_waits_out_a_short_hold_but_not_past_the_deadline() {
    let m = Arc::new(Mutex::new(0));
    let held = lock(&m);
    assert!(try_lock_until(&m, Instant::now()).is_none());
    let waiter = {
        let m = Arc::clone(&m);
        std::thread::spawn(move || {
            try_lock_until(&m, Instant::now() + Duration::from_secs(10)).is_some()
        })
    };
    drop(held);
    assert!(waiter.join().unwrap(), "a released lock is taken before the deadline");
}

#[test]
fn greedy_finishes_a_one_second_action_unless_it_becomes_unsafe() {
    let goal = pose(3.525, 2.025, 0.0);
    let start = pose(1.025, 2.025, 0.0);
    let away = pose(1.025, 2.025, std::f64::consts::PI);
    let solved = || {
        let mut core = PlannerCore::new(build(80), cfg());
        core.prepare_goal(goal, &AtomicBool::new(false)).expect("solve");
        core.set_window(start);
        core
    };
    let turn = solved().decide(away);
    let core = solved();
    let forward = core.decide_tick(start);
    assert!(matches!(forward, Decision::Action { fw, .. } if fw > 0.0));
    assert_ne!(turn, forward, "the fixture needs a different policy after turning");
    // Ten ticks of 0.1 s make up the one second the action models.
    for _ in 1..10 {
        assert_eq!(core.decide_tick(away), forward, "a running action is finished");
    }
    assert_eq!(core.decide_tick(away), turn, "the next action starts after one second");

    let Decision::Action { id: Some(forward_id), .. } = forward else {
        panic!("the greedy action must have an id");
    };
    *lock(&core.running_action) = Some((forward_id, 1, true));
    assert_eq!(core.decide_tick_with_turn_recovery(away, false, true), (forward, true));
    assert_eq!(core.decide_tick_with_turn_recovery(away, false, false), (turn, false));

    let mut core = solved();
    assert_eq!(core.decide_tick(start), forward);
    core.cfg.scan_penalty = 0;
    // Inside the 0.3 m step plus the 0.2 m collision radius.
    core.observe_scan(&LaserScan { ranges: vec![0.45], ..LaserScan::default() }, start);
    assert_ne!(core.decide_tick(start), forward, "a blocked action is abandoned at once");
}

#[test]
fn path_guide_leaves_a_straight_leg_to_the_policy() {
    let mut b = build(120);
    b.goal_plan_radius = Some(0.6);
    let start = pose(1.025, 2.025, 0.0);
    let goal = pose(5.025, 2.025, 0.0);
    let mut core = PlannerCore::new(b, cfg());
    let (path, _) = core
        .plan(start, goal, &AtomicBool::new(false))
        .expect("a straight plan in the open");
    core.set_window(start);

    assert_eq!(PathGuide::new(path).decide(&core, start), None);
}

#[test]
fn path_guide_rechecks_scan_before_forward_motion() {
    let mut b = build(120);
    b.goal_plan_radius = Some(0.6);
    let goal = pose(5.025, 2.025, 0.0);
    let start = pose(1.025, 2.025, 0.0);
    let mut core = PlannerCore::new(b, cfg());
    core.prepare_goal(goal, &AtomicBool::new(false)).expect("a reachable goal");
    core.set_window(start);
    let path = [
        (1.025, 2.025), (3.025, 2.025), (4.025, 2.025), (4.025, 3.025),
        (3.025, 3.025), (2.025, 3.025),
    ]
    .into_iter()
    .map(|(x, y)| PathPose { x, y, yaw: 0.0 })
    .collect();
    let mut guide = PathGuide::new(path);
    assert!(matches!(guide.decide(&core, start), Some(Decision::Action { fw, .. }) if fw > 0.0));

    core.observe_scan(&LaserScan { ranges: vec![0.25], ..LaserScan::default() }, start);
    assert!(!matches!(guide.decide(&core, start), Some(Decision::Action { fw, .. }) if fw > 0.0));
}

#[test]
fn greedy_rejects_forward_motion_through_a_near_scan_hit() {
    let mut build = build(80);
    build.actions = vec![
        Action::new("forward", 0.5, 0.0, 0),
        Action::new("back", -0.2, 0.0, 1),
        Action::new("right", 0.0, -30.0, 2),
        Action::new("rightfw", 0.5, -30.0, 3),
        Action::new("left", 0.0, 30.0, 4),
        Action::new("leftfw", 0.5, 30.0, 5),
    ];
    let mut core = PlannerCore::new(build, PlanConfig { scan_penalty_radius: 0.4, ..cfg_compact() });
    let robot = pose(1.025, 2.025, 0.0);
    core.prepare_goal(pose(3.525, 2.025, 0.0), &AtomicBool::new(false)).unwrap();
    core.set_window(robot);
    assert_eq!(core.decide(robot), Decision::Action { id: Some(0), fw: 0.5, rot_deg: 0.0 });

    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.05] };
    core.observe_scan(&scan, robot);
    core.refine_passes(20);

    let decision = core.decide(robot);
    assert!(matches!(decision, Decision::Action { fw, .. } if fw <= 0.0), "{decision:?}");
}

/// この統合の本題: 広域 (plan) と狭域 (decide) が **1 回の solve** を
/// 共有すること。旧構成 (vi_global_planner + vi_local_planner) では
/// 同じゴールに対して別プロセスで 2 回解いていた。
#[test]
fn plan_and_follow_share_a_single_solve() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);

    // 広域計画が最初の (そして唯一の) solve を走らせる。
    let (path, s1) = core.plan(pose(0.6, 0.6, 0.0), goal, &cancel).expect("plan");
    assert!(s1.solved_now && s1.iters > 0);
    assert!(path.len() > 2);

    // BT が同じゴールで FollowPath を送ってきた相当: solve は走らない。
    let s2 = core.prepare_goal(goal, &cancel).expect("prepare for follow");
    assert!(!s2.solved_now && s2.iters == 0, "follow must reuse the planner's solve");

    // その価値関数のまま追従判断が下せる。
    let robot = pose(0.6, 0.6, 0.0);
    core.set_window(robot);
    assert!(matches!(core.decide(robot), Decision::Action { .. }));

    // 1Hz リプラン相当も solve なし (ロールアウトのみ)。
    let (_, s3) = core.plan(pose(0.8, 0.9, 0.3), goal, &cancel).expect("replan");
    assert!(!s3.solved_now && s3.iters == 0);
}

/// decide → 行動適用 (並進→回転、no_noise_state_transition と同じ) を
/// 繰り返してゴール圏へ到達できること = 制御ループの中核が閉じていること。
#[test]
fn follows_policy_to_goal_on_empty_map() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);
    let stats = core.prepare_goal(goal, &cancel).expect("solve");
    assert!(stats.solved_now && stats.iters > 0);

    let (mut x, mut y, mut yaw) = (0.6f64, 0.6f64, 0.0f64);
    for _ in 0..500 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        core.refine_passes(1);
        match core.decide(p) {
            Decision::Goal => {
                let d = core.goal_distance(x, y).unwrap();
                assert!(d <= 0.3, "goal margin: d = {d}");
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                x += fw * yaw.cos();
                y += fw * yaw.sin();
                yaw += rot_deg.to_radians();
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2})"),
        }
    }
    panic!("did not reach the goal in 500 steps");
}

/// **compact 経路の本題**: `states` を確保せずに解いた場でも、追従ループ
/// (set_window → refine → decide) がゴール圏まで走り切れること。パッチは
/// 走行中に何度も置き直される (`needs_recenter`)。
#[test]
fn compact_follows_policy_to_goal() {
    let mut core = PlannerCore::new(build(96), cfg_compact());
    let cancel = AtomicBool::new(false);
    let goal = pose(4.0, 4.0, 0.0);
    let stats = core.prepare_goal(goal, &cancel).expect("compact solve");
    assert!(stats.solved_now && stats.iters > 0);

    let (mut x, mut y, mut yaw) = (0.6f64, 0.6f64, 0.0f64);
    let mut hydrations = 0usize;
    let mut last_at = None;
    for _ in 0..500 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        let at = core.patch.as_ref().and_then(|p| p.at);
        if at != last_at {
            hydrations += 1;
            last_at = at;
        }
        core.refine_passes(1);
        match core.decide(p) {
            Decision::Goal => {
                let d = core.goal_distance(x, y).unwrap();
                assert!(d <= 0.3, "goal margin: d = {d}");
                assert!(hydrations > 1, "the patch must have moved along the way");
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                x += fw * yaw.cos();
                y += fw * yaw.sin();
                yaw += rot_deg.to_radians();
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2})"),
        }
    }
    panic!("did not reach the goal in 500 steps");
}

/// 上のテストは 0.05m セルなのでパッチ (99 セル角) が地図より大きく、凍結境界は
/// ほぼ地図外の壁になる。こちらは **map_tsudanuma と同じ幾何** (0.25m セル、
/// 歩幅 0.5m → パッチ 27 セル角) で、パッチが地図の内側に完全に収まったまま
/// 何度も置き直される経路を走らせる。凍結境界の 4 辺すべてに compact の実値が
/// 入る唯一のケースで、1 セルずれると「1.5m 走るごとに、ある方位でだけ NoAction」
/// という気付きにくい壊れ方をする。
#[test]
fn compact_recenters_repeatedly_with_an_interior_patch() {
    // 120x120 @0.25m = 30m x 30m。
    let mut b = build(120);
    b.grid.resolution = 0.25;
    b.actions = vec![
        Action::new("forward", 0.5, 0.0, 0),
        Action::new("back", -0.3333, 0.0, 1),
        Action::new("right", 0.0, -20.0, 2),
        Action::new("rightfw", 0.3333, -20.0, 3),
        Action::new("left", 0.0, 20.0, 4),
        Action::new("leftfw", 0.3333, 20.0, 5),
    ];
    b.goal_margin_radius = 0.5; // セルサイズに比例 (overrides と同じ)
    b.map_penalty = 1.0;

    let mut core = PlannerCore::new(b, cfg_compact());
    let cancel = AtomicBool::new(false);
    let goal = pose(25.0, 25.0, 0.0);
    core.prepare_goal(goal, &cancel).expect("compact solve");

    let (mut x, mut y, mut yaw) = (4.0f64, 4.0f64, 0.0f64);
    let (mut hydrations, mut interior) = (0usize, 0usize);
    let mut last_at = None;
    for _ in 0..500 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        let patch = core.patch.as_ref().unwrap();
        if patch.at != last_at {
            hydrations += 1;
            last_at = patch.at;
            let (p0x, p0y) = patch.at.unwrap();
            let side_max = 2 * patch.half;
            if p0x >= 0 && p0y >= 0 && p0x + side_max < 120 && p0y + side_max < 120 {
                interior += 1;
            }
        }
        core.refine_passes(1);
        match core.decide(p) {
            Decision::Goal => {
                assert!(hydrations >= 3, "patch must move several times: {hydrations}");
                assert!(
                    interior >= 3,
                    "the patch must sit strictly inside the map at least a few times, \
                     so all four frozen edges carry real compact values: {interior}"
                );
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                x += fw * yaw.cos();
                y += fw * yaw.sin();
                yaw += rot_deg.to_radians();
            }
            Decision::NoAction => panic!(
                "no action at ({x:.2}, {y:.2}) yaw={:.0}deg after {hydrations} hydrations",
                yaw.to_degrees()
            ),
        }
    }
    panic!("did not reach the goal in 500 steps ({hydrations} hydrations)");
}

/// DWA (連続行動) コントローラでも同じ場でゴール圏まで走り切れること。greedy と
/// 違い指令は速度なので、実機と同じく tick (0.1 s) ごとに定速弧で積分して再決定
/// する (greedy 系テストの「fw を 1 歩ぶん跳ぶ」とは実行モデルが違う)。
#[test]
fn dwa_follows_to_goal_on_empty_map() {
    use vi_lib::ctrl::unicycle_step;
    let mut c = cfg();
    c.follow_controller = FollowKind::Dwa;
    let mut core = PlannerCore::new(build(64), c);
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);
    core.prepare_goal(goal, &cancel).expect("solve");

    let tick = 0.1f64;
    let (mut x, mut y, mut yaw) = (0.6f64, 0.6f64, 0.0f64);
    let mut saw_dwa = false;
    for _ in 0..3000 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        match core.decide(p) {
            Decision::Goal => {
                let d = core.goal_distance(x, y).unwrap();
                assert!(d <= 0.3, "goal margin: d = {d}");
                assert!(saw_dwa, "DWA must have decided at least once (not only fallback)");
                return;
            }
            Decision::Action { id, fw, rot_deg } => {
                // DWA 自身の指令は id を持たない (greedy 救済のときだけ Some)。
                saw_dwa |= id.is_none();
                let (nx, ny, nyaw) = unicycle_step(x, y, yaw, fw, rot_deg.to_radians(), tick);
                x = nx;
                y = ny;
                yaw = nyaw;
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2})"),
        }
    }
    panic!("did not reach the goal in 3000 ticks");
}

/// compact 経路 (パッチ上) でも DWA が走り切れること。ホライズンの端がパッチ外に
/// 出る候補は V̂ 評価不能で棄却されるだけ (凍結境界の不変条件はそのまま) で、
/// パッチは走行中に置き直され続ける。
#[test]
fn dwa_follows_to_goal_on_compact_patch() {
    use vi_lib::ctrl::unicycle_step;
    let mut c = cfg_compact();
    c.follow_controller = FollowKind::Dwa;
    let mut core = PlannerCore::new(build(96), c);
    let cancel = AtomicBool::new(false);
    let goal = pose(4.0, 4.0, 0.0);
    core.prepare_goal(goal, &cancel).expect("compact solve");

    let tick = 0.1f64;
    let (mut x, mut y, mut yaw) = (0.6f64, 0.6f64, 0.0f64);
    let (mut saw_dwa, mut hydrations) = (false, 0usize);
    let mut last_at = None;
    for _ in 0..6000 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        let at = core.patch.as_ref().and_then(|p| p.at);
        if at != last_at {
            hydrations += 1;
            last_at = at;
        }
        // refine はしない (スキャンを入れないので値は動かない)。decide だけを回す。
        match core.decide(p) {
            Decision::Goal => {
                let d = core.goal_distance(x, y).unwrap();
                assert!(d <= 0.3, "goal margin: d = {d}");
                assert!(saw_dwa, "DWA must have decided at least once (not only fallback)");
                assert!(hydrations > 1, "the patch must have moved along the way");
                return;
            }
            Decision::Action { id, fw, rot_deg } => {
                saw_dwa |= id.is_none();
                let (nx, ny, nyaw) = unicycle_step(x, y, yaw, fw, rot_deg.to_radians(), tick);
                x = nx;
                y = ny;
                yaw = nyaw;
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2})"),
        }
    }
    panic!("did not reach the goal in 6000 ticks");
}

/// DWA でも方策なしセル (膨張内・非 free) からは greedy の近傍救済が効くこと —
/// 候補全滅時のフォールバックが `decide_borrows_action_from_neighbors` と同じ
/// 意味論を保つ。
#[test]
fn dwa_falls_back_to_greedy_on_unevaluable_cells() {
    let size = 64;
    let mut b = build(size);
    for y in 18..=22 {
        for x in 18..=22 {
            b.grid.data[(y * size + x) as usize] = 100;
        }
    }
    let mut c = cfg();
    c.follow_controller = FollowKind::Dwa;
    let mut core = PlannerCore::new(b, c);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 2.5, 0.0), &cancel).expect("solve");

    // 障害物セルの上: DWA は評価不能 → greedy 借用が離散行動 (id: Some) を返す。
    let on_obstacle = pose(20.5 * RES, 20.5 * RES, 0.0);
    assert!(matches!(core.decide(on_obstacle), Decision::Action { id: Some(_), .. }));
}

/// MPPI (連続行動) でも同じ場でゴール圏まで走り切れること。tick 間状態 (warm
/// start の名目列) は MppiController が Mutex で持ち、decide は &self のまま。
#[test]
fn mppi_follows_to_goal_on_empty_map() {
    use vi_lib::ctrl::unicycle_step;
    let mut c = cfg();
    c.follow_controller = FollowKind::Mppi;
    let mut core = PlannerCore::new(build(64), c);
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);
    core.prepare_goal(goal, &cancel).expect("solve");

    let tick = 0.1f64;
    let (mut x, mut y, mut yaw) = (0.6f64, 0.6f64, 0.0f64);
    let mut saw_mppi = false;
    for _ in 0..3000 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        match core.decide(p) {
            Decision::Goal => {
                let d = core.goal_distance(x, y).unwrap();
                assert!(d <= 0.3, "goal margin: d = {d}");
                assert!(saw_mppi, "MPPI must have decided at least once (not only fallback)");
                return;
            }
            Decision::Action { id, fw, rot_deg } => {
                saw_mppi |= id.is_none();
                let (nx, ny, nyaw) = unicycle_step(x, y, yaw, fw, rot_deg.to_radians(), tick);
                x = nx;
                y = ny;
                yaw = nyaw;
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2})"),
        }
    }
    panic!("did not reach the goal in 3000 ticks");
}

/// MPPI でも方策なしセルからは greedy の近傍救済が効くこと (フォールバック時は
/// 名目列を捨てる経路も通る)。
#[test]
fn mppi_falls_back_to_greedy_on_unevaluable_cells() {
    let size = 64;
    let mut b = build(size);
    for y in 18..=22 {
        for x in 18..=22 {
            b.grid.data[(y * size + x) as usize] = 100;
        }
    }
    let mut c = cfg();
    c.follow_controller = FollowKind::Mppi;
    let mut core = PlannerCore::new(b, c);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 2.5, 0.0), &cancel).expect("solve");

    let on_obstacle = pose(20.5 * RES, 20.5 * RES, 0.0);
    assert!(matches!(core.decide(on_obstacle), Decision::Action { id: Some(_), .. }));
}

/// compact 経路の広域側が密経路と同じ経路を返すこと (ロールアウトは sink を読む)。
#[test]
fn compact_plan_matches_dense() {
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);
    let start = pose(0.6, 0.6, 0.0);

    let (dense, _) =
        PlannerCore::new(build(64), cfg()).plan(start, goal, &cancel).expect("dense plan");

    let mut core = PlannerCore::new(build(64), cfg_compact());
    let (p1, s1) = core.plan(start, goal, &cancel).expect("compact plan");
    assert!(s1.solved_now && s1.iters > 0);
    assert_eq!(p1.len(), dense.len(), "compact path length differs from dense");
    for (a, b) in p1.iter().zip(dense.iter()) {
        assert!(
            (a.x - b.x).abs() < 1e-12 && (a.y - b.y).abs() < 1e-12,
            "compact pose {a:?} != dense pose {b:?}"
        );
    }
    // 同一ゴールの再計画は solve なし (キャッシュヒット)。
    let (_, s2) = core.plan(pose(0.4, 1.8, 1.0), goal, &cancel).expect("compact replan");
    assert!(!s2.solved_now);
}

/// パッチのハイドレートが compact の場を忠実に写していること。
/// ウィンドウ内の各セルについて、パッチの `(total_cost, optimal_action, free)` が
/// sink / 静的地図と一致する = 凍結境界とローカル反復の前提。
#[test]
fn hydrated_patch_matches_the_compact_field() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("compact solve");
    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);

    let p = core.patch.as_ref().expect("patch built");
    let (p0x, p0y) = p.at.expect("patch hydrated");
    // 遷移がパッチからはみ出さないこと (凍結境界の成立条件)。
    assert!(p.vi.local_ixy_range + p.reach < p.half);

    let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
        panic!("compact field expected");
    };
    let nt = f.cell_num.2;
    let mut checked = 0usize;
    for py in 0..=(2 * p.half) {
        for px in 0..=(2 * p.half) {
            let (gx, gy) = (p0x + px, p0y + py);
            if gx < 0 || gy < 0 || gx >= f.cell_num.0 || gy >= f.cell_num.1 {
                continue;
            }
            for it in [0, nt / 3, nt - 1] {
                let (v, a) = f.sink.read(f.orig(gx, gy, it));
                let s = &p.vi.base.states[p.vi.base.to_index(px, py, it) as usize];
                assert_eq!(s.total_cost, v, "value at ({gx},{gy},{it})");
                assert_eq!(
                    s.optimal_action,
                    if a >= 0 { Some(a as usize) } else { None },
                    "policy at ({gx},{gy},{it})"
                );
                assert_eq!(s.final_state, v == 0, "final_state at ({gx},{gy},{it})");
                assert!(s.free, "empty map: every in-map cell is free");
                checked += 1;
            }
        }
    }
    assert!(checked > 100, "the patch must overlap the map");
}

/// ディスク mmap sink 経由でも追従判断が出ること (Pi4 のような小メモリ機の経路)。
#[test]
fn compact_with_mmap_sink_follows() {
    let dir = std::env::temp_dir().join("vi_planner_core_mmap_test");
    let cfg = PlanConfig { compact_sink_dir: Some(dir.clone()), ..cfg_compact() };
    let mut core = PlannerCore::new(build(64), cfg);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    let robot = pose(0.6, 0.6, 0.0);
    core.set_window(robot);
    assert!(matches!(core.decide(robot), Decision::Action { .. }));
    drop(core);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compact_mmap_does_not_allocate_states_for_blocked_cells() {
    let dir = std::env::temp_dir().join(format!("vi_compact_blocked_{}", std::process::id()));
    let cfg = PlanConfig {
        compact_sink_dir: Some(dir.clone()),
        compact_sink_gen: Some(Arc::new(AtomicU64::new(0))),
        ..cfg_compact()
    };
    let mut build = build(64);
    let mut pixels = vec![0; 64 * 64];
    for (row, costs) in build.grid.data.chunks_exact_mut(64).zip(pixels.chunks_exact_mut(64)) {
        row[61] = -1;
        row[62] = 100;
        costs[63] = vi_lib::static_costmap::NO_ENTRY;
    }
    build.static_costmap = Some(Arc::new(
        vi_lib::static_costmap::StaticCostmap::new(&build.grid, pixels, 1, 0.0).expect("costmap"),
    ));
    let stored_states = 61 * 64 * u64::try_from(build.theta_cell_num).expect("positive headings");
    let mut core = PlannerCore::new(build, cfg);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    let sink_dir = dir.join("gen0");
    assert_eq!(
        std::fs::metadata(sink_dir.join("compact_value.bin")).expect("value file").len(),
        stored_states * 8,
    );
    assert_eq!(
        std::fs::metadata(sink_dir.join("compact_action.bin")).expect("action file").len(),
        stored_states * 4,
    );
    drop(core);
    std::fs::remove_dir(dir).expect("drop removes the sink generation");
}

#[test]
fn plans_and_caches_for_same_goal() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);

    let (p1, s1) = core.plan(pose(0.6, 0.6, 0.0), goal, &cancel).expect("first plan");
    assert!(s1.solved_now && s1.iters > 0);
    assert!(p1.len() > 2);

    let (p2, s2) = core.plan(pose(0.4, 1.8, 1.0), goal, &cancel).expect("replan");
    assert!(!s2.solved_now && s2.iters == 0);
    assert!(p2.len() > 2);

    let (_, s3) =
        core.plan(pose(0.6, 0.6, 0.0), pose(0.8, 2.4, 0.0), &cancel).expect("new goal");
    assert!(s3.solved_now);
}

/// `is_cached_goal` は追従スレッドの世代チェックの土台。別ゴールの計画で
/// キャッシュが差し替わったら false になること。
#[test]
fn is_cached_goal_tracks_the_replacement() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let followed = pose(2.0, 2.0, 0.0);

    assert!(!core.is_cached_goal(followed), "nothing solved yet");
    core.prepare_goal(followed, &cancel).expect("solve");
    assert!(core.is_cached_goal(followed));
    // 近くても位置や向きが異なれば別ゴール。
    assert!(!core.is_cached_goal(pose(2.05, 2.0, 0.0)));
    assert!(!core.is_cached_goal(pose(2.0, 2.0, 5.0_f64.to_radians())));

    // 広域側が別ゴールを解くとキャッシュが差し替わる。
    core.plan(pose(0.6, 0.6, 0.0), pose(0.8, 2.4, 0.0), &cancel).expect("new goal");
    assert!(!core.is_cached_goal(followed));
}

/// ゴールが変わったらパッチは無効化され、次の `set_window` で新しい場から
/// 起こし直されること (古いゴールの方策で走らせない)。
#[test]
fn compact_patch_is_invalidated_on_a_new_goal() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    let robot = pose(0.6, 0.6, 0.0);

    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    core.set_window(robot);
    assert!(core.patch.as_ref().unwrap().at.is_some());

    core.prepare_goal(pose(0.8, 2.4, 0.0), &cancel).expect("new goal");
    assert!(core.patch.as_ref().unwrap().at.is_none(), "stale patch must be dropped");
    assert_eq!(core.decide(robot), Decision::NoAction, "no policy before set_window");
    core.set_window(robot);
    assert!(matches!(core.decide(robot), Decision::Action { .. }));
}

#[test]
fn densified_path_spacing_bounded() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let (p, _) = core.plan(pose(0.6, 0.6, 0.0), pose(2.0, 2.0, 0.0), &cancel).unwrap();
    for w in p.windows(2) {
        let d = ((w[1].x - w[0].x).powi(2) + (w[1].y - w[0].y).powi(2)).sqrt();
        assert!(d <= RES + 1e-9);
    }
}

#[test]
fn pre_raised_cancel_aborts_solve() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(true);
    assert_eq!(
        core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).unwrap_err(),
        PlanError::Cancelled
    );
    let mut core = PlannerCore::new(build(64), cfg());
    assert_eq!(
        core.plan(pose(0.6, 0.6, 0.0), pose(2.0, 2.0, 0.0), &cancel).unwrap_err(),
        PlanError::Cancelled
    );
    // compact 経路も同じ (中断はソルバ内部のラウンド境界で観測される)。
    let mut core = PlannerCore::new(build(64), cfg_compact());
    assert_eq!(
        core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).unwrap_err(),
        PlanError::Cancelled
    );
}

/// 進捗コールバックは新規 solve でのみ発火し、キャッシュヒットでは発火しない
/// (途中経過の value_function 配信の前提)。
#[test]
fn progress_callback_fires_only_when_solving() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    let goal = pose(2.0, 2.0, 0.0);

    let mut calls = 0usize;
    core.plan_with_progress(pose(0.6, 0.6, 0.0), goal, &cancel, &mut |vi| {
        calls += 1;
        assert!(vi.cell_num().0 > 0);
    })
    .expect("first plan");
    assert!(calls > 0);

    let mut calls_cached = 0usize;
    core.prepare_goal_with_progress(goal, None, &cancel, &mut |_| calls_cached += 1)
        .expect("follow");
    assert_eq!(calls_cached, 0);
}

/// value_grid は全域、window_value_grid はクランプ後の実ウィンドウと
/// 寸法・原点・データ長が一致し、値は OccupancyGrid の規約 (-1..=100) に収まる。
#[test]
fn visualization_grids_match_geometry() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");

    let g = core.value_grid(60).expect("full grid");
    assert_eq!((g.width, g.height), (64, 64));
    assert_eq!(g.data.len(), 64 * 64);
    assert_grid_rows(&core, &g);

    // 地図端 (原点) にウィンドウ → min 側がクランプされ 21x21
    // (local_ixy_range = 1.0m / 0.05m = 20)。
    let robot = pose(0.0, 0.0, 0.0);
    core.set_window(robot);
    let w = core.window_value_grid(robot, 60).expect("window grid");
    assert_eq!((w.width, w.height), (21, 21));
    assert_eq!(w.data.len(), (w.width * w.height) as usize);
    assert_eq!((w.origin_x, w.origin_y), (0.0, 0.0));
    assert!(w.data.iter().all(|&v| (-1..=100).contains(&i32::from(v))));

    let empty = PlannerCore::new(build(64), cfg());
    assert!(empty.value_grid(60).is_none());
    assert!(empty.window_value_grid(robot, 60).is_none());
}

/// compact 経路でも可視化グリッドが同じ幾何で出ること (全域は sink 走査)。
#[test]
fn compact_visualization_grids_match_geometry() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");

    let g = core.value_grid(60).expect("full grid");
    assert_eq!((g.width, g.height), (64, 64));
    assert_eq!(g.data.len(), 64 * 64);
    assert_grid_rows(&core, &g);

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    let w = core.window_value_grid(robot, 60).expect("window grid");
    // ウィンドウはパッチの内側に丸ごと収まるのでクランプされない
    // (local_ixy_range = 1.0m / 0.05m = 20 → 41x41)。密経路で地図端に寄せたとき
    // だけ 21x21 にクランプされる (visualization_grids_match_geometry 参照)。
    assert_eq!((w.width, w.height), (41, 41));
    assert!(w.data.iter().all(|&v| (-1..=100).contains(&i32::from(v))));
}

fn assert_grid_rows(core: &PlannerCore, full: &OccupancyGrid) {
    for rows in [0..1, 7..11, 63..70] {
        let (_, part, height) = core.value_grid_rows(rows.clone(), 60).expect("rows");
        let end = rows.end.min(height);
        assert_eq!(height, full.height as usize);
        assert_eq!(part.width, full.width);
        assert_eq!(part.height as usize, end - rows.start);
        assert_eq!(
            part.data,
            full.data[rows.start * full.width as usize..end * full.width as usize],
        );
        let expected_y = full.origin_y + rows.start as f64 * full.resolution;
        assert!((part.origin_y - expected_y).abs() < 1e-9);
    }
    assert!(core.value_grid_rows(64..65, 60).is_none());
}

/// スキャンで注入された local_penalty が、ローカル反復を経て「ヒット帯へ
/// 踏み込む行動を持つ上流セル」の価値を引き上げること (障害物回避の根拠)。
#[test]
fn scan_penalty_raises_upstream_value() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    // ゴールは東 (x 正方向) の先。前進が最短。
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);

    // 前進 1 ステップ (0.3m) でヒット帯 (1.5, 1.0)±2 セルに着地する上流セル。
    let (uix, uiy, uit) = {
        let vi = core.local().unwrap();
        pose_to_cell(&vi.base, 1.2, 1.0, 0.0)
    };
    let before = {
        let vi = core.local().unwrap();
        vi.base.states[vi.base.to_index(uix, uiy, uit) as usize].total_cost
    };

    // 正面 0.5m にヒット 1 ビーム → (1.5, 1.0) 周辺へ 2048<<PROB_BASE_BIT。
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    {
        let vi = core.local().unwrap();
        let (hx, hy, _) = pose_to_cell(&vi.base, 1.5, 1.0, 0.0);
        let hit = vi.base.to_index(hx, hy, 0) as usize;
        assert_eq!(vi.base.states[hit].local_penalty, 10_000u64 << PROB_BASE_BIT);
    }

    core.refine_passes(5);
    let after = {
        let vi = core.local().unwrap();
        vi.base.states[vi.base.to_index(uix, uiy, uit) as usize].total_cost
    };
    assert!(after > before, "upstream value must rise: before={before}, after={after}");
}

/// 同じことが compact 経路のパッチ上でも成り立つこと (狭域が compact の場の
/// 上でも障害物回避として機能する = この実装の目的)。
#[test]
fn compact_scan_penalty_raises_upstream_value() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);

    let (uix, uiy, uit) = {
        let vi = core.local().unwrap();
        pose_to_cell(&vi.base, 1.2, 1.0, 0.0)
    };
    let before = {
        let vi = core.local().unwrap();
        vi.base.states[vi.base.to_index(uix, uiy, uit) as usize].total_cost
    };
    assert!(before < MAX_COST, "the patch must carry the compact solution");

    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(5);
    let after = {
        let vi = core.local().unwrap();
        vi.base.states[vi.base.to_index(uix, uiy, uit) as usize].total_cost
    };
    assert!(after > before, "upstream value must rise: before={before}, after={after}");
}

/// 品質ゲート: quality → 減衰段数の量子化。gate 以上・ゲート無効・External
/// (quality 1.0) は 0、quality が半分ごとに 1 段、床は 11 (注入 1、0 にしない)。
#[test]
fn quality_shift_quantizes_by_halving() {
    assert_eq!(quality_shift(1.0, 0.25), 0); // External / 良好フィット
    assert_eq!(quality_shift(0.25, 0.25), 0); // gate ちょうど
    assert_eq!(quality_shift(0.5, 0.0), 0); // ゲート無効
    assert_eq!(quality_shift(0.125, 0.25), 1); // gate の 1/2 → 2048>>1
    assert_eq!(quality_shift(0.0625, 0.25), 2); // gate の 1/4 → 2048>>2
    assert_eq!(quality_shift(0.0, 0.25), 11); // 完全ミスマッチでも床 11
    assert_eq!(quality_shift(1e-12, 0.25), 11); // クランプ
}

/// 品質ゲート付き注入がヒット帯へ減衰値を書くこと (shift 0 は従来と同一)。
#[test]
fn observe_scan_gated_attenuates_injection() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");
    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);

    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan_gated(&scan, robot, 3);
    let vi = core.local().unwrap();
    let (hx, hy, _) = pose_to_cell(&vi.base, 1.5, 1.0, 0.0);
    let hit = vi.base.to_index(hx, hy, 0) as usize;
    assert_eq!(vi.base.states[hit].local_penalty, 1250u64 << PROB_BASE_BIT);
}

/// Arbitrary configured strengths and their fixed-point decay remain exact.
#[test]
fn penalty_overlay_is_exact_for_every_value_set_local_cost_writes() {
    let mut ov = PenaltyOverlay::new(4, 3);
    assert_eq!(ov.get(0, 0), 0, "初期値は penalty 無し");

    let mut v = 10_000u64 << PROB_BASE_BIT;
    let mut seen = 0;
    while v > 0 {
        ov.set(1, 2, v);
        assert_eq!(ov.get(1, 2), v, "{v} を丸めずに持てること");
        v /= 2;
        seen += 1;
    }
    assert_eq!(seen, 32);

    ov.set(1, 2, 0);
    assert_eq!(ov.get(1, 2), 0);
    // 表の外は 0 (パッチは地図外へ食い込む)。
    ov.set(-1, 0, 1 << 20);
    ov.set(4, 0, 1 << 20);
    assert_eq!((ov.get(-1, 0), ov.get(4, 0), ov.get(0, 3)), (0, 0, 0));

    ov.set(0, 0, 1 << 20);
    ov.clear();
    assert_eq!(ov.get(0, 0), 0, "ゴールを取り直したら消えること");
}

/// compact 経路の狭域の成果が **sink に載る** こと = 広域と場を共有すること。
/// 密経路の `states` に相当する共有場が compact でも成立している、の実体。
#[test]
fn compact_local_refinement_reaches_the_shared_sink() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    // 前進 1 ステップでヒット帯へ着地する上流セル (dense 版と同じ取り方)。
    let (uix, uiy, uit) = {
        let vi = core.local().unwrap();
        pose_to_cell(&vi.base, 1.2, 1.0, 0.0)
    };
    let (p0x, p0y) = core.patch.as_ref().unwrap().at.unwrap();
    let (gx, gy) = (p0x + uix, p0y + uiy);
    let sink_of = |core: &PlannerCore| {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
            panic!("compact field expected");
        };
        f.sink.read(f.orig(gx, gy, uit))
    };
    let before = sink_of(&core);

    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(5);

    let after = sink_of(&core);
    assert!(
        after.0 > before.0,
        "狭域が上げた値が sink に返っていること: before={before:?}, after={after:?}"
    );
}

/// 書き戻したあとも広域が経路を返せること。
///
/// sink は `total_cost >= MAX_COST` を「未到達」として扱う
/// (`CompactPolicy::action_index`) ので、書き戻しでそこへ踏み込むと、これまで
/// 通っていた `compute_path_to_pose` が黙って失敗に変わる。penalty は加算で
/// あって通行止めではない (`action_cost_raw` が MAX_COST を返すのは遷移先が
/// 非 free のときだけ) ので起きないはずだが、退行するならここなので張っておく。
#[test]
fn compact_plan_still_succeeds_after_the_window_is_committed() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    let goal = pose(2.5, 1.0, 0.0);
    let start = pose(0.4, 1.0, 0.0);
    let (before, _) = core.plan(start, goal, &cancel).expect("plan before");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(5);

    let (after, s) = core.plan(start, goal, &cancel).expect("plan after commit");
    assert!(!s.solved_now, "同じゴールなので解き直さないこと");
    assert!(after.len() > 2, "経路が返ること (未到達扱いになっていない)");
    assert_ne!(
        before.len(),
        after.len(),
        "狭域が上げた値が広域のロールアウトに効いていること (経路が変わる)"
    );
}

/// この変更の主張そのもの: penalty を入れたあとの compact が、`global_sweep` を
/// 切った密経路と**同じ**振る舞いになること。
///
/// 上流セルの値が両者で一致するところまで見る (compact 側はパッチ経由・sink
/// 経由の 2 段を挟むので、揃わなければどこかで場が食い違っている)。
#[test]
fn compact_with_penalties_matches_dense_without_a_global_sweep() {
    let goal = pose(2.5, 1.0, 0.0);
    let robot = pose(1.0, 1.0, 0.0);
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    let cancel = AtomicBool::new(false);

    let mut dense = PlannerCore::new(build(64), cfg());
    dense.prepare_goal(goal, &cancel).expect("dense solve");
    dense.set_window(robot);
    // 前進 1 ステップでヒット帯へ着地する上流セル (密経路のセル座標 = 全域座標)。
    let (gix, giy, git) = {
        let vi = dense.local().unwrap();
        pose_to_cell(&vi.base, 1.2, 1.0, 0.0)
    };
    dense.observe_scan(&scan, robot);
    dense.refine_passes(5);
    let dense_value = {
        let vi = dense.local().unwrap();
        vi.base.states[vi.base.to_index(gix, giy, git) as usize].total_cost
    };

    let mut compact = PlannerCore::new(build(64), cfg_compact());
    compact.prepare_goal(goal, &cancel).expect("compact solve");
    compact.set_window(robot);
    compact.observe_scan(&scan, robot);
    compact.refine_passes(5);
    let compact_value = {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = compact.cached.as_ref() else {
            panic!("compact field expected");
        };
        f.sink.read(f.orig(gix, giy, git)).0
    };

    assert_eq!(
        compact_value, dense_value,
        "compact の sink が密の states と同じ値を持つこと (上流セル {gix},{giy},{git})"
    );
}

/// パッチを置き直しても、狭域が上げた値が戻らないこと。
///
/// 値は sink から復元でき、それを裏付ける `local_penalty` は penalty 表から
/// 復元できる。**表が無いと**、起こし直した直後の価値反復が penalty 0 で回って
/// 値を静かに元へ戻す (だからこの 2 つはセット)。
#[test]
fn compact_penalty_survives_a_patch_recenter() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(5);

    // ヒット帯 (1.5, 1.0) のグローバルセルと、そこに載った penalty。
    let (hgx, hgy) = {
        let p = core.patch.as_ref().unwrap();
        let (p0x, p0y) = p.at.unwrap();
        let (hx, hy, _) = pose_to_cell(&p.vi.base, 1.5, 1.0, 0.0);
        (p0x + hx, p0y + hy)
    };
    assert_eq!(
        core.penalty.as_ref().unwrap().get(hgx, hgy),
        10_000u64 << PROB_BASE_BIT,
        "ヒット帯の penalty が表に載ること"
    );
    let raised = {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
            panic!("compact field expected");
        };
        f.sink.read(f.orig(hgx, hgy, 0)).0
    };

    // 遠くへ動かしてパッチを置き直させ、戻ってくる。
    let away = pose(1.0, 2.6, 0.0);
    core.set_window(away);
    let moved = core.patch.as_ref().unwrap().at;
    core.set_window(robot);
    assert_ne!(moved, core.patch.as_ref().unwrap().at, "パッチが置き直されていること");

    let p = core.patch.as_ref().unwrap();
    let (p0x, p0y) = p.at.unwrap();
    let idx = p.vi.base.to_index(hgx - p0x, hgy - p0y, 0) as usize;
    let s = &p.vi.base.states[idx];
    assert_eq!(s.local_penalty, 10_000u64 << PROB_BASE_BIT, "penalty が復元されること");
    assert_eq!(s.total_cost, raised, "sink から上がった値のまま起きること");

    // 起こし直した場でもう一度回しても値は戻らない (penalty が効いているため)。
    core.refine_passes(3);
    let p = core.patch.as_ref().unwrap();
    let after = &p.vi.base.states[p.vi.base.to_index(hgx - p0x, hgy - p0y, 0) as usize];
    assert!(after.total_cost >= raised, "penalty 抜きで解き直されていないこと");
}

/// 狭域が何もしていない tick では sink を書かないこと (mmap sink のページを
/// 無駄に汚さない)。
#[test]
fn compact_commit_writes_nothing_when_the_window_is_settled() {
    /// 書き込み回数を数える sink。
    struct CountingSink {
        inner: RamSink,
        writes: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }
    impl CompactSink for CountingSink {
        fn write_column(&mut self, base: usize, values: &[u64], actions: &[i32]) {
            self.writes.fetch_add(1, Ordering::Relaxed);
            self.inner.write_column(base, values, actions);
        }
        fn read(&self, orig: usize) -> (u64, i32) {
            self.inner.read(orig)
        }
    }

    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");

    // solve 済みの sink を数える sink で包み直す。
    let writes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_mut() else {
            panic!("compact field expected");
        };
        let (nx, ny, nt) = f.cell_num;
        let n = nx as usize * ny as usize * nt as usize;
        let mut inner = RamSink::new(n);
        for orig in 0..n {
            let (v, a) = f.sink.read(orig);
            inner.write_column(orig, &[v], &[a]);
        }
        f.sink = Box::new(CountingSink { inner, writes: writes.clone() });
    }

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    core.refine_passes(2); // 均す
    writes.store(0, Ordering::Relaxed);
    core.refine_passes(2); // 何も動かないはず
    assert_eq!(writes.load(Ordering::Relaxed), 0, "収束済みの窓では書かないこと");

    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(2);
    assert!(writes.load(Ordering::Relaxed) > 0, "動いたぶんは書くこと");
}

/// 窓の形が**プランナ側**の掃き (`refine_pass_until`) と可視化 (`window_value_grid`)
/// にも効いていること。vi_lib の `in_local_area` そのものは local.rs で見ているが、
/// この 2 つはそことは別の、ここにあるループなので別に押さえる。
#[test]
fn window_shape_masks_the_local_sweep_and_the_viz_grid() {
    // pose(1.6, 1.6) → 中心セル 32、半径 1.0 m = 20 セル → 外接矩形 12..=52。
    // 角 (52,52) は円の外 (中心から 29 セル)、(51,32) は円の中。
    let corner = (52, 52);
    let on_axis = (51, 32);
    let value_at = |c: &PlannerCore, (ix, iy): (i32, i32)| {
        let vi = c.local().unwrap();
        vi.base.states[vi.base.to_index(ix, iy, 0) as usize].total_cost
    };
    for shape in [LocalShape::Square, LocalShape::Circle] {
        let mut b = build(64);
        b.local_shape = LocalShapeConfig { shape, range_m: 1.0, ..Default::default() };
        let mut core = PlannerCore::new(b, cfg());
        let cancel = AtomicBool::new(false);
        core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
        let robot = pose(1.6, 1.6, 0.0);
        core.set_window(robot);
        core.refine_passes(2); // 均す

        let before = (value_at(&core, corner), value_at(&core, on_axis));
        // 外接矩形いっぱいに penalty を立てる。掃かれたセルだけ値が上がる
        // (`value_iteration_at` は遷移先の local_penalty を読むので、矩形を
        // まるごと塗れば矩形内のどのセルも必ず動く)。
        {
            let vi = core.local_mut().unwrap();
            let nt = vi.base.cell_num_t;
            assert_eq!((vi.local_ix_min, vi.local_ix_max), (12, 52), "{shape:?}: 外接矩形");
            for ix in vi.local_ix_min..=vi.local_ix_max {
                for iy in vi.local_iy_min..=vi.local_iy_max {
                    for it in 0..nt {
                        let i = vi.base.to_index(ix, iy, it) as usize;
                        vi.base.states[i].local_penalty = 2048u64 << PROB_BASE_BIT;
                    }
                }
            }
        }
        core.refine_passes(1);
        let after = (value_at(&core, corner), value_at(&core, on_axis));
        assert!(after.1 > before.1, "{shape:?}: マスクの中は掃かれること");

        let grid = core.window_value_grid(robot, 0).expect("viz grid");
        let at_corner = grid.data[((corner.1 - 12) * grid.width + (corner.0 - 12)) as usize];
        if shape == LocalShape::Square {
            assert!(after.0 > before.0, "square: 角も掃かれること (本家の矩形)");
            assert_ne!(at_corner, -1, "square: 角も描かれること");
        } else {
            assert_eq!(after.0, before.0, "circle: 角は掃かないこと");
            assert_eq!(at_corner, -1, "circle: 角は未知 = 窓の形が見えること");
        }
    }
}

/// 障害物・ペナルティ変化の無いウィンドウは 1 パスで Δ=0 になり、
/// refine_for が予算を使い切らず早期リターンすること。
#[test]
fn refine_early_exits_when_window_converged() {
    let mut core = PlannerCore::new(build(64), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    core.set_window(pose(1.0, 1.0, 0.0));
    core.refine_passes(2); // 念のため均しておく
    let t0 = Instant::now();
    let delta = core.refine_for(Duration::from_secs(10));
    assert_eq!(delta, 0);
    assert!(t0.elapsed() < Duration::from_secs(5), "must not burn the whole budget");
}

/// 方策なしセル (障害物の膨張内) からの近傍救済。
#[test]
fn decide_borrows_action_from_neighbors() {
    let size = 64;
    let mut b = build(size);
    // (20, 20) 付近に小さな障害物ブロック。
    for y in 18..=22 {
        for x in 18..=22 {
            b.grid.data[(y * size + x) as usize] = 100;
        }
    }
    let mut core = PlannerCore::new(b, cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 2.5, 0.0), &cancel).expect("solve");

    let on_obstacle = pose(20.5 * RES, 20.5 * RES, 0.0);
    // tolerance 0 だと NoAction。
    let mut strict = cfg();
    strict.action_tolerance_cells = 0;
    let strict_follow = follow::make_controller(&strict, &core.build.actions);
    let strict_core = PlannerCore {
        build: core.build.clone(),
        cfg: strict,
        cached: core.cached.take(),
        patch: core.patch.take(),
        penalty: core.penalty.take(),
        repair: core.repair.take(),
        sweep: Default::default(),
        dirty: false,
        prefetch: None,
        solve_only: false,
        follow: strict_follow,
        global: global::Manager::default(),
        scan_collision: ScanCollision::default(),
        running_action: Mutex::new(None),
    };
    assert_eq!(strict_core.decide(on_obstacle), Decision::NoAction);
    // tolerance 4 (0.2m) なら近傍の行動を借りられる。
    let relaxed_follow = follow::make_controller(&cfg(), &strict_core.build.actions);
    let relaxed_core = PlannerCore {
        build: strict_core.build.clone(),
        cfg: cfg(),
        cached: strict_core.cached,
        patch: strict_core.patch,
        penalty: strict_core.penalty,
        repair: strict_core.repair,
        sweep: Default::default(),
        dirty: false,
        prefetch: None,
        solve_only: false,
        follow: relaxed_follow,
        global: global::Manager::default(),
        scan_collision: ScanCollision::default(),
        running_action: Mutex::new(None),
    };
    assert!(matches!(relaxed_core.decide(on_obstacle), Decision::Action { .. }));
}

#[test]
fn unreachable_goal_fails_rollout() {
    // ゴール周辺だけ厚壁で囲む (中は free のままゴールを置く)。
    let size = 64;
    let mut b = build(size);
    for y in 32..size {
        for x in 40..48 {
            b.grid.data[(y * size + x) as usize] = 100;
        }
    }
    for y in 40..48 {
        for x in 40..size {
            b.grid.data[(y * size + x) as usize] = 100;
        }
    }
    let mut core = PlannerCore::new(b, cfg());
    let cancel = AtomicBool::new(false);
    let err = core.plan(pose(0.6, 0.6, 0.0), pose(2.8, 2.8, 0.0), &cancel).unwrap_err();
    assert!(matches!(err, PlanError::Rollout(RolloutStatus::NoAction)), "{err:?}");
}

/// パッチの寸法は「ウィンドウ + 遷移到達距離」を必ず超えること
/// (凍結境界が成り立つ条件そのもの)。粗いセルでも成り立つ。
#[test]
fn patch_geometry_covers_the_transition_reach() {
    for res in [0.05, 0.15, 0.25, 0.5] {
        let mut b = build(8);
        b.grid.resolution = res;
        // 津田沼構成と同じく歩幅をセルサイズに比例させた場合も見る。
        let k = res / 0.05;
        b.actions = actions()
            .into_iter()
            .enumerate()
            .map(|(i, a)| Action::new(&a.name, a.delta_fw * k, a.delta_rot, i as i32))
            .collect();
        let p = new_patch(&b).unwrap_or_else(|e| panic!("res={res}: {e}"));
        assert!(
            p.vi.local_ixy_range + p.reach < p.half,
            "res={res}: window {} + reach {} must fit in half {}",
            p.vi.local_ixy_range,
            p.reach,
            p.half
        );
    }
}

// ──────────────────────────────────────────────────────────────────────
// 狭域 → 広域のフィードバック (sweep_global)
// ──────────────────────────────────────────────────────────────────────

/// 横一本の通路だけが自由な地図。迂回路が無いので、通路を塞げばその西側
/// (ゴールと反対側) の価値は必ず上がる。
fn corridor(size: i32, y_lo: i32, y_hi: i32) -> BuildParams {
    let mut b = build(size);
    for iy in 0..size {
        for ix in 0..size {
            if iy < y_lo || iy > y_hi {
                b.grid.data[(iy * size + ix) as usize] = 100;
            }
        }
    }
    b
}

fn add_cost_layer(build: &mut BuildParams, multiplier: f64, pixel: impl Fn(i32, i32) -> u8) {
    let mut cells = Vec::new();
    for y in 0..build.grid.height {
        for x in 0..build.grid.width {
            cells.push(pixel(x, y));
        }
    }
    let layer = vi_lib::static_costmap::StaticCostmap::new(&build.grid, cells, 1, multiplier)
        .expect("valid test costmap");
    build.static_costmap = Some(Arc::new(layer));
}

#[test]
fn static_cost_changes_the_route_when_a_detour_is_cheaper() {
    for config in [cfg(), cfg_compact()] {
        for multiplier in [0.0, 2.0] {
            let mut b = build(64);
            add_cost_layer(&mut b, multiplier, |x, y| {
                if (26..=37).contains(&x) && (16..=25).contains(&y) { 5 } else { 0 }
            });
            let mut core = PlannerCore::new(b, config.clone());
            let (route, _) = core
                .plan(pose(0.425, 1.025, 0.0), pose(2.675, 1.025, 0.0), &AtomicBool::new(false))
                .expect("both routes are reachable");
            let uses_shortcut = route.iter().any(|p| {
                (1.35..1.85).contains(&p.x) && (0.85..1.25).contains(&p.y)
            });
            assert_eq!(uses_shortcut, multiplier == 0.0, "{:?}, {multiplier}", config.solver);
        }
    }
}

#[test]
fn soft_cost_preserves_the_only_passage_and_its_cost_in_local_patches() {
    for config in [cfg(), cfg_compact()] {
        let mut b = corridor(48, 15, 25);
        b.map_penalty = 0.0;
        add_cost_layer(&mut b, 2.0, |x, _| if (17..=22).contains(&x) { 5 } else { 0 });
        let start = pose(0.525, 1.025, 0.0);
        let mut core = PlannerCore::new(b, config);
        let (route, _) = core
            .plan(start, pose(1.975, 1.025, 0.0), &AtomicBool::new(false))
            .expect("the soft-cost strip is passable");
        assert!(route.iter().any(|p| (0.9..1.1).contains(&p.x)));
        core.set_window(start);
        let local = core.local().expect("follow field");
        let (x, y, t) = pose_to_cell(&local.base, 1.025, 1.025, 0.0);
        let state = &local.base.states[local.base.to_index(x, y, t) as usize];
        assert!(state.free);
        assert_eq!(state.penalty, 11 * vi_lib::params::PROB_BASE);
    }
}

#[test]
fn administrative_exclusion_does_not_inflate_wall_costs() {
    for config in [cfg(), cfg_compact()] {
        let mut b = build(48);
        b.map_penalty = 10_000.0;
        b.grid.data[16 * 48 + 24] = 100;
        add_cost_layer(&mut b, 2.0, |x, y| match (x, y) {
            (14, 16) => 255,
            (15, 16) => 5,
            _ => 0,
        });
        let mut core = PlannerCore::new(b, config);
        core.prepare_goal(pose(1.975, 1.325, 0.0), &AtomicBool::new(false)).expect("solve");
        core.set_window(pose(0.925, 0.825, 0.0));
        let local = core.local().expect("follow field");
        let cell = |ix, iy| {
            let x = (f64::from(ix) + 0.5) * RES;
            let y = (f64::from(iy) + 0.5) * RES;
            let (x, y, t) = pose_to_cell(&local.base, x, y, 0.0);
            let state = &local.base.states[local.base.to_index(x, y, t) as usize];
            (state.free, state.penalty / vi_lib::params::PROB_BASE)
        };
        assert!(!cell(14, 16).0);
        assert_eq!(cell(13, 16), (true, 1));
        assert_eq!(cell(15, 16), (true, 11));
        assert_eq!(cell(23, 16), (true, 10_001));
    }
}

#[test]
fn uncertainty_margin_expands_physical_walls_but_not_administrative_exclusions() {
    for mut config in [cfg(), cfg_compact()] {
        config.sigma_margin_gain = 1.0;
        let mut b = build(48);
        b.map_penalty = 10_000.0;
        b.grid.data[16 * 48 + 24] = 100;
        add_cost_layer(&mut b, 0.0, |x, y| if (x, y) == (14, 16) { 255 } else { 0 });
        let mut core = PlannerCore::new(b, config);
        core.prepare_goal(pose(1.975, 1.325, 0.0), &AtomicBool::new(false)).expect("solve");
        core.set_window(pose(0.925, 0.825, 0.0));
        core.inflate_by_sigma(0.15);
        let local = core.local().expect("follow field");
        let penalty = |ix| {
            let (x, y, t) = pose_to_cell(&local.base, (f64::from(ix) + 0.5) * RES, 0.825, 0.0);
            local.base.states[local.base.to_index(x, y, t) as usize].local_penalty
        };
        assert_eq!(penalty(10), 0);
        assert_eq!(penalty(28), 10_000 * vi_lib::params::PROB_BASE);
    }
}

#[test]
fn no_entry_strip_cannot_be_jumped_even_at_zero_multiplier() {
    for mut config in [cfg(), cfg_compact()] {
        config.scan_collision_radius = 0.01;
        let mut b = corridor(48, 15, 25);
        b.map_penalty = 0.0;
        add_cost_layer(&mut b, 0.0, |x, _| if x == 19 { 255 } else { 0 });
        let mut core = PlannerCore::new(b, config);
        let start = pose(0.875, 1.025, 0.0);
        assert!(core.permits_motion(start, 0.05, 0.0));
        assert!(!core.permits_motion(start, 0.2, 0.0));
        assert!(core.plan(start, pose(1.975, 1.025, 0.0), &AtomicBool::new(false)).is_err());
    }
}

/// 全域伝播を不動点まで進める (掃きスレッドの呼び出し規約と同じ:
/// `done` まで繰り返す)。戻り値は消費した呼び出し回数。
fn propagate(core: &mut PlannerCore) -> usize {
    let mut calls = 0;
    while core.is_dirty() {
        core.sweep_global(usize::MAX);
        calls += 1;
        assert!(calls < 100_000, "全域伝播が終わらない");
    }
    calls
}

/// **この機能の本題。** 狭域が注入した local_penalty は、ローカル精密化だけでは
/// ウィンドウ (±1m) の外へ出ない。全域伝播を通して初めて広域の価値関数が動く。
///
/// 通路の真ん中を塞ぎ、ウィンドウの外にある西側のセルの価値を 3 時点で見る:
/// solve 直後 → 局所精密化の後 (変わらない) → 全域伝播の後 (上がる)。
///
/// 伝播 1 回でそのまま不動点まで行くので、2 回目は何もせずに返る (印が落ちている)。
/// かつては地図を丸ごと掃く実装で、1 掃き = 1 パスだったため「1 掃きで +12%、
/// 30 掃きでほぼ収束、Δ=0 まで約 80 掃き」という刻みだった。いまは能動集合が
/// 空になるまでを 1 回と数えるので、刻みではなく到達点を見る。
#[test]
fn local_penalty_reaches_the_global_field_only_after_a_global_sweep() {
    // 通路は iy 20..=30 (0.55m 幅)、ゴールは東の端。
    let mut core = PlannerCore::new(corridor(64, 20, 30), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.8, 1.25, 0.0), &cancel).expect("solve");

    let robot = pose(1.5, 1.25, 0.0); // セル (30, 25)
    // ウィンドウは ±20 セル = 10..=50。西の観測点はその外に取る。
    let west = {
        let vi = core.local().unwrap();
        pose_to_cell(&vi.base, 0.3, 1.25, 0.0) // セル (6, 25)
    };
    let value_at = |core: &PlannerCore, (ix, iy, it): (i32, i32, i32)| {
        let vi = core.local().unwrap();
        vi.base.states[vi.base.to_index(ix, iy, it) as usize].total_cost
    };

    let before = value_at(&core, west);
    assert!(before < MAX_COST, "西の観測点はゴールへ到達可能であること");
    assert!(!core.is_dirty(), "solve 直後は伝播させる仕事が無いこと");

    // 通路の断面を塞ぐ。1 本のビームでは ±2 セルしか立たないので、向きを
    // 振って 0.55m 幅を覆う (set_local_cost はビーム方向を pose の yaw で読む)。
    core.set_window(robot);
    for k in -3..=3 {
        let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.55] };
        core.observe_scan(&scan, pose(robot.x, robot.y, k as f64 * 0.12));
    }
    core.refine_for(Duration::from_secs(5));

    // 局所精密化はウィンドウの外を掃かないので、西側は動いていない。
    assert_eq!(
        value_at(&core, west),
        before,
        "ローカル精密化はウィンドウ (±1m) の外へ伝播しないこと"
    );
    assert!(core.is_dirty(), "狭域が場を動かしたら印が立つこと");

    // 伝播 1 回で広域に届き、そこが不動点であること。
    propagate(&mut core);
    let after = value_at(&core, west);
    assert!(after > before, "全域へ伝播していない: before={before}, after={after}");
    assert!(!core.is_dirty(), "不動点に達したら印は落ちること");

    // 2 回目は何もしない (空回りしていたらここで気づく)。
    assert_eq!(propagate(&mut core), 0, "不動点のあとに掃く仕事は無いこと");
    assert_eq!(value_at(&core, west), after, "2 回目で値が動かないこと");
}

/// 新しい不動点に達したら印が落ちて掃きが止まること (背景スレッドが収束後も
/// CPU を焼き続けないための性質)。上の本題と同じ状況を小さい地図で見る。
#[test]
fn sweeping_stops_once_the_field_settles() {
    let mut core = PlannerCore::new(corridor(24, 8, 14), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(1.0, 0.55, 0.0), &cancel).expect("solve");

    let robot = pose(0.5, 0.55, 0.0);
    core.set_window(robot);
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.3] };
    core.observe_scan(&scan, robot);
    core.refine_for(Duration::from_secs(5));
    assert!(core.is_dirty());

    let calls = propagate(&mut core);
    assert!(!core.is_dirty(), "新しい不動点に達したら印は落ちること");
    assert!(calls > 0, "少なくとも 1 チャンクは掃くこと");
    core.observe_scan(&scan, robot);
    assert!(!core.is_dirty(), "同じ入力の再注入で伝播を再開しないこと");
    core.observe_scan_gated(&scan, robot, 1);
    assert!(core.is_dirty(), "値を反復する前でも入力コストの変更は伝播させること");
}

/// 走行中のスキャンで経路の先のコストが上がっても、次の判断が止まらないこと。
/// 19F 実機では罰則が増えるたびに経路の先の方策が無効化され、`decide` が
/// 1〜2 tick だけ NoAction を返して /cmd_vel_nav が小刻みに止まっていた。
#[test]
fn a_scan_hit_ahead_does_not_stop_the_next_decision() {
    let mut core = PlannerCore::new(corridor(64, 20, 30), cfg());
    core.prepare_goal(pose(2.8, 1.25, 0.0), &AtomicBool::new(false)).expect("solve");
    let robot = pose(1.5, 1.25, 0.0);
    core.set_window(robot);
    assert!(matches!(core.decide(robot), Decision::Action { fw, .. } if fw > 0.0));
    let ahead = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.65] };
    core.observe_scan(&ahead, robot);
    // 全域ワーカーが次の仕事を取り出した直後 (まだ走らせていない) の判断。
    let job = (0..1_000).find_map(|_| core.prepare_global_job(usize::MAX));
    assert!(job.is_some(), "fixture: the global worker must get work");
    let decision = core.decide(robot);
    assert!(matches!(decision, Decision::Action { .. }), "{decision:?}");
}

/// 通路を塞いだ場を、窓ごと動かしてから伝播させる。テストごとに同じ状況を作る。
fn blocked_corridor(size: i32, robot: PoseView) -> PlannerCore {
    let mut core = PlannerCore::new(corridor(size, 20, 30), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.8, 1.25, 0.0), &cancel).expect("solve");
    core.set_window(robot);
    for k in -3..=3 {
        let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.55] };
        core.observe_scan(&scan, pose(robot.x, robot.y, k as f64 * 0.12));
    }
    core.refine_for(Duration::from_secs(5));
    core
}

/// チャンクに切っても伝播の結果は一気に回したときと同じになること
/// (ロックを手放しながら進めるための性質)。
#[test]
fn chunked_sweeping_covers_the_same_cells_as_one_pass() {
    let robot = pose(1.5, 1.25, 0.0);

    let mut whole = blocked_corridor(64, robot);
    assert!(whole.is_dirty(), "掃く仕事がないと比較にならない");
    propagate(&mut whole);

    let mut chunked = blocked_corridor(64, robot);
    let chunks = propagate(&mut chunked);
    assert!(chunks > 1, "刻まずに終わったら「チャンクに切っても」を見ていない");

    let (a, b) = (whole.local().unwrap(), chunked.local().unwrap());
    assert_eq!(
        a.base.states.iter().map(|s| s.total_cost).collect::<Vec<_>>(),
        b.base.states.iter().map(|s| s.total_cost).collect::<Vec<_>>(),
        "チャンクに切っても伝播の結果は変わらないこと"
    );
}

/// **能動集合であることの本題**: 1 回の伝播の仕事量が、**実際に値が動いたセル数**に
/// 比例すること (地図の広さではなく)。
///
/// かつてここは地図を丸ごと Gauss–Seidel していて、窓ひとつぶんの変化にも毎回
/// nx·ny·nθ 状態を掃き、しかも不動点まで数十周した。いまは値が動いたセルを遷移の
/// 届く距離だけ膨張させた範囲しか掃かない。
///
/// 見るのは絶対量ではなく**比**。「影響範囲が狭ければ安い」は地図とシナリオ次第で
/// (開けた地図でゴール手前を塞げば影響範囲は地図の大半になる)、比のほうが実装の
/// 性質そのものを表す。実測 (この地図): 64/96/128 角で 1 セルあたり 13.9 / 11.3 /
/// 11.1 訪問 — 地図が 4 倍になっても比は動かない。上限 30 はその倍以上の余裕で、
/// 「全域を毎ラウンド掃く」実装に戻ったら (比が周回数まで跳ねて) 落ちる。
#[test]
fn a_propagation_costs_in_proportion_to_what_actually_changed() {
    for size in [64, 128] {
        let mut core = PlannerCore::new(build(size), cfg());
        let cancel = AtomicBool::new(false);
        core.prepare_goal(pose(0.5, 0.5, 0.0), &cancel).expect("solve");

        let robot = pose(1.5, 1.5, 0.0);
        core.set_window(robot);
        for k in -3..=3 {
            let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.4] };
            core.observe_scan(&scan, pose(robot.x, robot.y, k as f64 * 0.12));
        }
        core.refine_for(Duration::from_secs(5));
        assert!(core.is_dirty(), "狭域が場を動かしていないと何も測れない");

        let before = dense_values(&core);
        propagate(&mut core);
        let after = dense_values(&core);
        let (visits, unit) = core.sweep_work();
        assert_eq!(unit, "cells", "密経路の単位はセル");

        let (nx, ny, nt) = {
            let vi = core.local().unwrap();
            let b = &vi.base;
            (b.cell_num_x as usize, b.cell_num_y as usize, b.cell_num_t as usize)
        };
        // 値が動いた 2D セル数 (θ 層はまとめて 1 セルと数える = 訪問の単位に合わせる)。
        let moved = (0..nx * ny)
            .filter(|c| (0..nt).any(|t| before[c * nt + t] != after[c * nt + t]))
            .count();
        assert!(moved > 0, "[{size}] 何も動いていないなら比が測れない");
        assert!(moved < nx * ny, "[{size}] 地図が丸ごと動いたら「影響範囲」の話にならない");
        assert!(
            visits < moved * 30,
            "[{size}] 動いた {moved} セルに対して訪問が {visits} — 能動集合が効いていない"
        );
    }
}

/// 修復を待ち行列が空になるまで進める。戻り値は消費したタイル訪問数。
fn repair_until_settled(core: &mut PlannerCore, max_visits: usize) -> usize {
    let mut visits = 0;
    while core.is_dirty() && visits < max_visits {
        core.sweep_global(usize::MAX);
        visits += 1;
    }
    assert!(!core.is_dirty(), "{max_visits} 訪問では修復が終わらない");
    visits
}

/// **タイル修復の本題。** compact の全域伝播が、密経路の全域掃きと**同じ**場に
/// 落ち着くこと。
///
/// 通路を塞ぎ、ウィンドウ (±1m) の外にある西側のセルで比べる。ここは
/// `commit_window` が届かない場所なので、値が一致するのはタイル修復が伝播を
/// 担っているときだけ。両者とも Δ=0 まで回してから比べる (同じ Bellman 作用素の
/// 不動点は 1 つなので、掃き順が違っても同じ値になる)。
#[test]
fn compact_global_propagation_matches_the_dense_global_sweep() {
    let goal = pose(2.8, 1.25, 0.0);
    let robot = pose(1.5, 1.25, 0.0);
    let cancel = AtomicBool::new(false);
    // 通路の断面を塞ぐスキャン (1 ビームでは ±2 セルしか立たないので向きを振る)。
    let block = |core: &mut PlannerCore| {
        core.set_window(robot);
        for k in -3..=3 {
            let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.55] };
            core.observe_scan(&scan, pose(robot.x, robot.y, k as f64 * 0.12));
        }
        core.refine_for(Duration::from_secs(5));
    };

    let mut dense = PlannerCore::new(corridor(64, 20, 30), cfg());
    dense.prepare_goal(goal, &cancel).expect("dense solve");
    // ウィンドウは ±20 セル = 10..=50。西の観測点はその外に取る。
    let west = {
        let vi = dense.local().unwrap();
        pose_to_cell(&vi.base, 0.3, 1.25, 0.0) // セル (6, 25)
    };
    let before = {
        let vi = dense.local().unwrap();
        vi.base.states[vi.base.to_index(west.0, west.1, west.2) as usize].total_cost
    };
    block(&mut dense);
    let mut sweeps = 0;
    while dense.is_dirty() && sweeps < 400 {
        if dense.sweep_global(usize::MAX).1 {
            sweeps += 1;
        }
    }
    assert!(!dense.is_dirty(), "密経路が収束すること");
    let dense_value = {
        let vi = dense.local().unwrap();
        vi.base.states[vi.base.to_index(west.0, west.1, west.2) as usize].total_cost
    };
    assert!(dense_value > before, "塞いだら西側の値は上がること");

    let mut compact = PlannerCore::new(corridor(64, 20, 30), cfg_compact());
    compact.prepare_goal(goal, &cancel).expect("compact solve");
    block(&mut compact);
    assert!(compact.is_dirty(), "窓を書き戻したら伝播の仕事が積まれること");
    let visits = repair_until_settled(&mut compact, 8_000);
    let compact_value = {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = compact.cached.as_ref() else {
            panic!("compact field expected");
        };
        f.sink.read(f.orig(west.0, west.1, west.2)).0
    };

    assert_eq!(
        compact_value, dense_value,
        "ウィンドウの外 (セル {},{},{}) で密の全域掃きと同じ値になること \
         (タイル訪問 {visits} 回 / 密は {sweeps} 掃き)",
        west.0, west.1, west.2
    );
}

/// 通路を**幅いっぱい**に塞いだら、遠方 (窓の外) の値がその分だけ上がること。
///
/// 上のパリティ試験は「compact が密と同じ不動点に落ちる」ことしか見ていない。
/// 実機で確かめたいのはその手前の「不動点が実用的な量だけ動く」ほうなので、
/// 追従 1 tick + 修復数枚を交互に回す (掃きスレッドの duty そのもの) 形で
/// 遠方の値を追う。実測 13 → 122 ステップ、330 ラウンド (= 33 秒相当) /
/// タイル訪問 991 回で落ち着く。方策を無効化しないので、上がった値は
/// 探きのたびに少しずつ (1 ラウンド約 0.4 ステップ) 上がる。
///
/// **塞ぎ方で桁が変わる**。通路の一部だけを塞ぐと迂回できてしまい遠方の値は
/// ほとんど動かない (別測定: 幅 2m の通路を幅 0.4m だけ塞いで +0.75 ステップ
/// = `cost_drawing_threshold: 60` の色 1 段ぶん)。効いていないように見えても
/// たいていはこれで、伝播の不具合ではない。
#[test]
fn a_full_width_block_raises_the_value_far_outside_the_window() {
    const N: i32 = 100;
    let mut core = PlannerCore::new(corridor(N, 30, 50), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(4.5, 2.0, 0.0), &cancel).expect("solve");

    let robot = pose(3.0, 2.0, 0.0);
    // 遠方の観測点はロボットの 2.5m 西 = 窓 (±1m = ±20 セル) の 30 セル外。
    let (fx, fy) = (10i32, 40i32);
    let read = |core: &PlannerCore| {
        let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
            panic!("compact field expected");
        };
        f.sink.read(f.orig(fx, fy, 0)).0
    };
    let before = read(&core);

    // x = 3.55 の縦線を通路幅いっぱいに塗る。
    let inc = 0.05;
    let a0 = -0.9;
    let ranges: Vec<f64> = (0..37).map(|i| 0.55 / (a0 + inc * i as f64).cos()).collect();
    let scan = LaserScan { angle_min: a0, angle_increment: inc, ranges };

    let mut visits = 0usize;
    let mut settled = None;
    for round in 0..400 {
        core.set_window(robot);
        core.observe_scan(&scan, robot);
        core.refine_for(Duration::from_secs(5));
        // 掃きスレッドの 1 周期ぶん (budget 20ms / idle 60ms で数枚)。
        for _ in 0..3 {
            if !core.is_dirty() {
                break;
            }
            core.sweep_global(usize::MAX);
            visits += 1;
        }
        if !core.is_dirty() {
            settled = Some(round);
            break;
        }
    }
    let after = read(&core);
    let steps = |v: u64| v / 262144;
    assert!(
        settled.is_some(),
        "400 ラウンド (= 40 秒相当) で伝播が落ち着くこと (訪問 {visits} 回)"
    );
    // 塞ぎの penalty (2048 ステップ) を丸ごと払うわけではない — 帯の縁を
    // かすめる経路が残るので、その差額ぶんだけ上がる。
    assert!(
        steps(after) >= steps(before) + 10,
        "遠方の値が実用的な量だけ上がること ({} -> {} ステップ、{settled:?} ラウンド / 訪問 {visits} 回)",
        steps(before),
        steps(after),
    );
}

/// 修復と追従パッチが互いを上書きし合って**終わらなくならない**こと。
///
/// パッチは sink の写しを凍結して持っているので、修復がその footprint を
/// 書き換えたら無効化して起こし直させる必要がある。しないと「パッチが古い
/// 凍結値から計算 → `commit_window` が書き戻す → 修復がまた直す」で
/// `is_dirty` が永久に落ちない (値はどちらも正しいので、症状は掃きが
/// 終わらないことだけ = 気付きにくい)。
///
/// 追従 1 tick と修復の空になるまでを交互に回し、数ラウンドで「追従 tick が
/// 何も動かさない」ところへ落ち着くのを見る。
#[test]
fn compact_repair_and_the_follow_patch_settle_together() {
    let mut core = PlannerCore::new(corridor(64, 20, 30), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.8, 1.25, 0.0), &cancel).expect("solve");

    let robot = pose(1.5, 1.25, 0.0);
    core.set_window(robot);
    for k in -3..=3 {
        let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.55] };
        core.observe_scan(&scan, pose(robot.x, robot.y, k as f64 * 0.12));
    }
    core.refine_for(Duration::from_secs(5));

    let mut rounds = 0;
    let quiet = loop {
        repair_until_settled(&mut core, 8_000);
        // 追従 1 tick 相当 (置き直しが要ればここで起き直す)。
        core.set_window(robot);
        core.refine_for(Duration::from_secs(5));
        rounds += 1;
        if !core.is_dirty() {
            break true;
        }
        if rounds >= 8 {
            break false;
        }
    };
    assert!(quiet, "追従 tick と修復が同じ不動点に落ち着くこと ({rounds} ラウンド回した)");
}

/// 修復タイルの halo が遷移の届く距離をちゃんと覆っていること (足りないと
/// interior の縁だけが MAX_COST を見て値が静かにずれる)、および halo に対して
/// 割の合う interior になっていること。
#[test]
fn repair_tile_geometry_covers_the_transition_reach() {
    let b = build(64);
    let patch = new_patch(&b).expect("patch");
    let r = new_repair(&b, patch.reach).expect("repair tile");
    assert_eq!(r.halo, patch.reach.max(1), "halo は遷移到達距離そのもの");
    assert!(r.halo >= transition_reach(&r.vi), "halo が凍結境界として足りること");
    assert!(r.interior >= r.halo, "interior が halo を下回らないこと");
    assert_eq!(r.vi.cell_num_x, r.interior + 2 * r.halo);
    // タイル格子は地図を覆い切ること。
    assert!(r.tnx * r.interior >= b.grid.width);
    assert!(r.tny * r.interior >= b.grid.height);
}

/// ゴールを解き直したら待ち行列も空にすること (前のゴールの場を修復しても
/// 意味がない。密経路の `dirty` を落とすのと同じ寿命)。
#[test]
fn resolving_a_new_goal_clears_the_repair_queue() {
    let mut core = PlannerCore::new(build(64), cfg_compact());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.5, 1.0, 0.0), &cancel).expect("solve");

    let robot = pose(1.0, 1.0, 0.0);
    core.set_window(robot);
    let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.5] };
    core.observe_scan(&scan, robot);
    core.refine_passes(5);
    assert!(!core.repair.as_ref().unwrap().queue.is_empty(), "伝播の仕事が積まれること");

    core.prepare_goal(pose(0.5, 2.5, 0.0), &cancel).expect("re-solve");
    assert!(core.repair.as_ref().unwrap().queue.is_empty());
    assert!(!core.is_dirty());
}

/// `global_sweep: false` なら修復タイル (数 MB) を確保しないこと。
#[test]
fn repair_tile_is_not_allocated_when_the_sweep_is_off() {
    let mut cfg = cfg_compact();
    cfg.global_sweep = false;
    let mut core = PlannerCore::new(build(64), cfg);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    assert!(core.repair.is_none());

    // 掃きを呼んでも何もせず、印だけ落として返ること (呼び出し側が空回りしない)。
    core.dirty = true;
    assert_eq!(core.sweep_global(usize::MAX), (0, true));
    assert!(!core.is_dirty());
}

/// ゴールを解き直したら印は持ち越さないこと (最初の 1 掃きが無駄に回らない)。
#[test]
fn resolving_a_new_goal_clears_the_pending_propagation() {
    let mut core = PlannerCore::new(build(48), cfg());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(pose(2.0, 2.0, 0.0), &cancel).expect("solve");
    core.dirty = true;
    core.prepare_goal(pose(0.5, 0.5, 0.0), &cancel).expect("re-solve");
    assert!(!core.is_dirty());
}

// ──────────────────────────────────────────────────────────────────────────────
// ウェイポイントの先読み (core::prefetch)
//
// ワーカーは別スレッドで走るが、`adopt` が「解き終わるまで待つ」ので待ち合わせは
// 要らない (sleep で同期するテストにはしない)。
// ──────────────────────────────────────────────────────────────────────────────

/// 先読みの本題: 2 点目の solve が**走行中に済んでいる**こと。
/// 巡回で点が変わるたびに止まっていた solve 1 回ぶんがこれで消える。
#[test]
fn the_next_waypoint_is_adopted_without_solving_again() {
    let wps = vec![pose(1.0, 1.0, 0.0), pose(2.0, 2.0, 0.0)];
    let pf = Prefetcher::spawn(build(64), cfg());
    pf.set_waypoints(wps.clone());
    let mut core = PlannerCore::new(build(64), cfg()).with_prefetch(pf);
    let cancel = AtomicBool::new(false);

    // 1 点目。先読みはまだ何も持っていないので自分で解く。解き終わった時点で
    // 2 点目が注文される。
    let s1 = core.prepare_goal(wps[0], &cancel).expect("solve the first waypoint");
    assert!(s1.solved_now && s1.iters > 0 && !s1.adopted);

    // 2 点目。先読みワーカーが解いた場をそのまま受け取る (この呼び出しは
    // 1 イテレーションも回さない)。
    let s2 = core.prepare_goal(wps[1], &cancel).expect("adopt the second waypoint");
    assert!(s2.adopted, "2 点目は先読みから受け取ること");
    assert_eq!(s2.iters, 0, "solve は先読みワーカーが済ませているはず");
    assert!(s2.solved_now, "場が入れ替わったのはキャッシュヒットではない");
    assert!(core.is_cached_goal(wps[1]));
}

#[test]
fn a_ready_dense_prefetch_is_adopted_even_when_cancelled() {
    let previous = pose(0.5, 0.5, 0.0);
    let goal = pose(1.0, 1.0, 0.0);
    let pf = Prefetcher::spawn(build(32), cfg());
    pf.set_waypoints(vec![previous, goal]);
    let mut core = PlannerCore::new(build(32), cfg()).with_prefetch(pf.clone());
    core.prepare_goal(previous, &AtomicBool::new(false)).expect("prepare previous goal");
    pf.wait_until_ready();

    let stats = core.prepare_goal(goal, &AtomicBool::new(true)).expect("adopt the ready field");

    assert!(stats.adopted && core.is_cached_goal(goal));
}

#[test]
fn compact_prefetch_hands_off_a_reachable_field_before_convergence() {
    let previous = pose(4.0, 4.0, 0.0);
    let goal = pose(1.0, 1.0, 0.0);
    let cancel = AtomicBool::new(false);
    let mut full = PlannerCore::new(build(128), cfg_compact());
    full.plan(previous, goal, &cancel).expect("full plan");

    let mut core = PlannerCore::new(build(128), cfg_early_compact());
    core.prepare_goal(previous, &cancel).expect("solve the previous waypoint");
    let pf = Prefetcher::spawn(build(128), cfg_compact());
    pf.set_waypoints(vec![previous, goal]);
    let mut core = core.with_prefetch(pf);
    core.request_next(previous);

    let (path, stats) = core.plan(previous, goal, &cancel).expect("adopt and plan");

    assert!(stats.adopted && stats.partial, "expected a partial prefetch, got {stats:?}");
    assert!(path.len() > 2);
    let far = pose(6.0, 6.0, 0.0);
    assert_eq!(compact_value_at(&core, far), MAX_COST);
    assert!(compact_value_at(&full, far) < MAX_COST);
    finish_in_background(&mut core, 100_000);
    assert!(!core.is_partial());
    assert_eq!(compact_values(&core), compact_values(&full));
}

/// 受け取った場が「自分で解いた場」と同じに扱われること。とくに compact の
/// 追従パッチは solve の中ではなく外で作るようにしてあるので、**1 点目から
/// 受け取っても**追従できる (パッチが無いと decide は NoAction しか返さない)。
#[test]
fn a_goal_adopted_as_the_first_one_can_still_be_followed() {
    let wps = vec![pose(1.0, 1.0, 0.0), pose(2.0, 2.0, 0.0)];
    let pf = Prefetcher::spawn(build(64), cfg_compact());
    pf.set_waypoints(wps.clone());
    let cancel = AtomicBool::new(false);

    // 注文だけさせる核 (ここでは 1 点目を解く)。
    let mut warm = PlannerCore::new(build(64), cfg_compact()).with_prefetch(pf.clone());
    warm.prepare_goal(wps[0], &cancel).expect("solve the first waypoint");

    // まっさらな核が 2 点目を受け取る = solve を一度も通らない。
    let mut fresh = PlannerCore::new(build(64), cfg_compact()).with_prefetch(pf);
    let s = fresh.prepare_goal(wps[1], &cancel).expect("adopt");
    assert!(s.adopted);
    assert!(fresh.patch.is_some(), "solve を通らなくても追従パッチは要る");
    assert!(fresh.repair.is_some(), "全域伝播の作業場も同じ");
    assert!(!fresh.is_dirty());

    let start = pose(1.0, 1.0, 0.0);
    fresh.set_window(start);
    assert!(
        matches!(fresh.decide(start), Decision::Action { .. }),
        "受け取った場の上で方策が読めること"
    );
}

/// 並びに無いゴールが来たら、先読みを待たずに自分で解くこと (待つと、巡回の
/// 途中に単発ゴールを 1 つ挟んだだけで先読み 1 回ぶん止まる)。
#[test]
fn a_goal_outside_the_list_is_solved_without_waiting_for_the_prefetch() {
    let wps = vec![pose(1.0, 1.0, 0.0), pose(2.0, 2.0, 0.0)];
    let pf = Prefetcher::spawn(build(64), cfg());
    pf.set_waypoints(wps.clone());
    let mut core = PlannerCore::new(build(64), cfg()).with_prefetch(pf);
    let cancel = AtomicBool::new(false);
    core.prepare_goal(wps[0], &cancel).expect("solve the first waypoint");

    // 2 点目を先読みしている最中に、並びに無いゴールが来る。
    let elsewhere = pose(0.5, 2.5, 0.0);
    let s = core.prepare_goal(elsewhere, &cancel).expect("solve");
    assert!(!s.adopted, "別ゴールの先読みを受け取ってはいけない");
    assert!(s.iters > 0, "自分で解くこと");
    assert!(core.is_cached_goal(elsewhere));
}

/// 巡回中の「いまの点」を計画し直しても、次の点の先読みは走り続けること。
///
/// BT は追従中も 1Hz で `compute_path_to_pose` を投げ直し、復帰行動でも同じ点を
/// 計画し直す。ここで先読みが取り消されると、次の点に着いたときに solve が丸ごと
/// 1 回走る = この機能が消したはずの停止がそのまま戻る。取り消しが起きないのは
/// 同じ点ならキャッシュヒットで `adopt` まで来ないからで、`adopt` の doc に書いた
/// 「進行中の先読みは常にキャッシュ中のゴールの次」という対応がその根拠。
#[test]
fn replanning_the_current_goal_leaves_the_prefetch_running() {
    let wps = vec![pose(1.0, 1.0, 0.0), pose(2.0, 2.0, 0.0)];
    let pf = Prefetcher::spawn(build(64), cfg());
    pf.set_waypoints(wps.clone());
    let mut core = PlannerCore::new(build(64), cfg()).with_prefetch(pf.clone());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(wps[0], &cancel).expect("solve the first waypoint");

    // BT のリプラン相当。キャッシュヒットなので solve もしない。
    let again = core.prepare_goal(wps[0], &cancel).expect("replan");
    assert!(!again.solved_now && !again.adopted);

    // 2 点目の先読みは生きたまま (注文中か、もう解けているか)。
    let alive = pf.pending().is_some()
        || core.prepare_goal(wps[1], &cancel).expect("adopt").adopted;
    assert!(alive, "いまの点を計画し直しただけで次の点の先読みを捨ててはいけない");
}

/// 最後の点まで来たら注文しない (並びの外を勝手に解かない)。
#[test]
fn the_last_waypoint_does_not_queue_another_prefetch() {
    let wps = vec![pose(1.0, 1.0, 0.0)];
    let pf = Prefetcher::spawn(build(64), cfg());
    pf.set_waypoints(wps.clone());
    let mut core = PlannerCore::new(build(64), cfg()).with_prefetch(pf.clone());
    let cancel = AtomicBool::new(false);
    core.prepare_goal(wps[0], &cancel).expect("solve");
    assert!(pf.pending().is_none(), "最後の点の次は無い");
}

/// 先読みは価値関数を 2 つ同時に生かす。compact の確定出力は solve ごとに
/// 別ディレクトリへ置くこと — 固定ファイル名のままだと、後から解くほうが
/// `truncate` で先の場のファイルを潰す (mmap 中に長さが変わる)。
#[test]
fn two_live_compact_fields_never_share_a_sink_directory() {
    let dir = std::env::temp_dir().join("vi_planner_sink_gen_test");
    let _ = std::fs::remove_dir_all(&dir);
    let gen = Arc::new(AtomicU64::new(0));
    let cfg_gen = || PlanConfig {
        compact_sink_dir: Some(dir.clone()),
        compact_sink_gen: Some(Arc::clone(&gen)),
        ..cfg_compact()
    };
    let cancel = AtomicBool::new(false);

    let mut a = PlannerCore::new(build(48), cfg_gen());
    a.prepare_goal(pose(1.0, 1.0, 0.0), &cancel).expect("solve a");
    let before = a.value_grid(60).expect("grid a");

    // 2 本目。ここで a の sink を潰すようだと、先読みは使いものにならない。
    let mut b = PlannerCore::new(build(48), cfg_gen());
    b.prepare_goal(pose(2.0, 0.5, 0.0), &cancel).expect("solve b");

    assert_eq!(before.data, a.value_grid(60).expect("grid a again").data, "a の場が無傷であること");
    let gens = std::fs::read_dir(&dir)
        .expect("sink dir")
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("gen"))
        .count();
    assert_eq!(gens, 2, "solve ごとに 1 つ");

    drop(a);
    drop(b);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `main.rs` は核を `Arc<Mutex<PlannerCore>>` にしてスレッドへ配る。**その形は
/// ホストでは組めない** (rclrs が colcon 経由でしかリンクしない) ので、必要な
/// 境界だけここで固定する。先読みを足したときに壊れるならこのテストで落ちる。
#[test]
fn the_core_and_the_prefetcher_cross_threads() {
    fn send<T: Send>() {}
    fn send_sync<T: Send + Sync>() {}
    // `Mutex<T>: Sync` は `T: Send` で足りる。核そのものは Sync ではない
    // (sink が `dyn CompactSink + Send` なので) — 共有はロック越しだけ。
    send::<PlannerCore>();
    // 先読みの取っ手は核の中に入ったまま別スレッドへ渡るので、両方が要る。
    send_sync::<Prefetcher>();
}

// manager の checkout / compute / commit を、順序を固定して交差させる。
fn managed_field(compact: bool) -> PlannerCore {
    managed_field_scaled(compact, 1)
}

fn managed_field_scaled(compact: bool, scale: i32) -> PlannerCore {
    let mut b = build(32 * scale);
    b.grid.resolution = 0.1 / scale as f64;
    b.grid = vi_lib::bridge::downsample_occupancy(&b.grid, scale);
    b.theta_cell_num = 8;
    // このフィクスチャではゴール圏の外まで値が伝播する必要がある。
    b.goal_margin_radius = 0.35;
    b.actions = vec![
        Action::new("forward", 0.2, 0.0, 0),
        Action::new("back", -0.1, 0.0, 1),
        Action::new("left", 0.0, 45.0, 2),
        Action::new("right", 0.0, -45.0, 3),
    ];
    b.local_xy_range = 0.3;
    b.local_shape.range_m = 0.3;
    b.repair_interior_cells = 4;
    let config = if compact { cfg_compact() } else { cfg() };
    let mut core = PlannerCore::new(b, config);
    core.prepare_goal(pose(2.8, 1.6, 0.0), &AtomicBool::new(false)).expect("solve");
    core.set_window(pose(1.6, 1.6, 0.0));
    core.observe_scan(
        &LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.2] },
        pose(1.6, 1.6, 0.0),
    );
    core.refine_passes(4);
    assert!(core.is_dirty(), "the scan must create propagation work");
    core
}

fn managed_values(core: &PlannerCore) -> Vec<u64> {
    match &core.cached.as_ref().expect("field").field {
        Field::Dense(_) => dense_values(core),
        Field::Compact(_) => compact_values(core),
    }
}

fn owned_values(core: &PlannerCore) -> Vec<u64> {
    let vi = core.local().expect("local window");
    vi.base.states.iter()
        .filter(|s| vi.in_local_area(s.ix, s.iy))
        .map(|s| s.total_cost)
        .collect()
}

#[test]
fn global_jobs_leave_the_core_available_for_local_control() {
    use std::sync::mpsc;
    for compact in [false, true] {
        let core = Arc::new(Mutex::new(managed_field(compact)));
        let mut job = lock(&core).prepare_global_job(128).expect("global work");
        let (started, ready) = mpsc::sync_channel(1);
        let (resume, gate) = mpsc::sync_channel(1);
        let (finished, result) = mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            started.send(()).expect("announce job");
            gate.recv().expect("release worker");
            job.run();
            finished.send(job).expect("return job");
        });
        ready.recv_timeout(Duration::from_secs(10)).expect("worker started");
        let decision = try_lock(&core).map(|mut c| {
            c.set_window(pose(1.6, 1.6, 0.0));
            c.refine_passes(4);
            c.decide(pose(1.6, 1.6, 0.0))
        });
        // 判定前に解放し、失敗時にも worker が待ち続けないようにする。
        resume.send(()).expect("resume");
        let job = result.recv_timeout(Duration::from_secs(10)).expect("worker finished");
        worker.join().expect("worker");
        assert!(decision.is_some(), "global computation must not own the core lock");
        lock(&core).commit_global_job(job);
    }
}

#[test]
fn obsolete_global_jobs_cannot_modify_a_replacement_goal() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut job = core.prepare_global_job(128).expect("global work");
        let cancel = AtomicBool::new(false);
        core.prepare_goal(pose(0.4, 1.6, 0.0), &cancel).expect("replacement");
        // 座標が元に戻っても、以前の場に対する結果を使ってはいけない。
        core.prepare_goal(pose(2.8, 1.6, 0.0), &cancel).expect("new field at old goal");
        let expected = managed_values(&core);
        job.run();
        core.commit_global_job(job);
        assert_eq!(managed_values(&core), expected, "old goal epoch was committed");
        assert!(!core.is_dirty(), "obsolete work must not dirty the new field");
    }
}

#[test]
fn a_new_local_owner_is_protected_from_an_outstanding_global_job() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut changed_job = false;
        for _ in 0..64 {
            let mut job = core.prepare_global_job(usize::MAX).expect("global work");
            let old_owner = core.claim_local();
            let owner = core.claim_local();
            core.release_local(old_owner);
            // 窓を広げて、取り出し済みの仕事を狭域へ移す。値は変更しないので、
            // 入力競合チェックではなく担当の保護が効いていることを確かめる。
            core.local_mut().expect("window").set_local_xy_range(10.0);
            core.set_window(pose(1.6, 1.6, 0.0));
            let expected = owned_values(&core);
            job.run();
            let (delta, _) = core.commit_global_job(job);
            assert_eq!(owned_values(&core), expected, "global result overwrote the new owner");
            core.release_local(owner);
            if delta > 0 {
                changed_job = true;
                break;
            }
        }
        assert!(changed_job, "exercise a job that would change its assigned cells");
        finish_in_background(&mut core, 100_000);
        assert!(!core.is_dirty(), "released local work must return to global scheduling");
    }
}

#[test]
fn invalidations_received_during_global_work_are_not_lost() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut expected = managed_field(compact);
        let mut job = core.prepare_global_job(128).expect("global work");
        for c in [&mut core, &mut expected] {
            c.set_window(pose(1.2, 1.6, 0.0));
            c.observe_scan(
                &LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.2] },
                pose(1.2, 1.6, 0.0),
            );
            c.refine_passes(4);
        }
        job.run();
        core.commit_global_job(job);
        finish_in_background(&mut core, 100_000);
        finish_in_background(&mut expected, 100_000);
        assert_eq!(
            managed_values(&core), managed_values(&expected),
            "an invalidation arriving after checkout was dropped",
        );
    }
}

#[test]
fn local_and_global_owners_settle_to_the_shared_field() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut expected = managed_field(compact);
        finish_in_background(&mut expected, 100_000);
        let owner = core.claim_local();
        for _ in 0..100_000 {
            core.set_window(pose(1.6, 1.6, 0.0));
            core.refine_passes(4);
            if let Some(mut job) = core.prepare_global_job(128) {
                assert!(core.is_dirty(), "a dispatched job is still outstanding work");
                job.run();
                core.commit_global_job(job);
            }
            if !core.is_dirty() {
                break;
            }
        }
        assert!(!core.is_dirty(), "local-owned work prevented convergence");
        assert_eq!(managed_values(&core), managed_values(&expected));
        core.release_local(owner);
    }
}

#[test]
fn parallel_local_jobs_settle_to_the_shared_field() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut expected = managed_field(compact);
        finish_in_background(&mut expected, 100_000);
        core.claim_local();
        for _ in 0..100_000 {
            let mut local = core.prepare_local_job().expect("local pass");
            local.run_parallel(4).expect("parallel pass");
            assert!(core.commit_local_job(local).is_some());
            if let Some(mut global) = core.prepare_global_job(128) {
                global.run();
                core.commit_global_job(global);
            }
            if !core.is_dirty() {
                break;
            }
        }
        assert!(!core.is_dirty(), "parallel passes did not converge");
        assert_eq!(managed_values(&core), managed_values(&expected));
    }
}

#[test]
fn local_jobs_leave_the_core_available_for_global_work_and_scan_updates() {
    use std::sync::mpsc;
    for compact in [false, true] {
        let mut c = managed_field(compact);
        c.claim_local();
        let core = Arc::new(Mutex::new(c));
        let mut local = lock(&core).prepare_local_job().expect("local work");
        let (resume, gate) = mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            gate.recv_timeout(Duration::from_secs(10)).expect("release local worker");
            local.run_parallel(4).expect("parallel local pass");
            local
        });
        let global = try_lock(&core).map(|mut c| {
            c.set_window(pose(1.6, 1.6, 0.0));
            c.prepare_global_job(128)
        });
        resume.send(()).expect("resume");
        let local = worker.join().expect("local worker");
        let mut global = global.expect("local job must not hold the core lock").expect("global work");
        global.run();
        let mut c = lock(&core);
        c.commit_global_job(global);
        assert!(c.commit_local_job(local).is_some());
    }
}

#[test]
fn local_jobs_reject_goal_window_scan_and_owner_changes() {
    for compact in [false, true] {
        for change in 0..4 {
            let mut core = managed_field(compact);
            let owner = core.claim_local();
            let mut job = core.prepare_local_job().expect("local work");
            assert!(core.prepare_local_job().is_none(), "only one checkout per owner");
            let mut successor = None;
            match change {
                0 => {
                    let cancel = AtomicBool::new(false);
                    core.prepare_goal(pose(0.4, 1.6, 0.0), &cancel).expect("new goal");
                    core.prepare_goal(pose(2.8, 1.6, 0.0), &cancel).expect("goal ABA");
                }
                1 => {
                    core.set_window(pose(0.4, 0.4, 0.0));
                    core.set_window(pose(1.6, 1.6, 0.0));
                }
                2 => core.observe_scan(
                    &LaserScan { angle_min: 1.57, angle_increment: 0.0, ranges: vec![0.2] },
                    pose(1.6, 1.6, 0.0),
                ),
                _ => {
                    core.claim_local();
                    core.release_local(owner);
                    successor = Some(core.prepare_local_job().expect("successor owns the window"));
                }
            }
            let values = managed_values(&core);
            let inputs = core.local_inputs();
            job.run_parallel(4).expect("parallel local pass");
            assert_eq!(core.commit_local_job(job), None, "change {change}, compact {compact}");
            assert_eq!(managed_values(&core), values);
            assert_eq!(core.local_inputs(), inputs);
            if let Some(mut next) = successor {
                assert!(core.prepare_local_job().is_none(), "stale commit cannot clear successor");
                next.run();
                assert!(core.commit_local_job(next).is_some());
            }
        }
    }
}

#[test]
fn identical_window_and_scan_inputs_do_not_starve_local_jobs() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        core.claim_local();
        let scan = LaserScan { angle_min: 0.0, angle_increment: 0.0, ranges: vec![0.2] };
        for _ in 0..4 {
            let mut job = core.prepare_local_job().expect("local work");
            let before = core.local_inputs();
            core.set_window(pose(1.6, 1.6, 0.0));
            core.observe_scan(&scan, pose(1.6, 1.6, 0.0));
            assert_eq!(core.local_inputs(), before, "identical scan fixture");
            job.run();
            assert!(core.commit_local_job(job).is_some(), "unchanged inputs must commit");
        }
    }
}

#[test]
fn local_jobs_preserve_shaped_masks_and_match_synchronous_refinement() {
    for compact in [false, true] {
        for shape in [LocalShape::Square, LocalShape::Circle, LocalShape::Ellipse, LocalShape::Capsule] {
            let mut core = managed_field(compact);
            let mut expected = managed_field(compact);
            for c in [&mut core, &mut expected] {
                c.local_mut().expect("local").set_local_shape(LocalShapeConfig {
                    shape, range_m: 0.3, lat_m: 0.2, ..Default::default()
                });
                c.set_window(pose(1.6, 1.6, 0.7));
            }
            core.claim_local();
            let mut job = core.prepare_local_job().expect("local work");
            job.run();
            assert!(core.commit_local_job(job).is_some());
            expected.refine_passes(1);
            assert_eq!(managed_values(&core), managed_values(&expected), "{shape:?}");
        }
    }
}

#[test]
fn released_local_jobs_return_unfinished_cells_to_global_work() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut expected = managed_field(compact);
        finish_in_background(&mut expected, 100_000);
        let owner = core.claim_local();
        let mut job = core.prepare_local_job().expect("local work");
        core.release_local(owner);
        assert!(core.prepare_local_job().is_none());
        job.run();
        assert_eq!(core.commit_local_job(job), None);
        finish_in_background(&mut core, 100_000);
        assert_eq!(managed_values(&core), managed_values(&expected));
    }
}

#[test]
fn changed_boundary_accepts_local_progress_without_certifying_old_inputs() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        finish_in_background(&mut core, 100_000);
        core.claim_local();
        let mut pass = core.prepare_local_job().expect("local work");
        pass.run();
        assert_eq!(core.commit_local_job(pass), Some(0));
        assert!(core.restart_global_check());
        // Damage an unowned column. The global worker will repair it while a
        // zero-delta local pass is outstanding; any global change revokes its
        // boundary certificate, even when that change is outside the halo.
        match &mut core.cached.as_mut().expect("field").field {
            Field::Dense(vi) => {
                for t in 0..vi.base.cell_num_t {
                    let i = vi.base.to_index(2, 2, t) as usize;
                    vi.base.states[i].total_cost = MAX_COST;
                    vi.base.states[i].optimal_action = None;
                }
            }
            Field::Compact(f) => {
                let nt = f.cell_num.2 as usize;
                f.sink.write_column(f.orig(2, 2, 0), &vec![MAX_COST; nt], &vec![-1; nt]);
            }
        }
        let mut local = core.prepare_local_job().expect("local work");
        local.run();
        let before = managed_values(&core);
        let mut exercised = false;
        for _ in 0..1000 {
            let Some(mut global) = core.prepare_global_job(128) else { break };
            global.run();
            core.commit_global_job(global);
            if managed_values(&core) != before {
                exercised = true;
                break;
            }
        }
        assert!(exercised, "exercise a changed global boundary");
        assert_eq!(core.commit_local_job(local), Some(0), "accept the completed local pass");
        assert!(!core.global.certified, "old boundary cannot certify the current field");
        assert!(core.is_dirty());
    }
}

#[test]
fn global_rechecks_do_not_wait_for_local_convergence() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        finish_in_background(&mut core, 100_000);
        core.claim_local();
        let mut local = core.prepare_local_job().expect("local work");
        assert!(core.is_dirty(), "local certification is pending");
        assert!(core.restart_global_check(), "global must recheck independently");
        let mut global = core.prepare_global_job(128).expect("global work");
        global.run();
        core.commit_global_job(global);
        local.run();
        assert!(core.commit_local_job(local).is_some());
    }
}

#[test]
fn independent_jobs_converge_and_repeat_full_field_checks() {
    for compact in [false, true] {
        let mut core = managed_field(compact);
        let mut expected = managed_field(compact);
        finish_in_background(&mut expected, 100_000);
        let owner = core.claim_local();
        for _ in 0..100_000 {
            let mut local = core.prepare_local_job().expect("local work");
            let global = core.prepare_global_job(128);
            local.run();
            if let Some(mut global) = global {
                global.run();
                core.commit_global_job(global);
            }
            assert!(core.commit_local_job(local).is_some());
            if !core.is_dirty() {
                break;
            }
        }
        assert!(!core.is_dirty(), "independent workers must converge");
        assert_eq!(managed_values(&core), managed_values(&expected));
        let mut local = core.prepare_local_job().expect("converged window is still checked");
        local.run();
        assert_eq!(core.commit_local_job(local), Some(0));
        core.release_local(owner);
        for _ in 0..2 {
            assert!(core.restart_global_check());
            assert!(!core.restart_global_check(), "do not reset an active round");
            finish_in_background(&mut core, 100_000);
            assert_eq!(managed_values(&core), managed_values(&expected));
        }
    }
    let mut core = PlannerCore::new(build(32), cfg());
    core.claim_local();
    assert!(core.prepare_local_job().is_none());
    assert!(core.prepare_global_job(128).is_none());
    assert!(!core.restart_global_check());
}

// ──────────────────────────────────────────────────────────────────────────────
// 走り出しの短縮 (core::PlanConfig::early_start)
//
// 判定は密経路も compact 経路も同じ (`reaches_goal` = plan が返す経路の作り方
// そのもの) なので、両者で見るのは「早く返ったか」ではなく**返した場で走れるか**に
// してある。そのうえで「走り出したあと解き切るか」を両経路で 1 本ずつ見る
// (`*_is_solved_to_convergence_in_the_background`) — 早期走り出しは solve を
// やめることではないので、そこが崩れると仕様として壊れる。
// ──────────────────────────────────────────────────────────────────────────────

fn cfg_early() -> PlanConfig {
    PlanConfig { early_start: true, ..cfg() }
}

/// 掃きスレッド (main.rs) の代わりに、`done` か上限まで背景の解き切りを回す。
/// 呼び出し規約は本物と同じ (`sweep_global` を繰り返し、`is_dirty` で止める)。
fn finish_in_background(core: &mut PlannerCore, max_calls: usize) {
    for _ in 0..max_calls {
        if !core.is_dirty() {
            return;
        }
        core.sweep_global(5_000);
    }
    panic!("the background solve did not converge in {max_calls} calls");
}

/// 密経路の本題: 起点からゴールまで方策が繋がった時点で solve から返り、
/// **その場のまま**経路が引けて追従もできること。
#[test]
fn early_start_returns_from_the_dense_solve_once_the_path_exists() {
    let goal = pose(0.5, 0.5, 0.0);
    let start = pose(1.5, 1.5, 0.0);
    let cancel = AtomicBool::new(false);

    let mut full = PlannerCore::new(build(64), cfg());
    let (_, sf) = full.plan(start, goal, &cancel).expect("full plan");
    assert!(!sf.partial);

    let mut early = PlannerCore::new(build(64), cfg_early());
    let (path, se) = early.plan(start, goal, &cancel).expect("early plan");
    assert!(se.partial, "起点まで繋がった時点で返ること");
    assert!(se.iters < sf.iters, "走り出しまでが短いこと: {} vs {}", se.iters, sf.iters);
    assert!(path.len() > 2);

    // 解き終わる前の場でも追従の判断が下せる (方策は収束前でも書き戻されている)。
    early.set_window(start);
    assert!(matches!(early.decide(start), Decision::Action { .. }));
}

/// 走り出しただけで solve をやめたわけではない、の本題 (密経路): 背景の全域掃きが
/// 不動点まで詰め、**収束まで解いた場と bit-exact** になり `partial` が降りること。
#[test]
fn an_early_started_dense_field_is_solved_to_convergence_in_the_background() {
    let goal = pose(0.5, 0.5, 0.0);
    let start = pose(1.5, 1.5, 0.0);
    let cancel = AtomicBool::new(false);

    let mut full = PlannerCore::new(build(64), cfg());
    full.plan(start, goal, &cancel).expect("full plan");

    let mut early = PlannerCore::new(build(64), cfg_early());
    let s = early.plan(start, goal, &cancel).expect("early plan").1;
    assert!(s.partial && early.is_partial());
    assert!(
        dense_values(&early) != dense_values(&full),
        "走り出した時点ではまだ解き終わっていないこと (前提が崩れるとこの試験は無意味)"
    );

    finish_in_background(&mut early, 100_000);
    assert!(!early.is_partial(), "解き切ったら印が降りること");
    assert_eq!(dense_values(&early), dense_values(&full), "収束まで解いた場と一致すること");
}

/// 密の場の全セルの値 (bit-exact 比較用。θ 層も全部見る — 1 層だけだと打ち切りの
/// 差が消えて前提の assert が空振りする)。
fn dense_values(core: &PlannerCore) -> Vec<u64> {
    let Some(CachedGoal { field: Field::Dense(vi), .. }) = core.cached.as_ref() else {
        panic!("dense field expected");
    };
    vi.base.states.iter().map(|s| s.total_cost).collect()
}

/// 走り出した密の場には「まだ解き切る仕事がある」印を付ける。背景の全域掃きを
/// 回すかの唯一の判断材料がこれ (`global_sweep: true`)。
#[test]
fn an_early_started_dense_field_is_left_dirty_for_the_global_sweep() {
    let cancel = AtomicBool::new(false);
    let mut core = PlannerCore::new(build(64), cfg_early());
    let s = core
        .plan(pose(1.5, 1.5, 0.0), pose(0.5, 0.5, 0.0), &cancel)
        .expect("plan")
        .1;
    assert!(s.partial);
    assert!(core.is_dirty(), "解き終わっていない場は掃きに渡すこと");

    // 収束まで解いた場は逆に印を持たない (最初の 1 掃きが無駄に回る)。
    let mut done = PlannerCore::new(build(64), cfg());
    done.plan(pose(1.5, 1.5, 0.0), pose(0.5, 0.5, 0.0), &cancel).expect("plan");
    assert!(!done.is_dirty());
}

/// compact 経路: 走り出した時点の sink には経路に要る列だけが載り、遠くは未確定
/// (`MAX_COST`) のまま。**それでも載っている値は最後まで解いたときと同じ** —
/// finalize が値の昇順に進むので、確定した列は以後動かない。
///
/// 地図が小さいと値域が丸ごと 1 バンドに収まって波が 2 つで終わる (= 早く返る
/// 隙が無い) ので、ここだけ広めの地図を使う。
#[test]
fn early_start_returns_from_the_compact_solve_and_leaves_the_far_side_unfinalized() {
    let goal = pose(1.0, 1.0, 0.0);
    let start = pose(4.0, 4.0, 0.0);
    let cancel = AtomicBool::new(false);

    let mut core = PlannerCore::new(build(256), cfg_early_compact());
    let (path, s) = core.plan(start, goal, &cancel).expect("early plan");
    assert!(s.partial, "波が残っているうちに返ること");
    assert!(path.len() > 2);

    // 起点まわりは確定済み、地図の反対の隅はまだ。**この 2 つは走り出す前に見る** —
    // 走り出すと窓の書き戻し (`commit_window`) とタイル修復が未確定域を埋めていく。
    let far = pose(12.0, 12.0, 0.0);
    assert!(compact_value_at(&core, start) < MAX_COST, "起点は確定していること");
    assert_eq!(compact_value_at(&core, far), MAX_COST, "遠くは未確定のままのはず");

    // **本題**: 解き終わる前の場のままゴール圏まで走り切れること (既定の solver は
    // compact なので、実機で通るのはこの経路)。窓は毎 tick 未確定域と確定域の
    // 境目をまたぐので、そこで NoAction になるならここで落ちる。
    let (mut x, mut y, mut yaw) = (start.x, start.y, start.yaw_rad);
    for _ in 0..2000 {
        let p = pose(x, y, yaw);
        core.set_window(p);
        core.refine_passes(1);
        match core.decide(p) {
            Decision::Goal => {
                assert!(core.goal_distance(x, y).unwrap() <= 0.3);
                return;
            }
            Decision::Action { fw, rot_deg, .. } => {
                x += fw * yaw.cos();
                y += fw * yaw.sin();
                yaw += rot_deg.to_radians();
            }
            Decision::NoAction => panic!("no action at ({x:.2}, {y:.2}) on the partial field"),
        }
    }
    panic!("did not reach the goal in 2000 steps");
}

/// 密経路と同じ本題を compact 経路で: 走り出したあとタイル修復が sink を解き切り、
/// **収束まで解いた sink と bit-exact** になって `partial` が降りること。伝播の
/// 起点は `prepare_goal_with_progress` が入れる `Repair::enqueue_all` だけで、
/// **窓を 1 度も動かさずに**解き切れること (= 走行に依存しないこと) も同時に見る。
#[test]
fn an_early_started_compact_field_is_solved_to_convergence_in_the_background() {
    let goal = pose(1.0, 1.0, 0.0);
    let start = pose(4.0, 4.0, 0.0);
    let cancel = AtomicBool::new(false);

    let mut full = PlannerCore::new(build(128), cfg_compact());
    full.plan(start, goal, &cancel).expect("full plan");

    let mut early = PlannerCore::new(build(128), cfg_early_compact());
    let s = early.plan(start, goal, &cancel).expect("early plan").1;
    assert!(s.partial && early.is_partial());
    assert!(
        compact_values(&early) != compact_values(&full),
        "走り出した時点ではまだ解き終わっていないこと (前提が崩れるとこの試験は無意味)"
    );

    finish_in_background(&mut early, 100_000);
    assert!(!early.is_partial(), "解き切ったら印が降りること");
    assert_eq!(compact_values(&early), compact_values(&full), "収束まで解いた場と一致すること");
}

fn cfg_early_compact() -> PlanConfig {
    PlanConfig { early_start: true, ..cfg_compact() }
}

/// compact の場の全セルの値 (bit-exact 比較用。[`dense_values`] と同じく全 θ 層)。
fn compact_values(core: &PlannerCore) -> Vec<u64> {
    let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
        panic!("compact field expected");
    };
    let (nx, ny, nt) = f.cell_num;
    (0..ny)
        .flat_map(|iy| (0..nx).map(move |ix| (ix, iy)))
        .flat_map(|(ix, iy)| (0..nt).map(move |it| (ix, iy, it)))
        .map(|(ix, iy, it)| f.sink.read(f.orig(ix, iy, it)).0)
        .collect()
}

/// compact の場の `(x, y, θ=0)` の値。未確定の列は `MAX_COST` を返す。
fn compact_value_at(core: &PlannerCore, p: PoseView) -> u64 {
    let Some(CachedGoal { field: Field::Compact(f), .. }) = core.cached.as_ref() else {
        panic!("compact field expected");
    };
    let ix = ((p.x - f.origin.0) / f.resolution).floor() as i32;
    let iy = ((p.y - f.origin.1) / f.resolution).floor() as i32;
    f.sink.read(f.orig(ix, iy, 0)).0
}

/// 起点を渡さない solve は `early_start` でも収束まで返らない。先読みのワーカーが
/// 通るのがこの道で、解き終わっていない場を渡されると困る (次の点に着く頃には
/// 機体は起点にいない)。
#[test]
fn a_solve_without_an_anchor_always_runs_to_convergence() {
    let cancel = AtomicBool::new(false);
    let mut core = PlannerCore::new(build(64), cfg_early());
    let s = core.prepare_goal(pose(0.5, 0.5, 0.0), &cancel).expect("solve");
    assert!(s.solved_now && !s.partial);
}

/// 早期走り出しの唯一の逃げ道: 経路の外の未確定領域から計画を頼まれたら、
/// **キャッシュを捨てて解き直す** (背景の解き切りが追いつく前に外れた場合)。
/// 返しっぱなしにすると BT が投げ直してもキャッシュヒットで同じ失敗を繰り返す。
#[test]
fn a_partial_field_that_cannot_be_rolled_out_is_solved_again() {
    let goal = pose(0.3, 0.3, 0.0);
    let cancel = AtomicBool::new(false);
    // 走り出しの判定を観測するのはチャンクの切れ目なので、刻みを 1 にして「起点に
    // 届いた直後」で返す (既定の 16 だと、その 1 チャンクのあいだに波が
    // 地図の反対側まで行ってしまって未確定領域が残らない)。
    let mut core = PlannerCore::new(build(96), PlanConfig { solve_chunk: 1, ..cfg_early() });

    let s1 = core.plan(pose(0.9, 0.9, 0.0), goal, &cancel).expect("plan near").1;
    assert!(s1.partial);

    // 走り出した時点では届いていない、ゴールからもっと遠い起点。
    let (path, s2) = core.plan(pose(4.5, 4.5, 0.0), goal, &cancel).expect("plan far");
    assert!(s2.solved_now, "キャッシュを捨てて解き直すこと");
    assert!(!s2.partial, "解き直しは収束まで返らない");
    assert!(path.len() > 2);
    assert!(!core.discard_partial(), "解き直した場に未完の印は残らない");
}

/// 解き終わった場は捨てない (`discard_partial` は解けていない場だけの逃げ道)。
#[test]
fn discard_partial_leaves_a_converged_field_alone() {
    let goal = pose(2.0, 2.0, 0.0);
    let cancel = AtomicBool::new(false);
    let mut core = PlannerCore::new(build(64), cfg());
    core.prepare_goal(goal, &cancel).expect("solve");
    assert!(!core.discard_partial());
    assert!(core.is_cached_goal(goal), "捨てられていないこと");
}

/// 能動的再定位: 多目標場が解けて QMDP が乗ること。キャッシュは本来のゴールと
/// 一致しない (復帰後の最初の要求が解き直す)。compact 構成は Unsupported。
#[test]
fn prepare_reloc_goal_serves_qmdp_toward_targets() {
    let cancel = AtomicBool::new(false);
    let mut core = PlannerCore::new(build(64), cfg());
    let targets = [(0.8, 0.8), (2.4, 2.4)];
    let stats = core.prepare_reloc_goal(&targets, &cancel).expect("reloc field");
    assert!(stats.solved_now);
    assert!(!core.is_cached_goal(pose(1.6, 1.6, 0.0)), "本来のゴールとは不一致のはず");

    // 2 仮説 QMDP: どちらの仮説にも行動が出る (多目標場の上の走行)。
    let hyps = [(pose(0.5, 0.5, 0.0), 0.5), (pose(2.7, 2.7, 0.0), 0.5)];
    match core.decide_qmdp(&hyps) {
        Decision::Action { .. } => {}
        d => panic!("expected Action, got {d:?}"),
    }
    // 両仮説とも判別点圏内なら Goal (final_state は全 θ)。
    let at = [(pose(0.8, 0.8, 1.0), 0.5), (pose(2.4, 2.4, 2.0), 0.5)];
    assert_eq!(core.decide_qmdp(&at), Decision::Goal);

    let mut compact = PlannerCore::new(build(64), cfg_compact());
    assert!(matches!(
        compact.prepare_reloc_goal(&targets, &cancel),
        Err(PlanError::Unsupported(_))
    ));
}
