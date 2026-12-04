use super::*;

const CELL: f64 = 0.25;

fn at(column: i32) -> PoseView {
    pose((f64::from(column) + 0.5) * CELL, 16.5 * CELL, 0.0)
}

fn room(compact: bool, separated: bool) -> PlannerCore {
    let mut b = build(40);
    b.grid.resolution = CELL;
    b.map_penalty_radius = 0.0;
    b.map_penalty = 10_000.0;
    b.goal_margin_radius = 0.75;
    for row in b.grid.data.chunks_exact_mut(40) {
        if separated {
            row[14..16].fill(100);
        } else {
            row[..16].fill(100);
        }
    }
    vi_lib::bridge::extend_planning_grid(&mut b.grid, 3.0 * CELL, |_| true);
    let mut config = if compact { cfg_compact() } else { cfg() };
    if !compact {
        config.solver = U64Solver::Reference;
    }
    config.start_tolerance_cells = 0;
    config.max_solve_iter = 128;
    config.map_extension = true;
    PlannerCore::new(b, config)
}

#[test]
fn extension_uses_the_radius_and_respects_protected_cells() {
    let mut b = build(5);
    b.grid.resolution = CELL;
    b.grid.data.fill(100);
    b.grid.data[12] = 0;
    vi_lib::bridge::extend_planning_grid(&mut b.grid, CELL, |i| i != 7);
    let marked = b.grid.data.iter().enumerate().filter_map(|(i, &cell)| {
        (cell == vi_lib::state::MAP_EXTENSION).then_some(i)
    }).collect::<Vec<_>>();
    assert_eq!(marked, [11, 13, 17]);
}

#[test]
fn goal_value_reaches_the_outside_band_but_not_the_rest_of_the_wall() {
    let cancel = AtomicBool::new(false);
    for compact in [false, true] {
        let mut core = room(compact, false);
        let goal = at(29);
        core.prepare_goal(goal, &cancel).expect("compute the ordinary field");
        core.set_window(at(14));
        let local = core.local().expect("hydrate the same field for following");
        let vi = &local.base;
        let (x, y, t) = vi_lib::planner::pose_to_cell(vi, at(14).x, at(14).y, 0.0);
        assert!(action_at(vi, (x, y, t), (x, y)).is_some(), "compact={compact}");
        assert!(!is_final(vi, x, y, t));
        let (x, y, t) = vi_lib::planner::pose_to_cell(vi, at(12).x, at(12).y, 0.0);
        assert!(action_at(vi, (x, y, t), (x, y)).is_none(), "compact={compact}");
        assert!(matches!(core.decide(at(14)), Decision::Action { .. }));
        let (path, _) = core.plan(at(14), goal, &cancel).expect("roll out from the extension");
        assert_eq!(path.first().map(|p| p.x), Some(at(14).x));
        assert_eq!(path.last().map(|p| p.x), Some(goal.x));
        let toward_wall = pose(at(16).x, at(16).y, std::f64::consts::PI);
        assert!(!core.permits_motion(toward_wall, 0.5, 0.0));
        assert!(matches!(core.prepare_goal(at(14), &cancel), Err(PlanError::NoGoalStates)));
    }
}

#[test]
fn the_outside_band_cannot_connect_two_normal_regions() {
    let cancel = AtomicBool::new(false);
    let mut core = room(true, true);
    let goal = at(29);
    core.prepare_goal(goal, &cancel).expect("compute the ordinary field");
    core.set_window(at(11));
    let vi = &core.local().expect("local value window").base;
    let (x, y, t) = vi_lib::planner::pose_to_cell(vi, at(11).x, at(11).y, 0.0);
    assert!(action_at(vi, (x, y, t), (x, y)).is_none());
}

#[test]
fn a_normal_path_and_action_cannot_clip_an_extension_corner() {
    let mut b = build(40);
    b.grid.resolution = CELL;
    b.grid.data[19 * 40 + 19] = 100;
    b.goal_margin_radius = 1.5;
    vi_lib::bridge::extend_planning_grid(&mut b.grid, 0.75, |_| true);
    let mut core = PlannerCore::new(b, PlanConfig { map_extension: true, ..cfg_compact() });
    let start = pose(4.94, 5.03, 0.0);
    let goal = pose(5.04, 4.96, 0.0);
    assert!(core.plan(start, goal, &AtomicBool::new(false)).is_err());
    let yaw = (goal.y - start.y).atan2(goal.x - start.x);
    let distance = (goal.x - start.x).hypot(goal.y - start.y);
    assert!(!core.permits_motion(pose(start.x, start.y, yaw), distance, 0.0));
}

#[test]
fn an_empty_extension_cannot_snap_a_start_out_of_unknown_space() {
    let mut b = build(40);
    b.grid.resolution = CELL;
    b.grid.data[19 * 40 + 19] = 100; // Unknown after conservative ROS map conversion.
    b.map_penalty_radius = 0.0;
    b.goal_margin_radius = 0.75;
    let mut core = PlannerCore::new(b, PlanConfig { map_extension: true, ..cfg_compact() });
    let start = pose(4.875, 4.875, 0.0);
    assert!(!core.permits_motion(start, 0.5, 0.0));
    assert!(matches!(
        core.plan(start, at(29), &AtomicBool::new(false)),
        Err(PlanError::Rollout(RolloutStatus::NoAction))
    ));
}

#[test]
fn a_returned_path_cannot_touch_a_prohibited_grid_vertex() {
    for cell in [vi_lib::state::MAP_EXTENSION, 100] {
        let mut b = build(40);
        b.grid.resolution = CELL;
        b.grid.data[20 * 40 + 20] = cell;
        b.map_penalty_radius = 0.0;
        b.goal_margin_radius = 1.5;
        let mut core = PlannerCore::new(b, PlanConfig { map_extension: true, ..cfg_compact() });
        for (start, goal) in [
            (pose(4.96875, 5.03125, 0.0), pose(5.03125, 4.96875, 0.0)),
            // Floating-point interpolation can land on (5, 5) even when the
            // intersection parameters of the two grid lines differ.
            (pose(4.97, 5.02, 0.0), pose(5.06, 4.96, 0.0)),
        ] {
            if let Ok((path, _)) = core.plan(start, goal, &AtomicBool::new(false)) {
                assert!(path.iter().all(|p| !(5.0..5.25).contains(&p.x)
                    || !(5.0..5.25).contains(&p.y)), "cell={cell}, path={path:?}");
            }
        }
    }
}

#[test]
fn a_forward_arc_can_leave_the_extension_but_cannot_reenter_it() {
    let mut b = build(40);
    b.grid.resolution = CELL;
    b.grid.data[20 * 40 + 20] = vi_lib::state::MAP_EXTENSION;
    let core = PlannerCore::new(b, PlanConfig { map_extension: true, ..cfg_compact() });
    let start = pose(5.03, 5.001, (-5.0_f64).to_radians());
    assert!(!core.permits_motion(start, 0.2, 20.0));
    assert!(core.permits_motion(start, 0.2, -20.0));
}
