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
        assert!(action_at(vi, x, y, t).is_some(), "compact={compact}");
        assert!(!is_final(vi, x, y, t));
        let (x, y, t) = vi_lib::planner::pose_to_cell(vi, at(12).x, at(12).y, 0.0);
        assert!(action_at(vi, x, y, t).is_none(), "compact={compact}");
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
    assert!(action_at(vi, x, y, t).is_none());
}
