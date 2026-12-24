use super::*;

fn split_goal_core(plan_radius: f64) -> PlannerCore {
    let mut b = build(32);
    b.grid.resolution = 0.3;
    b.goal_margin_radius = 0.6;
    b.goal_plan_radius = Some(plan_radius);
    b.goal_margin_theta = 20.0;
    PlannerCore::new(b, cfg_compact())
}

#[test]
fn nominal_split_plan_rejects_a_queued_scan_hit_overlapping_its_start() {
    let start = pose(1.35, 3.15, 0.0);
    let goal = pose(5.55, 3.15, 0.0);
    let mut core = split_goal_core(1.05);
    let cancel = AtomicBool::new(false);
    core.plan(start, goal, &cancel).expect("the map-only plan must be usable");

    let scan = LaserScan { ranges: vec![0.15], ..LaserScan::default() };
    let result = core.plan_with_recovery_scan(start, goal, PlanEndpoint::ArrivalRegion, &cancel, &mut |_| {}, || {
        Some((scan, start))
    });

    assert!(matches!(result, Err(PlanError::Rollout(RolloutStatus::NoAction))));
}

#[test]
fn arrival_uses_the_fractional_requested_heading_after_reusing_the_field() {
    let mut core = split_goal_core(0.625);
    let cancel = AtomicBool::new(false);
    let measured = pose(3.15, 3.15, (-9.5_f64).to_radians());
    let rounded = pose(3.15, 3.15, 10_f64.to_radians());
    let requested = pose(3.15, 3.15, 10.9_f64.to_radians());
    core.prepare_goal(rounded, &cancel).expect("goal");
    core.set_window(measured);
    assert_eq!(core.decide_tick(measured), Decision::Goal);

    let reuse = core.prepare_goal(requested, &cancel).expect("same discrete field");
    core.set_window(measured);

    assert!(!reuse.solved_now);
    assert_ne!(core.decide_tick(measured), Decision::Goal, "20.4 degrees exceeds 20");
}

#[test]
fn arrival_accepts_an_in_radius_pose_outside_the_planning_seed_cells() {
    let mut core = split_goal_core(0.625);
    let measured = pose(2.56, 3.15, 0.0);
    core.prepare_goal(pose(3.15, 3.15, 0.0), &AtomicBool::new(false)).expect("goal");
    core.set_window(measured);

    assert_eq!(core.decide_tick(measured), Decision::Goal, "0.59 m is within 0.60 m");
}
