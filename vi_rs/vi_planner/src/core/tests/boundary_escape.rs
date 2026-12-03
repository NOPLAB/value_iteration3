use super::*;

const CELL: f64 = 0.25;

fn at(x: i32) -> PoseView {
    pose((f64::from(x) + 0.5) * CELL, 16.5 * CELL, 0.0)
}

fn room(compact: bool, tagged: bool, radius: f64, no_entry: bool) -> PlannerCore {
    room_with_actions(compact, tagged, radius, no_entry, actions())
}

fn room_with_actions(
    compact: bool,
    tagged: bool,
    radius: f64,
    no_entry: bool,
    actions: Vec<Action>,
) -> PlannerCore {
    let mut b = build(40);
    b.actions = actions;
    b.grid.resolution = CELL;
    b.map_penalty = 10_000.0;
    b.map_penalty_radius = 0.0;
    b.goal_margin_radius = 0.75;
    let mut mask = vec![0; b.grid.data.len()];
    for (row, tags) in b
        .grid
        .data
        .chunks_exact_mut(40)
        .zip(mask.chunks_exact_mut(40))
    {
        row[6..16].fill(100);
        tags[10..16].fill(100);
    }
    if no_entry {
        let mut pixels = vec![0; b.grid.data.len()];
        for row in pixels.chunks_exact_mut(40) {
            row[15] = vi_lib::static_costmap::NO_ENTRY;
        }
        b.static_costmap = Some(Arc::new(
            vi_lib::static_costmap::StaticCostmap::new(&b.grid, pixels, 1, 0.0).expect("costmap"),
        ));
    }
    let physical = b.grid.clone();
    let mut cfg = if compact { cfg_compact() } else { cfg() };
    cfg.start_tolerance_cells = 0;
    PlannerCore::new(b, cfg)
        .with_boundary_recovery(physical, tagged.then_some(mask.as_slice()), radius)
        .expect("recovery map")
}

fn scan(obstacle: Option<f32>) -> RecoveryScan {
    let mut ranges = [f32::INFINITY; 360];
    ranges[90] = 4.0;
    if let Some(distance) = obstacle {
        ranges[0] = distance;
    }
    RecoveryScan::new(0.0, 1_f32.to_radians(), 0.0, 10.0, &ranges, 0.0).expect("valid scan")
}

#[test]
fn boundary_escape_descends_without_making_a_normal_path() {
    for compact in [false, true] {
        let mut core = room(compact, true, 2.0, false);
        let cancel = AtomicBool::new(false);
        let goal = at(29);
        core.prepare_goal(goal, &cancel).expect("goal");
        core.set_window(at(14));
        assert!(core.boundary_recovery_needed(at(14)));
        let first = core.boundary_drive(at(14), &scan(None)).expect("rank 2");
        assert!(first.linear > 0.0);
        assert!(!core.boundary_drive_progressed(at(14), &first));
        assert!(core.boundary_drive_progressed(at(15), &first));
        let second = core.boundary_drive(at(15), &scan(None)).expect("rank 1");
        assert!(!core.boundary_drive_progressed(at(15), &second));
        assert!(core.boundary_drive_progressed(at(16), &second));
        assert!(!core.boundary_recovery_needed(at(16)));
        assert!(matches!(
            core.plan(at(14), goal, &cancel),
            Err(PlanError::Rollout(RolloutStatus::NoAction))
        ));
    }
}

#[test]
fn boundary_escape_cannot_use_a_near_only_forward_action_far_from_the_goal() {
    let mut core = room_with_actions(
        true,
        true,
        2.0,
        false,
        vec![
            Action::new("ordinary reverse", -0.3, 0.0, 0).with_goal_exclusion(1.5),
            Action::new("near forward", 0.3, 0.0, 1).with_goal_inclusion(1.5),
            Action::new("left", 0.0, 30.0, 2),
            Action::new("right", 0.0, -30.0, 3),
        ],
    );
    let start = at(14);
    core.prepare_goal(at(29), &AtomicBool::new(false)).expect("goal");
    core.set_window(start);
    assert!(core.boundary_recovery_needed(start));

    let drive = core.boundary_drive(start, &scan(None));

    assert!(drive.is_none_or(|drive| drive.linear <= 0.0), "{drive:?}");
}

#[test]
fn boundary_escape_stays_stopped_without_a_live_and_clear_outlet() {
    let cancel = AtomicBool::new(false);
    let start = at(14);
    let goal = at(29);
    let mut core = room(false, true, 2.0, false);
    core.prepare_goal(at(2), &cancel)
        .expect("goal on the disconnected side");
    assert!(core.boundary_drive(start, &scan(None)).is_none());
    core.prepare_goal(goal, &cancel)
        .expect("goal on the connected side");
    assert!(core.boundary_drive(start, &scan(Some(0.1))).is_none());

    for (tagged, radius, no_entry) in [(false, 2.0, false), (true, 0.25, false), (true, 2.0, true)]
    {
        let mut core = room(false, tagged, radius, no_entry);
        core.prepare_goal(goal, &cancel).expect("goal");
        assert!(
            core.boundary_drive(start, &scan(None)).is_none(),
            "tagged={tagged}, radius={radius}, no_entry={no_entry}"
        );
    }
}
