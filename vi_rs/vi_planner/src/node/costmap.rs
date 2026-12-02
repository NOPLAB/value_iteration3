//! One immutable, grid-aligned cost layer per planner process.

use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use geometry_msgs::msg::Pose;
use nav_msgs::msg::OccupancyGrid;
use rclrs::*;
use vi_costmap_msgs::msg::Costmap;

use super::params::Params;

pub fn load(
    node: &Node,
    executor: &mut Executor,
    params: &Params,
    map: &OccupancyGrid,
) -> Result<Option<Vec<u8>>> {
    let topic = params.costmap_topic.as_str();
    if topic.is_empty() {
        return Ok(None);
    }
    if !params.costmap_multiplier.is_finite() || params.costmap_multiplier < 0.0 {
        bail!("costmap_multiplier must be finite and nonnegative");
    }
    if params.map_clear_from_scan {
        bail!("costmap_topic cannot be combined with map_clear_from_scan");
    }
    if params.dwa_lethal_penalty > 0.0 {
        bail!("costmap_topic requires dwa_lethal_penalty=0 so soft costs remain passable");
    }
    if map.header.frame_id != params.global_frame {
        bail!(
            "costmap_topic requires /map to be in global_frame {:?}",
            params.global_frame
        );
    }

    let (tx, rx) = sync_channel(1);
    let _sub = node.create_subscription::<Costmap, _>(
        topic.reliable().transient_local().keep_last(1),
        move |msg: Costmap| {
            // Only the first snapshot belongs to this planner generation.
            match tx.try_send(msg) {
                Ok(())
                | Err(std::sync::mpsc::TrySendError::Full(_))
                | Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {}
            }
        },
    )?;
    let wait = u64::try_from(params.map_wait_sec)?;
    let started = Instant::now();
    loop {
        if let Ok(costs) = rx.try_recv() {
            validate(map, &costs)?;
            return Ok(Some(costs.data));
        }
        if started.elapsed() >= Duration::from_secs(wait) {
            bail!("costmap {topic:?} not received within {wait} seconds");
        }
        executor.spin(SpinOptions::default().timeout(Duration::from_millis(100)));
    }
}

fn validate(map: &OccupancyGrid, costs: &Costmap) -> Result<()> {
    let (m, c) = (&map.info, &costs.info);
    if map.header.frame_id.is_empty()
        || map.header.frame_id != costs.header.frame_id
        || m.width == 0
        || m.height == 0
        || m.width != c.width
        || m.height != c.height
        || !m.resolution.is_finite()
        || m.resolution <= 0.0
        || m.resolution.to_bits() != c.resolution.to_bits()
        || !axis_aligned(&m.origin)
        || !axis_aligned(&c.origin)
        || (m.origin.position.x - c.origin.position.x).abs() > 1e-9
        || (m.origin.position.y - c.origin.position.y).abs() > 1e-9
        || (m.origin.position.z - c.origin.position.z).abs() > 1e-9
    {
        bail!("costmap must match /map frame, axis-aligned origin, resolution and dimensions");
    }
    let cells = usize::try_from(u64::from(m.width) * u64::from(m.height))?;
    if map.data.len() != cells || costs.data.len() != cells {
        bail!("costmap and /map must each contain {cells} cells");
    }
    Ok(())
}

fn axis_aligned(pose: &Pose) -> bool {
    let p = &pose.position;
    let q = &pose.orientation;
    p.x.is_finite()
        && p.y.is_finite()
        && p.z.is_finite()
        && q.x.abs() <= 1e-9
        && q.y.abs() <= 1e-9
        && q.z.abs() <= 1e-9
        && (q.w.abs() - 1.0).abs() <= 1e-9
}
