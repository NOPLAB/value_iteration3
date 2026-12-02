//! Decode the selected standalone costmap into occupancy and traversal costs.

use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use geometry_msgs::msg::Pose;
use nav_msgs::msg::OccupancyGrid;
use rclrs::*;
use vi_costmap_msgs::msg::Costmap;
use vi_lib::static_costmap::NO_ENTRY;

use super::params::Params;

pub fn load(
    node: &Node,
    executor: &mut Executor,
    params: &Params,
) -> Result<(OccupancyGrid, Vec<u8>)> {
    let topic = params.costmap_topic.as_str();
    if !params.costmap_multiplier.is_finite() || params.costmap_multiplier < 0.0 {
        bail!("costmap_multiplier must be finite and nonnegative");
    }
    if params.map_clear_from_scan {
        bail!("costmap_topic cannot be combined with map_clear_from_scan");
    }
    if params.dwa_lethal_penalty > 0.0 {
        bail!("costmap_topic requires dwa_lethal_penalty=0 so soft costs remain passable");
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
            return decode(costs, &params.global_frame);
        }
        if started.elapsed() >= Duration::from_secs(wait) {
            bail!("costmap {topic:?} not received within {wait} seconds");
        }
        executor.spin(SpinOptions::default().timeout(Duration::from_millis(100)));
    }
}

fn decode(costs: Costmap, frame: &str) -> Result<(OccupancyGrid, Vec<u8>)> {
    let c = &costs.info;
    if costs.header.frame_id.is_empty() || costs.header.frame_id != frame {
        bail!("costmap must be in global_frame {frame:?}");
    }
    if c.width == 0
        || c.height == 0
        || c.width > i32::MAX as u32
        || c.height > i32::MAX as u32
        || !c.resolution.is_finite()
        || c.resolution <= 0.0
        || !axis_aligned(&c.origin)
    {
        bail!("costmap requires an axis-aligned origin, positive resolution and dimensions");
    }
    let cells = usize::try_from(u64::from(c.width) * u64::from(c.height))?;
    if costs.data.len() != cells {
        bail!("costmap must contain {cells} cells");
    }
    let grid = OccupancyGrid {
        header: costs.header,
        info: costs.info,
        // The localizer and wall margins use occupancy; keep 255 in the cost
        // bytes too so optimistic downsampling cannot open a blocked cell.
        data: costs.data.iter().map(|&v| if v == NO_ENTRY { 100 } else { 0 }).collect(),
    };
    Ok((grid, costs.data))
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
