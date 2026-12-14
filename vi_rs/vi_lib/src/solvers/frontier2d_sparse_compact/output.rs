//! Pack the static, traversable columns without changing the sink's map indices.
use std::mem::size_of;

use crate::{
    msg::OccupancyGrid, params::MAX_COST, state::traversable_occupancy, static_costmap::StaticCostmap,
};

use super::CompactSink;

const BYTES_PER_STATE: usize = size_of::<u64>() + size_of::<i32>();
const BLOCKED: u32 = u32::MAX;

pub(super) fn traversable(occupancy: i8, costs: Option<&StaticCostmap>, index: usize) -> bool {
    traversable_occupancy(occupancy) && !costs.is_some_and(|layer| layer.no_entry(index))
}

#[derive(Clone, Copy)]
pub struct CompactOutputSize {
    pub states: usize,
    pub index_bytes: usize,
}

impl CompactOutputSize {
    /// Includes the RAM index even when the values and actions are on disk.
    pub fn bytes(self) -> u64 {
        self.states as u64 * BYTES_PER_STATE as u64 + self.index_bytes as u64
    }
}

pub struct CompactOutputLayout {
    headings: usize,
    states: usize,
    slots: Option<Vec<u32>>,
}

impl CompactOutputLayout {
    /// Report the same allocation selected by `new`, without allocating the index.
    pub fn measure(
        map: &OccupancyGrid,
        costs: Option<&StaticCostmap>,
        headings: usize,
    ) -> CompactOutputSize {
        let columns = map.data.len();
        let free = map
            .data
            .iter()
            .enumerate()
            .filter(|&(index, &occupancy)| traversable(occupancy, costs, index))
            .count();
        let index_bytes = columns * size_of::<u32>();
        let saved_bytes = (columns - free) as u64 * headings as u64 * BYTES_PER_STATE as u64;
        if free < BLOCKED as usize && saved_bytes > index_bytes as u64 {
            CompactOutputSize { states: free * headings, index_bytes }
        } else {
            CompactOutputSize { states: columns * headings, index_bytes: 0 }
        }
    }

    pub fn new(map: &OccupancyGrid, costs: Option<&StaticCostmap>, headings: usize) -> Self {
        let size = Self::measure(map, costs, headings);
        let slots = (size.index_bytes != 0).then(|| {
            let mut next = 0;
            map.data
                .iter()
                .enumerate()
                .map(|(i, &occupancy)| {
                    if !traversable(occupancy, costs, i) {
                        return BLOCKED;
                    }
                    let slot = next;
                    next += 1;
                    slot
                })
                .collect()
        });
        Self { headings, states: size.states, slots }
    }

    pub fn states(&self) -> usize {
        self.states
    }

    /// `storage` must have been allocated with `self.states()` entries.
    pub fn pack<S: CompactSink + Send + 'static>(self, storage: S) -> Box<dyn CompactSink + Send> {
        match self.slots {
            None => Box::new(storage),
            Some(slots) => Box::new(IndexedSink { slots, headings: self.headings, storage }),
        }
    }
}

struct IndexedSink<S> {
    slots: Vec<u32>,
    headings: usize,
    storage: S,
}

impl<S: CompactSink> CompactSink for IndexedSink<S> {
    fn write_column(&mut self, base: usize, values: &[u64], actions: &[i32]) {
        let slot = self.slots[base / self.headings];
        if slot != BLOCKED {
            self.storage.write_column(slot as usize * self.headings, values, actions);
        }
    }

    fn read(&self, orig: usize) -> (u64, i32) {
        let slot = self.slots[orig / self.headings];
        if slot == BLOCKED {
            (MAX_COST, -1)
        } else {
            self.storage.read(slot as usize * self.headings + orig % self.headings)
        }
    }
}
