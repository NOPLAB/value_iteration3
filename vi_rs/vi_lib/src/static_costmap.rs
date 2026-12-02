//! Immutable, orientation-independent terrain costs alongside the occupancy grid.

use crate::msg::OccupancyGrid;
use crate::params::{MAX_COST, PROB_BASE};

pub const NO_ENTRY: u8 = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CostmapError {
    Dimensions,
    Multiplier,
}

impl std::fmt::Display for CostmapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dimensions => f.write_str("invalid costmap dimensions or cell count"),
            Self::Multiplier => f.write_str("costmap multiplier is outside the VI cost range"),
        }
    }
}

impl std::error::Error for CostmapError {}

pub struct StaticCostmap {
    pixels: Vec<u8>,
    extra: [u64; 255],
    has_no_entry: bool,
}

impl StaticCostmap {
    /// Convert once at startup, keeping one byte per working cell and one shared
    /// fixed-point lookup table. The no-entry marker is never multiplied.
    pub fn new(
        grid: &OccupancyGrid,
        pixels: Vec<u8>,
        scale: usize,
        multiplier: f64,
    ) -> Result<Self, CostmapError> {
        let width = usize::try_from(grid.width).map_err(|_| CostmapError::Dimensions)?;
        let height = usize::try_from(grid.height).map_err(|_| CostmapError::Dimensions)?;
        if width == 0
            || height == 0
            || scale == 0
            || width.checked_mul(height) != Some(pixels.len())
        {
            return Err(CostmapError::Dimensions);
        }
        let scaled = 254.0 * multiplier * PROB_BASE as f64;
        if !multiplier.is_finite() || multiplier < 0.0 || scaled >= (MAX_COST / 8) as f64 {
            return Err(CostmapError::Multiplier);
        }
        let pixels = if scale == 1 {
            pixels
        } else {
            let nx = width.div_ceil(scale);
            let mut result = vec![0; nx * height.div_ceil(scale)];
            for (y, row) in pixels.chunks_exact(width).enumerate() {
                for (x, &pixel) in row.iter().enumerate() {
                    let out = &mut result[(y / scale) * nx + x / scale];
                    *out = (*out).max(pixel);
                }
            }
            result
        };
        let has_no_entry = pixels.contains(&NO_ENTRY);
        let extra = std::array::from_fn(|pixel| {
            (pixel as f64 * multiplier * PROB_BASE as f64).round() as u64
        });
        Ok(Self {
            pixels,
            extra,
            has_no_entry,
        })
    }

    pub fn add_exclusions(&self, grid: &mut OccupancyGrid) {
        assert_eq!(grid.data.len(), self.pixels.len());
        for (cell, &pixel) in grid.data.iter_mut().zip(&self.pixels) {
            if pixel == NO_ENTRY {
                *cell = 100;
            }
        }
    }

    #[inline]
    pub fn extra(&self, index: usize) -> u64 {
        self.extra
            .get(usize::from(self.pixels[index]))
            .copied()
            .unwrap_or(0)
    }

    pub fn has_no_entry(&self) -> bool {
        self.has_no_entry
    }

    #[inline]
    pub fn no_entry(&self, index: usize) -> bool {
        self.pixels[index] == NO_ENTRY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsampling_keeps_the_largest_cost_and_no_entry_even_at_zero_multiplier() {
        let grid = OccupancyGrid {
            width: 3,
            height: 2,
            resolution: 0.1,
            origin_x: 0.0,
            origin_y: 0.0,
            origin_quat: Default::default(),
            data: vec![0; 6],
        };
        let pixels = vec![0, 3, 255, 5, 2, 1];
        let costs = StaticCostmap::new(&grid, pixels.clone(), 2, 2.0).unwrap();
        assert_eq!(costs.extra(0), 10 * PROB_BASE);
        let costs_off = StaticCostmap::new(&grid, pixels, 2, 0.0).unwrap();
        let mut coarse = crate::bridge::downsample_occupancy(&grid, 2);
        costs_off.add_exclusions(&mut coarse);
        assert_eq!(coarse.data, [0, 100]);
        assert_eq!(costs_off.extra(0), 0);
    }
}
