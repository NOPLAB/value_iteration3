//! Goal-independent, bounded minimax value iteration over the recovery band.
use super::{arc::arc_bounds, Cell, Terrain};
use crate::core::BuildParams;

const MAX_RANK: u8 = 12;
const UNREACHED: u8 = u8::MAX;
const MAX_BAND_STATES: usize = 8_000_000;

#[derive(Clone, Copy)]
pub(super) struct Motion {
    pub fw: f64,
    pub rot: f64,
    pub action: usize,
}

struct Edge {
    outcomes: Vec<Cell>,
    transit: Vec<(i32, i32)>,
}

pub(super) struct Field {
    width: i32,
    height: i32,
    headings: usize,
    terrain: Vec<Terrain>,
    columns: Vec<u32>,
    ranks: Vec<u8>,
    edges: Vec<Vec<Edge>>,
    reverse: Vec<Vec<(usize, usize, i32, i32)>>,
    motions: Vec<Motion>,
}

impl Field {
    pub fn build(build: &BuildParams, terrain: Vec<Terrain>) -> Option<Self> {
        let headings = usize::try_from(build.theta_cell_num).ok()?;
        let mut columns = vec![u32::MAX; terrain.len()];
        let mut band = Vec::new();
        for (index, kind) in terrain.iter().enumerate() {
            if *kind == Terrain::Band {
                columns[index] = u32::try_from(band.len()).ok()?;
                band.push(index);
            }
        }
        let motions: Vec<_> = build
            .actions
            .iter()
            .enumerate()
            .map(|(action, a)| Motion {
                fw: a.delta_fw,
                rot: a.delta_rot.to_radians(),
                action,
            })
            .collect();
        let edges: Vec<Vec<_>> = (0..build.theta_cell_num)
            .map(|heading| {
                motions
                    .iter()
                    .map(|motion| edge(*motion, heading, build))
                    .collect()
            })
            .collect();
        let mut reverse = vec![Vec::new(); headings];
        for (heading, row) in edges.iter().enumerate() {
            for (action, edge) in row.iter().enumerate() {
                for &(dx, dy, target) in &edge.outcomes {
                    reverse[target].push((heading, action, dx, dy));
                }
            }
        }
        let size = band.len().checked_mul(headings)?;
        if size > MAX_BAND_STATES {
            return None;
        }
        let mut field = Self {
            width: build.grid.width,
            height: build.grid.height,
            headings,
            terrain,
            columns,
            ranks: vec![UNREACHED; size],
            edges,
            reverse,
            motions,
        };
        let mut frontier = Vec::new();
        let width = usize::try_from(field.width).ok()?;
        for index in band {
            let x = i32::try_from(index % width).ok()?;
            let y = i32::try_from(index / width).ok()?;
            for heading in 0..headings {
                let cell = (x, y, heading);
                if field.edges[heading]
                    .iter()
                    .any(|edge| field.edge_below(cell, edge, 1))
                {
                    field.set_rank(cell, 1);
                    frontier.push(cell);
                }
            }
        }
        for rank in 2..=MAX_RANK {
            if frontier.is_empty() {
                break;
            }
            let mut next = Vec::new();
            for (x, y, heading) in frontier {
                for index in 0..field.reverse[heading].len() {
                    let (prior, action, dx, dy) = field.reverse[heading][index];
                    let cell = (x - dx, y - dy, prior);
                    if field
                        .band_index(cell)
                        .is_some_and(|i| field.ranks[i] == UNREACHED)
                        && field.edge_below(cell, &field.edges[prior][action], rank)
                    {
                        field.set_rank(cell, rank);
                        next.push(cell);
                    }
                }
            }
            frontier = next;
        }
        Some(field)
    }

    pub fn terrain(&self, x: i32, y: i32) -> Terrain {
        self.index(x, y).map_or(Terrain::Hard, |i| self.terrain[i])
    }

    pub fn rank(&self, cell: Cell) -> Option<u8> {
        match self.terrain(cell.0, cell.1) {
            Terrain::Outlet => Some(0),
            Terrain::Band => self
                .band_index(cell)
                .map(|i| self.ranks[i])
                .filter(|&r| r != UNREACHED),
            Terrain::Hard | Terrain::Outside => None,
        }
    }

    pub fn descending(&self, cell: Cell) -> impl Iterator<Item = (Motion, &[Cell])> {
        let rank = self.rank(cell).unwrap_or(0);
        self.edges[cell.2]
            .iter()
            .zip(&self.motions)
            .filter(move |(edge, _)| rank > 0 && self.edge_below(cell, edge, rank))
            .map(|(edge, motion)| (*motion, edge.outcomes.as_slice()))
    }

    fn edge_below(&self, (x, y, _): Cell, edge: &Edge, limit: u8) -> bool {
        !edge.outcomes.is_empty()
            && edge.outcomes.iter().all(|&(dx, dy, heading)| {
                self.rank((x + dx, y + dy, heading))
                    .is_some_and(|rank| rank < limit)
            })
            && edge.transit.iter().all(|&(dx, dy)| {
                matches!(
                    self.terrain(x + dx, y + dy),
                    Terrain::Band | Terrain::Outlet
                )
            })
    }

    fn index(&self, x: i32, y: i32) -> Option<usize> {
        if !(0..self.width).contains(&x) || !(0..self.height).contains(&y) {
            return None;
        }
        usize::try_from(i64::from(y) * i64::from(self.width) + i64::from(x)).ok()
    }

    fn band_index(&self, (x, y, heading): Cell) -> Option<usize> {
        let column = self.columns[self.index(x, y)?];
        if column == u32::MAX {
            return None;
        }
        Some(usize::try_from(column).ok()? * self.headings + heading)
    }

    fn set_rank(&mut self, cell: Cell, rank: u8) {
        if let Some(index) = self.band_index(cell) {
            self.ranks[index] = rank;
        }
    }
}

/// Over-approximate the landing cells of the physical constant-twist arc over
/// the entire source cell and heading bin, not VI's translate-then-turn model.
fn edge(motion: Motion, heading: i32, build: &BuildParams) -> Edge {
    let mut edge = Edge {
        outcomes: Vec::new(),
        transit: Vec::new(),
    };
    if motion.duration().is_none() {
        return edge;
    }
    let res = build.grid.resolution;
    let bins = build.theta_cell_num;
    let step = std::f64::consts::TAU / f64::from(bins);
    let yaw = f64::from(heading) * step;
    let ((xmin, xmax), (ymin, ymax)) = arc_bounds(motion, yaw..=yaw + step, 1.0..=1.0, res);
    let offset = motion.rot / step;
    for dx in lower(xmin)..=upper(xmax) {
        for dy in lower(ymin)..=upper(ymax) {
            for dt in lower(offset)..=upper(offset) {
                if let Ok(t) = usize::try_from((heading + dt).rem_euclid(bins)) {
                    edge.outcomes.push((dx, dy, t));
                }
            }
        }
    }
    let pieces = (motion.fw.abs() / res).ceil().max(1.0) as u32;
    for i in 0..pieces {
        let start = f64::from(i) / f64::from(pieces);
        let stop = f64::from(i + 1) / f64::from(pieces);
        let ((xmin, xmax), (ymin, ymax)) = arc_bounds(motion, yaw..=yaw + step, start..=stop, res);
        for dx in lower(xmin)..=upper(xmax) {
            for dy in lower(ymin)..=upper(ymax) {
                edge.transit.push((dx, dy));
            }
        }
    }
    edge.transit.sort_unstable();
    edge.transit.dedup();
    edge
}

// A source cell is half-open. Exact integer displacement shifts it to exactly
// one cell; absorb roundoff from converting the same configured angles.
fn lower(value: f64) -> i32 {
    (value + 1e-12).floor() as i32
}

fn upper(value: f64) -> i32 {
    (value - 1e-12).ceil() as i32
}
