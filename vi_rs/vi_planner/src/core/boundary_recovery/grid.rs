use vi_lib::msg::OccupancyGrid;

pub(super) struct Grid<'a> {
    pub map: &'a OccupancyGrid,
    width: usize,
}

impl<'a> Grid<'a> {
    pub fn new(map: &'a OccupancyGrid) -> Option<Self> {
        let width = usize::try_from(map.width).ok()?;
        let height = usize::try_from(map.height).ok()?;
        (width > 0
            && height > 0
            && map.resolution.is_finite()
            && map.resolution > 0.0
            && map.origin_x.is_finite()
            && map.origin_y.is_finite()
            && width.checked_mul(height)? == map.data.len())
        .then_some(Self { map, width })
    }

    pub fn index(&self, x: i32, y: i32) -> Option<usize> {
        if !(0..self.map.width).contains(&x) || !(0..self.map.height).contains(&y) {
            return None;
        }
        Some(usize::try_from(y).ok()? * self.width + usize::try_from(x).ok()?)
    }

    pub fn value(&self, x: i32, y: i32) -> Option<i8> {
        self.map.data.get(self.index(x, y)?).copied()
    }

    pub fn free_at(&self, x: f64, y: f64) -> bool {
        let x = ((x - self.map.origin_x) / self.map.resolution).floor() as i32;
        let y = ((y - self.map.origin_y) / self.map.resolution).floor() as i32;
        self.value(x, y) == Some(0)
    }
}
