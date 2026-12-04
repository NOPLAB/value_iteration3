use std::mem::size_of;

use memmap2::MmapMut;

/// Private zero-filled storage for a block's encoded costs.
pub(super) struct BlockCosts(MmapMut);

impl BlockCosts {
    pub(super) fn new(len: usize) -> Self {
        let bytes = len
            .checked_mul(size_of::<u64>())
            .unwrap_or_else(|| panic!("compact block cost size overflow: {len} values"));
        // Unlike a zeroed Vec, this does not eagerly clear reused heap pages.
        let map = MmapMut::map_anon(bytes).unwrap_or_else(|err| {
            panic!("cannot map {bytes} bytes for compact block costs: {err}")
        });
        assert!(map.as_ptr().cast::<u64>().is_aligned());
        Self(map)
    }

    pub(super) fn len(&self) -> usize {
        self.0.len() / size_of::<u64>()
    }

    pub(super) fn as_slice(&self) -> &[u64] {
        // SAFETY (alignment, bounds, initialization): new checks alignment and maps
        // a whole number of zero-initialized words; all u64 bit patterns are valid.
        // The slice borrows the mapping, and writes require an exclusive borrow.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.len()) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u64] {
        // SAFETY (alignment, bounds, aliasing): as_slice's layout invariants apply,
        // and this exclusive borrow prevents any other access through the mapping.
        let len = self.len();
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), len) }
    }
}
