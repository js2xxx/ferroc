use core::{
    mem,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering::*},
};

const BITS: u32 = usize::BITS;

#[derive(Debug)]
#[repr(transparent)]
pub struct Bitmap([AtomicUsize]);

#[derive(Debug)]
enum Ranges {
    Infield(usize, Range<u32>),
    Across {
        first: (usize, u32),
        mid: Range<usize>,
        last: (usize, u32),
    },
}

impl Bitmap {
    #[inline]
    pub fn new(storage: &[AtomicUsize]) -> &Self {
        // SAFETY: `Bitmap` is `repr(transparent)`.
        unsafe { mem::transmute(storage) }
    }

    // pub fn empty<'a>() -> &'a Self {
    //     Self::new(&[])
    // }

    #[inline]
    pub fn len(&self) -> u32 {
        self.0.len() as u32 * BITS
    }

    // pub fn is_empty(&self) -> bool {
    //     self.0.is_empty()
    // }

    fn ranges(range: Range<u32>) -> Ranges {
        let (first_sto, first_bit) = ((range.start / BITS) as usize, range.start % BITS);
        let (last_sto, last_bit) = ((range.end / BITS) as usize, range.end % BITS);

        if first_sto == last_sto {
            return Ranges::Infield(first_sto, first_bit..last_bit);
        }

        let mid_start = first_sto + 1;
        let mid_end = last_sto;

        Ranges::Across {
            first: (first_sto, first_bit),
            mid: mid_start..mid_end,
            last: (last_sto, last_bit),
        }
    }

    #[inline]
    fn find_from<T>(
        &self,
        start: usize,
        mut f: impl FnMut(usize, &AtomicUsize) -> Option<T>,
    ) -> Option<T> {
        let len = self.0.len();
        if len == 0 {
            return None;
        }
        let start = if start < len { start } else { start % len };
        let (head, tail) = self.0.split_at(start);
        for (i, sto) in tail.iter().enumerate() {
            if let Some(res) = f(start + i, sto) {
                return Some(res);
            }
        }
        for (i, sto) in head.iter().enumerate() {
            if let Some(res) = f(i, sto) {
                return Some(res);
            }
        }
        None
    }

    #[inline]
    pub fn allocate_infield(&self, start: usize, count: u32) -> Option<(usize, u32)> {
        self.find_from(start, |idx, sto| {
            let cur = sto.load(Relaxed);
            if cur == !0 {
                return None;
            }
            Some((idx, sto.allocate_from(cur, count)?))
        })
    }

    /// Tries to find `count` zero bits starting from storage index `start`
    /// across storage units, and set them, at most 3 times.
    fn allocate_across_in(&self, start: usize, count: u32) -> Option<u32> {
        let start_sto = &self.0[start];

        let mut cur = self.0[start].load(Relaxed);
        let mut retries = 0;
        const MAX_RETRIES: usize = 3;
        loop {
            // Check leading zero bits:
            let first = cur.leading_zeros();
            match first {
                // No leading zeros, fail;
                0 => return None,
                // Sufficient zero bits, allocate them within the boundary;
                _ if first >= count => return start_sto.allocate(count),
                // Capacity not enough, fail;
                _ if (count - first).div_ceil(BITS) as usize >= self.0.len() - start => {
                    return None;
                }
                _ => {}
            }

            let start_bit = BITS - first;
            let end_idx = start as u32 * BITS + start_bit + count;
            let (end, end_bit) = ((end_idx / BITS) as usize, end_idx % BITS);

            let mid_sto = &self.0[(start + 1)..end];
            let end_sto = (end_bit != 0).then_some(&self.0[end]);

            // Check all the following bits.
            if mid_sto.iter().any(|sto| sto.load(Relaxed) != 0)
                || end_sto.is_some_and(|sto| sto.load(Relaxed) & !(!0 << end_bit) != 0)
            {
                return None;
            }

            let start_mask = !0 << start_bit;
            let end_mask = !(!0 << end_bit);

            // Tries the CAS all the checked bits; goes out of this block if CAS
            // fails.
            let err_pos = 'trial: {
                // CAS the starting bits.
                cur = start_sto.load(Relaxed);
                loop {
                    if cur & start_mask != 0 {
                        break 'trial start;
                    }
                    match start_sto.compare_exchange(cur, cur | start_mask, AcqRel, Acquire) {
                        Ok(_) => break,
                        Err(e) => cur = e,
                    }
                }

                // CAS the middle bits.
                if let Some(pos) = mid_sto
                    .iter()
                    .position(|sto| sto.compare_exchange(0, !0, AcqRel, Acquire).is_err())
                {
                    break 'trial start + 1 + pos;
                }

                // CAS the end bits, if any.
                if let Some(end_sto) = end_sto {
                    cur = end_sto.load(Relaxed);
                    loop {
                        if cur & end_mask != 0 {
                            break 'trial end;
                        }
                        match end_sto.compare_exchange(cur, cur | end_mask, AcqRel, Acquire) {
                            Ok(_) => break,
                            Err(e) => cur = e,
                        }
                    }
                }

                return Some(start_bit);
            };

            // Roll back possibly done middle bits.
            let mid_done = self.0[(start + 1)..err_pos].iter().rev();
            mid_done.for_each(|sto| sto.store(0, Release));

            // Roll back possibly done start bits.
            if err_pos > start {
                loop {
                    match start_sto.compare_exchange(cur, cur & !start_mask, AcqRel, Acquire) {
                        Ok(_) => break,
                        Err(e) => cur = e,
                    }
                }
            }

            retries += 1;
            if retries >= MAX_RETRIES {
                return None;
            }
        }
    }

    pub fn allocate(&self, start: usize, count: u32) -> Option<(usize, u32)> {
        if count == 1 {
            return self.allocate_infield(start, 1);
        }
        if count == 2 {
            return self.allocate_infield(start, 2);
        }
        if count <= BITS {
            return self.allocate_infield(start, count);
        }

        self.find_from(start, |idx, _| {
            Some((idx, self.allocate_across_in(start, count)?))
        })
    }

    fn walk_storage(
        &self,
        range: Range<u32>,
        mut f: impl FnMut(&AtomicUsize, Range<u32>) -> (bool, bool),
    ) -> (bool, bool) {
        match Self::ranges(range) {
            Ranges::Infield(sto, range) => f(&self.0[sto], range),
            Ranges::Across {
                first: (first_sto, first_bit),
                mid,
                last: (last_sto, last_bit),
            } => {
                let (fz, fo) = f(&self.0[first_sto], first_bit..BITS);
                let (mz, mo) = self.0[mid].iter().fold((false, false), |(mz, mo), sto| {
                    let (z, o) = f(sto, 0..BITS);
                    (mz || z, mo || o)
                });
                let (lz, lo) = if last_bit > 0 {
                    f(&self.0[last_sto], 0..last_bit)
                } else {
                    Default::default()
                };
                (fz || mz || lz, fo || mo || lo)
            }
        }
    }

    #[inline]
    pub fn set<const VALUE: bool>(&self, range: Range<u32>) -> (bool, bool) {
        self.walk_storage(range, StorageExt::set::<VALUE>)
    }
}

#[inline]
fn mask(range: Range<u32>) -> usize {
    debug_assert!(range.start < usize::BITS);
    debug_assert!(range.end <= usize::BITS);

    ((!0usize).wrapping_shl(range.start)) & !((!0usize).checked_shl(range.end).unwrap_or(0))
}

trait StorageExt {
    fn allocate(&self, count: u32) -> Option<u32>;

    fn allocate_from(&self, cur: usize, count: u32) -> Option<u32>;

    fn set<const VALUE: bool>(&self, range: Range<u32>) -> (bool, bool);
}

/// Finds the lowest bit position `bit <= BITS - count` where `count`
/// consecutive bits in `cur` are zero (`3 <= count < BITS`).
#[inline(never)]
fn find_zero_run_wide(cur: usize, count: u32) -> Option<u32> {
    debug_assert!((3..BITS).contains(&count));

    // Prefix-OR doubling: bit `b` of `busy` is 1 iff any of bits
    // `b..b+count` in `cur` is 1.
    let mut busy = cur | (cur >> 1);
    if count <= 4 {
        busy |= busy >> (count - 2);
    } else {
        busy |= busy >> 2;
        if count <= 8 {
            busy |= busy >> (count - 4);
        } else {
            busy |= busy >> 4;
            if count <= 16 {
                busy |= busy >> (count - 8);
            } else {
                busy |= busy >> 8;
                #[cfg(target_pointer_width = "64")]
                if count > 32 {
                    busy |= busy >> 16;
                    busy |= busy >> (count - 32);
                } else {
                    busy |= busy >> (count - 16);
                }
                #[cfg(not(target_pointer_width = "64"))]
                {
                    debug_assert!(count <= 32);
                    busy |= busy >> (count - 16);
                }
            }
        }
    }

    let valid = !0usize >> (count - 1);
    let free = (!busy) & valid;
    (free != 0).then(|| free.trailing_zeros())
}

/// Finds the lowest bit position `bit <= BITS - count` where `count`
/// consecutive bits in `cur` are zero (`1 <= count <= BITS`).
#[inline]
fn find_zero_run(cur: usize, count: u32) -> Option<u32> {
    debug_assert!((1..=BITS).contains(&count));
    if cur == !0 {
        return None;
    }
    if count == 1 {
        return Some(cur.trailing_ones());
    }
    if count == 2 {
        let free = !(cur | (cur >> 1)) & (!0usize >> 1);
        return (free != 0).then(|| free.trailing_zeros());
    }
    if count == BITS {
        return (cur == 0).then_some(0);
    }
    find_zero_run_wide(cur, count)
}

impl StorageExt for AtomicUsize {
    #[inline]
    fn allocate(&self, count: u32) -> Option<u32> {
        let cur = self.load(Relaxed);
        if cur == !0 {
            return None;
        }
        self.allocate_from(cur, count)
    }

    #[inline]
    fn allocate_from(&self, mut cur: usize, count: u32) -> Option<u32> {
        debug_assert!((1..=BITS).contains(&count));
        let mask = !0usize >> (BITS - count);

        loop {
            let bit = find_zero_run(cur, count)?;
            match self.compare_exchange_weak(cur, cur | (mask << bit), AcqRel, Acquire) {
                Ok(_) => break Some(bit),
                Err(c) => cur = c,
            }
        }
    }

    #[inline]
    fn set<const VALUE: bool>(&self, range: Range<u32>) -> (bool, bool) {
        let mask = mask(range);
        let prev = match VALUE {
            true => self.fetch_or(mask, AcqRel),
            false => self.fetch_and(!mask, AcqRel),
        };
        (prev & mask != mask, prev & mask != 0)
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use super::{BITS, Bitmap, StorageExt, find_zero_run};

    fn reference_find_zero_run(cur: usize, count: u32) -> Option<u32> {
        let mask = !(!0usize << count);
        let end = BITS - count;
        let mut bit = cur.trailing_ones();
        loop {
            if bit > end {
                return None;
            }
            let test = cur & (mask << bit);
            if test == 0 {
                return Some(bit);
            }
            bit = BITS - test.leading_zeros();
        }
    }

    #[test]
    fn find_zero_run_parity() {
        let quarter = BITS / 4;
        let middle_hole = !((!0usize >> (BITS - quarter)) << quarter);
        let edge_patterns: [usize; 12] = [
            0,
            !0,
            1,
            !1,
            1usize << (BITS - 1),
            !(1usize << (BITS - 1)),
            0x5555_5555_5555_5555u64 as usize,
            0xAAAA_AAAA_AAAA_AAAAu64 as usize,
            0x4924_9249_2492_4924u64 as usize,
            0xDB6D_B6DB_6DB6_DB6Du64 as usize,
            middle_hole,
            0x0F0F_0F0F_0F0F_0F0Fu64 as usize,
        ];

        for &pat in &edge_patterns {
            for count in 1..BITS {
                assert_eq!(
                    find_zero_run(pat, count),
                    reference_find_zero_run(pat, count),
                    "mismatch for pat={pat:#x}, count={count}"
                );
            }
        }

        // Deterministic xorshift64* sweep across all counts 1..BITS.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..4096 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let pat = state.wrapping_mul(0x2545_F491_4F6C_DD1D) as usize;
            for count in 1..BITS {
                assert_eq!(
                    find_zero_run(pat, count),
                    reference_find_zero_run(pat, count),
                    "mismatch for pat={pat:#x}, count={count}"
                );
            }
        }

        assert_eq!(find_zero_run(0, BITS), Some(0));
        assert_eq!(find_zero_run(1, BITS), None);
        assert_eq!(find_zero_run(1usize << (BITS - 1), BITS), None);
    }

    #[test]
    fn bitmap_wrap_around_allocate_and_set() {
        let storage: [AtomicUsize; 8] = core::array::from_fn(|_| AtomicUsize::new(!0));
        let bm = Bitmap::new(&storage);

        storage[2].store(!(0b1111usize << 10), Relaxed);
        assert_eq!(bm.allocate(5, 4), Some((2, 10)));
        assert_eq!(storage[2].load(Relaxed), !0);
        assert_eq!(bm.allocate(5, 1), None);

        // Verify start >= len wraps modulo len, matching cycle().skip(start).
        let high_bit = BITS - 2;
        storage[1].store(!(0b11usize << high_bit), Relaxed);
        assert_eq!(bm.allocate(11, 2), Some((1, high_bit)));
        assert_eq!(storage[1].load(Relaxed), !0);

        // Verify set::<false> releases bits for re-allocation.
        let release_start = 2 * BITS + 2;
        bm.set::<false>(release_start..release_start + 5);
        assert_eq!(bm.allocate(0, 5), Some((2, 2)));
        assert_eq!(storage[2].allocate(1), None);
    }

    #[test]
    fn full_word_allocation_marks_all_bits() {
        let storage: [AtomicUsize; 3] = [
            AtomicUsize::new(0b10),
            AtomicUsize::new(0),
            AtomicUsize::new(1usize << (BITS - 1)),
        ];
        let bm = Bitmap::new(&storage);

        assert_eq!(bm.allocate(0, BITS), Some((1, 0)));
        assert_eq!(storage[0].load(Relaxed), 0b10);
        assert_eq!(storage[1].load(Relaxed), !0);
        assert_eq!(storage[2].load(Relaxed), 1usize << (BITS - 1));
        assert_eq!(bm.allocate(0, BITS), None);
    }
}
