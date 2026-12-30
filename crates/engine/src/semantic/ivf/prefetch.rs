//! Asking the OS to read pages of a mapped file before a search touches them.
//!
//! A filtered search reads many short, scattered stretches — a book's runs across hundreds
//! of lists. Faulted in one by one, a cold read waits on each in turn; announced together,
//! the OS can have them all in flight at once. [`willneed`] rounds the ranges out to
//! [`GRANULE`], merges what then touches, and advises each extent once.
//!
//! On Unix that is `madvise(MADV_WILLNEED)`. Elsewhere — Windows — it does nothing, on
//! purpose: the call that does this there, `PrefetchVirtualMemory`, needs a Windows binding
//! this crate does not link, and the portable stand-in, a thread touching a byte per page,
//! would need shared ownership of the mapping (or block the caller), costs a thread per
//! search and still faults one page at a time. Windows already reads mapped files ahead in
//! clusters on each fault, and the search touches these pages next either way.

use crate::semantic::ivf::layout::IvfLayout;
use crate::semantic::ivf::layout::Run;
use memmap2::Mmap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// What ranges are rounded out to before merging: 16 KiB, the page of Apple silicon, and
/// four of the 4 KiB pages elsewhere. The advice itself is page-aligned by the mapping.
pub const GRANULE: usize = 16 * 1024;

/// What scattered single-slot reads are rounded out to; the advice rounds it out further
/// where the mapping's page is larger.
pub const PAGE: usize = 4096;

/// `ranges` clipped to `len`, rounded out to [`GRANULE`], sorted and merged where they
/// overlap or touch.
pub fn coalesce(ranges: impl IntoIterator<Item = Range<usize>>, len: usize) -> Vec<Range<usize>> {
    coalesce_to(ranges, len, GRANULE)
}

fn coalesce_to(
    ranges: impl IntoIterator<Item = Range<usize>>,
    len: usize,
    granule: usize,
) -> Vec<Range<usize>> {
    let mut extents: Vec<Range<usize>> = ranges
        .into_iter()
        .filter_map(|range| {
            let end = range.end.min(len);
            (range.start < end).then(|| {
                let start = range.start / granule * granule;
                start..end.div_ceil(granule).saturating_mul(granule).min(len)
            })
        })
        .collect();
    extents.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(extents.len());
    for extent in extents {
        match merged.last_mut() {
            Some(last) if extent.start <= last.end => last.end = last.end.max(extent.end),
            _ => merged.push(extent),
        }
    }
    merged
}

/// Advise the OS that `ranges` of `map` will be read soon. Best effort: returns how many
/// extents were advised, and 0 where the platform has no such advice.
pub fn willneed(map: &Mmap, ranges: impl IntoIterator<Item = Range<usize>>) -> usize {
    advise(map, coalesce(ranges, map.len()))
}

#[cfg(test)]
thread_local! {
    /// The extents this thread asked for, on every platform.
    pub(crate) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn advise(map: &Mmap, extents: Vec<Range<usize>>) -> usize {
    #[cfg(test)]
    ASKED.set(ASKED.get() + extents.len());
    #[cfg(unix)]
    {
        extents
            .iter()
            .filter(|extent| {
                map.advise_range(memmap2::Advice::WillNeed, extent.start, extent.len())
                    .is_ok()
            })
            .count()
    }
    #[cfg(not(unix))]
    {
        let _ = (map, extents);
        0
    }
}

/// The [`PAGE`]s (or [`GRANULE`]s) of a mapping already advised, so each is asked for once —
/// the first time a search needs it — and a warm search pays no system calls for pages it
/// already holds. Pages the OS has dropped since are not asked for again: they fault back in
/// as they are read.
#[derive(Debug)]
pub struct OncePages {
    advised: Box<[AtomicU64]>,
    granule: usize,
}

impl OncePages {
    /// By [`PAGE`]s, for scattered single slots of a mapping of `len` bytes.
    pub fn new(len: usize) -> Self {
        Self::by(len, PAGE)
    }

    /// By [`GRANULE`]s: first asked for, ranges give the extents [`willneed`] gives them.
    pub fn by_granules(len: usize) -> Self {
        Self::by(len, GRANULE)
    }

    fn by(len: usize, granule: usize) -> Self {
        Self {
            advised: (0..len.div_ceil(granule).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            granule,
        }
    }

    /// [`willneed`] for the pages of `ranges` not advised before.
    pub fn willneed(&self, map: &Mmap, ranges: impl IntoIterator<Item = Range<usize>>) -> usize {
        let (len, granule) = (map.len(), self.granule);
        let fresh = ranges
            .into_iter()
            .flat_map(|range| range.start / granule..range.end.min(len).div_ceil(granule))
            .filter(|&page| {
                let (word, bit) = (&self.advised[page / 64], 1u64 << (page % 64));
                // Read first: a warm search only reads.
                word.load(Ordering::Relaxed) & bit == 0
                    && word.fetch_or(bit, Ordering::Relaxed) & bit == 0
            })
            .map(|page| page * granule..(page + 1) * granule);
        advise(map, coalesce_to(fresh, len, granule))
    }
}

/// Every centroid, which a search's coarse step reads in full.
pub fn centroids(layout: &IvfLayout) -> Range<usize> {
    layout.centroids_range()
}

/// The codes of `lists`, and their ids when `ids`.
pub fn lists(
    layout: &IvfLayout,
    lists: impl IntoIterator<Item = usize>,
    ids: bool,
) -> Vec<Range<usize>> {
    lists
        .into_iter()
        .map(|list| {
            if ids {
                layout.codes_range(list).start..layout.ids_range(list).end
            } else {
                layout.codes_range(list)
            }
        })
        .collect()
}

/// The codes of `runs`, and their ids when `ids`. Runs outside their lists are passed over.
pub fn runs(layout: &IvfLayout, runs: &[Run], ids: bool) -> Vec<Range<usize>> {
    let size = layout.code_size();
    let mut out = Vec::with_capacity(runs.len() * if ids { 2 } else { 1 });
    for run in runs.iter().filter(|run| run.inside(layout)) {
        let (list, offset, count) = (run.list as usize, run.offset as usize, run.count as usize);
        let codes = layout.codes_range(list).start + offset * size;
        out.push(codes..codes + count * size);
        if ids {
            let at = layout.ids_range(list).start + offset * 8;
            out.push(at..at + count * 8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_round_out_merge_and_clip() {
        let g = GRANULE;
        assert_eq!(
            coalesce(
                [5..10, 3 * g + 1..3 * g + 2, g - 1..g + 1, 10 * g..20 * g],
                15 * g
            ),
            vec![0..2 * g, 3 * g..4 * g, 10 * g..15 * g]
        );
        assert!(coalesce([7..7, 30 * g..31 * g], 15 * g).is_empty());
        assert_eq!(
            coalesce(std::iter::once(0..1), 100).first(),
            Some(&(0..100))
        );
    }

    #[test]
    fn a_page_is_marked_advised_once() {
        let dir = crate::semantic::oxv::testing::TempDir::new("once_pages");
        let path = dir.path().join("file");
        let file = std::fs::File::create_new(&path).unwrap();
        file.set_len(10 * PAGE as u64).unwrap();
        // SAFETY: a private temporary file nothing else writes.
        let map = unsafe { Mmap::map(&file) }.unwrap();
        let once = OncePages::new(map.len());
        let first = once.willneed(&map, [10..20, PAGE + 5..3 * PAGE, 9 * PAGE..20 * PAGE]);
        let again = once.willneed(&map, [0..PAGE, 2 * PAGE..3 * PAGE]);
        if cfg!(unix) {
            assert_eq!((first, again), (2, 0));
        }
        assert_eq!(
            once.willneed(&map, std::iter::once(4 * PAGE..4 * PAGE + 1)),
            usize::from(cfg!(unix))
        );
    }

    #[test]
    fn by_granules_the_first_asking_is_willneed_s() {
        let dir = crate::semantic::oxv::testing::TempDir::new("once_granules");
        let path = dir.path().join("file");
        let file = std::fs::File::create_new(&path).unwrap();
        file.set_len(9 * GRANULE as u64 + 5).unwrap();
        // SAFETY: a private temporary file nothing else writes.
        let map = unsafe { Mmap::map(&file) }.unwrap();
        // Two in one granule, one across two, one past a gap, one over the end.
        let ranges = [
            10..20,
            GRANULE - 9..GRANULE - 1,
            3 * GRANULE - 1..3 * GRANULE + 1,
            6 * GRANULE..6 * GRANULE + 1,
            9 * GRANULE..20 * GRANULE,
        ];
        let once = OncePages::by_granules(map.len());
        assert_eq!(
            once.willneed(&map, ranges.clone()),
            willneed(&map, ranges.clone())
        );
        assert_eq!(once.willneed(&map, ranges), 0);
    }
}
