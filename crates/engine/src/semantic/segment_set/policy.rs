//! When a set is worth compacting.

use super::SetInfo;

/// When to compact, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionPolicy {
    /// Compact once the deltas together are this fraction of the base or more.
    pub max_delta_ratio: f64,
    /// Compact once the set has more segments than this.
    pub max_segments: u32,
    /// Compact once this fraction of the slots is dead.
    pub max_dead_ratio: f64,
    /// Refuse to start without this many times the output's size free.
    pub min_free_space_factor: f64,
    /// Compact whatever the thresholds say.
    pub force: bool,
}

impl Default for CompactionPolicy {
    fn default() -> Self {
        Self {
            max_delta_ratio: 0.20,
            max_segments: 4,
            max_dead_ratio: 0.05,
            min_free_space_factor: 1.15,
            force: false,
        }
    }
}

impl CompactionPolicy {
    /// Why this policy would compact a set described by `info`, or `None`.
    pub fn wants(&self, info: &SetInfo) -> Option<String> {
        if self.force {
            return Some("forced".to_string());
        }
        if info.segments.len() > self.max_segments as usize {
            return Some(format!(
                "{} segments, more than {}",
                info.segments.len(),
                self.max_segments
            ));
        }
        let base = info.segments.first().map_or(0, |segment| segment.size);
        let deltas: u64 = info
            .segments
            .iter()
            .skip(1)
            .map(|segment| segment.size)
            .sum();
        if base > 0 && deltas as f64 > self.max_delta_ratio * base as f64 {
            return Some(format!(
                "the deltas hold {deltas} bytes, more than {} of the base's {base}",
                self.max_delta_ratio
            ));
        }
        let slots = info.slots_live + info.slots_dead;
        if slots > 0 && info.slots_dead as f64 > self.max_dead_ratio * slots as f64 {
            return Some(format!(
                "{} of {slots} slots are dead, more than {}",
                info.slots_dead, self.max_dead_ratio
            ));
        }
        None
    }
}
