// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Internal, non-Prometheus accumulators for the periodic text logs.

use std::sync::{Arc, Mutex};

use super::SpecDecodingStats;

/// Raw scheduler stats accumulated for one periodic text-log interval.
#[derive(Default)]
pub struct SchedulerLogStatsInterval {
    pub spec_num_drafts: u64,
    pub spec_num_draft_tokens: u64,
    pub spec_num_accepted_tokens: u64,
    pub spec_num_verified_tokens: u64,
    pub spec_draft_tokens_per_pos: Vec<u64>,
    pub spec_accepted_tokens_per_pos: Vec<u64>,
}

/// Add `counts` into `totals` position by position, growing `totals` as needed.
fn add_per_pos(totals: &mut Vec<u64>, counts: &[u64]) {
    if totals.len() < counts.len() {
        totals.resize(counts.len(), 0);
    }
    for (total, count) in totals.iter_mut().zip(counts) {
        *total += count;
    }
}

impl SchedulerLogStatsInterval {
    /// Merge another drained interval into this one.
    pub fn merge(&mut self, other: Self) {
        self.spec_num_drafts += other.spec_num_drafts;
        self.spec_num_draft_tokens += other.spec_num_draft_tokens;
        self.spec_num_accepted_tokens += other.spec_num_accepted_tokens;
        self.spec_num_verified_tokens += other.spec_num_verified_tokens;
        add_per_pos(
            &mut self.spec_draft_tokens_per_pos,
            &other.spec_draft_tokens_per_pos,
        );
        add_per_pos(
            &mut self.spec_accepted_tokens_per_pos,
            &other.spec_accepted_tokens_per_pos,
        );
    }
}

/// Internal, non-Prometheus accumulator for periodic text logs that need raw
/// scheduler DTOs.
#[derive(Clone, Default)]
pub struct SchedulerLogStatsAccumulator {
    inner: Arc<Mutex<SchedulerLogStatsInterval>>,
}

impl SchedulerLogStatsAccumulator {
    /// Keep totals and per-position counts on the same side of each log tick.
    pub fn observe_spec_decode(&self, stats: &SpecDecodingStats) {
        let mut inner = self.inner.lock().expect("scheduler log stats accumulator poisoned");
        inner.spec_num_drafts += stats.num_drafts;
        inner.spec_num_draft_tokens += stats.num_draft_tokens;
        inner.spec_num_accepted_tokens += stats.num_accepted_tokens;
        inner.spec_num_verified_tokens += stats.num_verified_tokens;
        add_per_pos(
            &mut inner.spec_draft_tokens_per_pos,
            &stats.num_draft_tokens_per_pos,
        );
        add_per_pos(
            &mut inner.spec_accepted_tokens_per_pos,
            &stats.num_accepted_tokens_per_pos,
        );
    }

    /// Drain and reset the current text-log interval.
    pub fn drain(&self) -> SchedulerLogStatsInterval {
        let mut inner = self.inner.lock().expect("scheduler log stats accumulator poisoned");
        std::mem::take(&mut *inner)
    }
}

#[cfg(test)]
mod tests {
    use super::{SchedulerLogStatsAccumulator, SpecDecodingStats};

    #[test]
    fn log_stats_accumulator_drains_interval_data() {
        let accumulator = SchedulerLogStatsAccumulator::default();
        for len in [1, 2] {
            accumulator.observe_spec_decode(&SpecDecodingStats {
                num_spec_tokens: len as u64,
                num_drafts: 1,
                num_draft_tokens: len as u64,
                num_accepted_tokens: len as u64,
                num_verified_tokens: len as u64,
                num_draft_tokens_per_pos: vec![1; len],
                num_accepted_tokens_per_pos: vec![1; len],
                num_verified_tokens_per_pos: vec![1; len],
            });
        }

        let interval = accumulator.drain();
        assert_eq!(interval.spec_num_drafts, 2);
        assert_eq!(interval.spec_num_draft_tokens, 3);
        assert_eq!(interval.spec_num_accepted_tokens, 3);
        assert_eq!(interval.spec_num_verified_tokens, 3);
        assert_eq!(interval.spec_draft_tokens_per_pos, vec![2, 1]);
        assert_eq!(interval.spec_accepted_tokens_per_pos, vec![2, 1]);

        let empty = accumulator.drain();
        assert_eq!(empty.spec_num_drafts, 0);
        assert!(empty.spec_draft_tokens_per_pos.is_empty());
    }
}
