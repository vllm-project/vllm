// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Internal, non-Prometheus accumulators for the periodic text logs.

use std::sync::{Arc, Mutex};

use super::{KvConnectorStats, NixlStats};

/// Raw scheduler stats accumulated for one periodic text-log interval.
#[derive(Default)]
pub struct SchedulerLogStatsInterval {
    pub spec_draft_tokens_per_pos: Vec<u64>,
    pub spec_accepted_tokens_per_pos: Vec<u64>,
    /// NIXL transfers. `None` before the first drain: each transfer takes
    /// memory, which only a logger that drains the intervals gives back.
    pub nixl: Option<NixlStats>,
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
        add_per_pos(
            &mut self.spec_draft_tokens_per_pos,
            &other.spec_draft_tokens_per_pos,
        );
        add_per_pos(
            &mut self.spec_accepted_tokens_per_pos,
            &other.spec_accepted_tokens_per_pos,
        );
        if let Some(nixl) = &other.nixl {
            self.nixl.get_or_insert_default().aggregate(nixl);
        }
    }
}

/// Internal, non-Prometheus accumulator for periodic text logs that need raw
/// scheduler DTOs.
#[derive(Clone, Default)]
pub struct SchedulerLogStatsAccumulator {
    inner: Arc<Mutex<SchedulerLogStatsInterval>>,
}

impl SchedulerLogStatsAccumulator {
    /// Observe spec-decoding fields needed for per-position text-log rates.
    pub fn observe_spec_decode(
        &self,
        draft_tokens_per_pos: &[u64],
        accepted_tokens_per_pos: &[u64],
    ) {
        let mut inner = self.inner.lock().expect("scheduler log stats accumulator poisoned");
        add_per_pos(&mut inner.spec_draft_tokens_per_pos, draft_tokens_per_pos);
        add_per_pos(
            &mut inner.spec_accepted_tokens_per_pos,
            accepted_tokens_per_pos,
        );
    }

    /// Observe the KV connector fields needed for the transfer text log.
    pub fn observe_kv_connector(&self, stats: &KvConnectorStats) {
        let mut inner = self.inner.lock().expect("scheduler log stats accumulator poisoned");
        if let (KvConnectorStats::Nixl(stats), Some(nixl)) = (stats, &mut inner.nixl) {
            nixl.aggregate(stats);
        }
    }

    /// Drain and reset the current text-log interval.
    pub fn drain(&self) -> SchedulerLogStatsInterval {
        let mut inner = self.inner.lock().expect("scheduler log stats accumulator poisoned");
        std::mem::replace(
            &mut *inner,
            SchedulerLogStatsInterval {
                nixl: Some(NixlStats::default()),
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{KvConnectorStats, NixlStats, SchedulerLogStatsAccumulator};

    #[test]
    fn log_stats_accumulator_drains_interval_data() {
        let accumulator = SchedulerLogStatsAccumulator::default();

        accumulator.observe_spec_decode(&[2, 2], &[1, 2]);
        accumulator.observe_spec_decode(&[3, 3, 1], &[3, 4, 5]);

        let interval = accumulator.drain();

        assert_eq!(interval.spec_draft_tokens_per_pos, vec![5, 5, 1]);
        assert_eq!(interval.spec_accepted_tokens_per_pos, vec![4, 6, 5]);
        assert!(accumulator.drain().spec_draft_tokens_per_pos.is_empty());
    }

    #[test]
    fn log_stats_accumulator_collects_transfers_after_the_first_drain() {
        let accumulator = SchedulerLogStatsAccumulator::default();
        let stats = KvConnectorStats::Nixl(NixlStats {
            transfer_duration: vec![0.5],
            ..Default::default()
        });

        accumulator.observe_kv_connector(&stats);
        assert_eq!(accumulator.drain().nixl, None);

        accumulator.observe_kv_connector(&stats);
        accumulator.observe_kv_connector(&stats);
        let transfers = accumulator.drain().nixl.expect("transfers of the interval");
        assert_eq!(transfers.transfer_duration, [0.5, 0.5]);
        assert_eq!(accumulator.drain().nixl, Some(NixlStats::default()));
    }
}
