// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Subscription to the iteration details that engines report in their
//! scheduler stats.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::protocol::stats::{QueuedWorkload, SchedulerIterationDetails, SchedulerStats};
use crate::transport::ConnectedEngine;

/// Scheduler stats a subscriber may fall behind by before it loses some.
const LIVE_CAPACITY: usize = 1024;

/// The fields of one `SchedulerStats` that carry its iteration details.
#[derive(Debug)]
pub struct IterationDetails {
    pub iteration_records: Vec<SchedulerIterationDetails>,
    pub queued_workload: Option<QueuedWorkload>,
    pub engine_idle: Option<bool>,
}

/// What a subscriber to the iteration details of one engine starts from.
pub struct IterationDetailsSubscription {
    /// What the engine last reported as `SchedulerStats::engine_idle`,
    /// `false` if it has not reported yet.
    pub engine_idle: bool,
    /// The iteration details the engine sends from the subscription on.
    pub live: broadcast::Receiver<Arc<IterationDetails>>,
    /// The relay's record of the idle state, to skip ahead to.
    relay_engine_idle: Arc<Mutex<bool>>,
}

impl IterationDetailsSubscription {
    /// Skip the iteration details not yet received and start again, as a new
    /// subscription does.
    pub fn skip_ahead(&mut self) {
        let live = {
            let engine_idle = self.relay_engine_idle.lock();
            self.engine_idle = *engine_idle;
            self.live.resubscribe()
        };
        // Dropped after the lock: the old receiver releases all it has not read.
        self.live = live;
    }
}

/// The iteration-details relays of the connected engines.
pub(crate) struct IterationDetailsRelays {
    /// By data-parallel rank; `None` for an engine that does not report
    /// iteration details.
    ranks: BTreeMap<u32, Option<Relay>>,
}

/// Forwards one engine's iteration details to any number of subscribers, and
/// keeps its idle state for those to come: an idle engine sends nothing.
#[derive(Default)]
struct Relay {
    /// Starts as `false`, like the engine's own record of what it reported.
    /// Shared with the subscribers, which read it again to skip ahead.
    // TODO: reset it once the engine of a rank can be replaced.
    engine_idle: Arc<Mutex<bool>>,
    /// Created by the first subscriber.
    live: OnceLock<broadcast::Sender<Arc<IterationDetails>>>,
}

impl IterationDetailsRelays {
    pub(crate) fn new(engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let relay = ready.reports_iteration_details.then(Relay::default);
                (ready.data_parallel_rank, relay)
            })
            .collect();
        Self { ranks }
    }

    /// Whether any engine reports iteration details.
    pub(crate) fn any_reported(&self) -> bool {
        self.ranks.values().any(Option::is_some)
    }

    /// Take scheduler stats that the engine `engine_index` sent.
    pub(crate) fn publish(&self, engine_index: u32, stats: Box<SchedulerStats>) {
        let Some(Some(relay)) = self.ranks.get(&engine_index) else {
            return;
        };
        // Held across the update and the send, so that a subscriber finds
        // each idle report either in its initial state or in its live details.
        let mut engine_idle = relay.engine_idle.lock();
        if let Some(reported) = stats.engine_idle {
            *engine_idle = reported;
        }
        if let Some(live) = relay.live.get()
            && live.receiver_count() > 0
        {
            let _ = live.send(Arc::new(IterationDetails {
                iteration_records: stats.iteration_records,
                queued_workload: stats.queued_workload,
                engine_idle: stats.engine_idle,
            }));
        }
    }

    /// The idle state of the engine of `rank`, and the iteration details it
    /// sends from now on.
    pub(crate) fn subscribe(&self, rank: u32) -> Result<IterationDetailsSubscription> {
        let relay = self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
            rank,
            connected_ranks: self.ranks.keys().copied().collect(),
        })?;
        let relay = relay.as_ref().ok_or(Error::IterationDetailsNotReported { rank })?;
        let engine_idle = relay.engine_idle.lock();
        let live = relay.live.get_or_init(|| broadcast::Sender::new(LIVE_CAPACITY));
        Ok(IterationDetailsSubscription {
            engine_idle: *engine_idle,
            live: live.subscribe(),
            relay_engine_idle: relay.engine_idle.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::broadcast::error::TryRecvError;

    use super::*;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::handshake::EngineCoreReadyResponse;
    use crate::transport::EngineId;

    /// The relays of two engines that report iteration details.
    fn relays() -> IterationDetailsRelays {
        let engines = [0, 1].map(|data_parallel_rank| ConnectedEngine {
            engine_id: EngineId::from(b"engine"),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank,
                reports_iteration_details: true,
                ..default_ready_response()
            },
        });
        IterationDetailsRelays::new(&engines)
    }

    fn idle_report(engine_idle: bool) -> Box<SchedulerStats> {
        Box::new(SchedulerStats {
            engine_idle: Some(engine_idle),
            ..Default::default()
        })
    }

    #[test]
    fn a_subscriber_starts_from_the_idle_state_its_rank_last_reported() {
        let relays = relays();

        // An engine reports idle once, typically before anyone subscribes,
        // and its other stats leave `engine_idle` unset.
        relays.publish(1, idle_report(true));
        relays.publish(1, Box::default());
        let mut rank_0 = relays.subscribe(0).unwrap();
        let mut rank_1 = relays.subscribe(1).unwrap();
        assert!(!rank_0.engine_idle);
        assert!(rank_1.engine_idle);
        assert_eq!(rank_1.live.try_recv().unwrap_err(), TryRecvError::Empty);

        relays.publish(1, idle_report(false));
        assert_eq!(rank_1.live.try_recv().unwrap().engine_idle, Some(false));
        assert_eq!(rank_0.live.try_recv().unwrap_err(), TryRecvError::Empty);
        assert!(!relays.subscribe(1).unwrap().engine_idle);
    }

    #[test]
    fn a_subscriber_that_skips_ahead_starts_again_and_ends_with_the_relays() {
        let relays = relays();
        let mut subscriber = relays.subscribe(0).unwrap();

        relays.publish(0, idle_report(true));
        subscriber.skip_ahead();
        assert!(subscriber.engine_idle);
        assert_eq!(subscriber.live.try_recv().unwrap_err(), TryRecvError::Empty);

        drop(relays);
        assert_eq!(
            subscriber.live.try_recv().unwrap_err(),
            TryRecvError::Closed
        );
    }
}
