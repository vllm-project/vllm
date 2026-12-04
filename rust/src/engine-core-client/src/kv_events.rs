// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Subscription to the engines' KV-event publishers.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{OnceCell, broadcast};
use tokio_util::task::AbortOnDropHandle;
use tracing::warn;
use zeromq::prelude::{Socket, SocketRecv};
use zeromq::{SocketOptions, SubSocket};

use crate::error::{Error, Result, bail_unexpected_kv_event_message};
use crate::protocol::handshake::KvEventsConfig;
use crate::protocol::kv_events::KvEventBatch;
use crate::transport::ConnectedEngine;

/// How long connecting to the publisher may take.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Live batches a subscriber may fall behind by before it skips ahead.
const LIVE_CAPACITY: usize = 1024;

/// Pause after a failed read from the publisher, which fails repeatedly while
/// the connection is down.
pub const RETRY_DELAY: Duration = Duration::from_secs(1);

/// Called on a blocking thread with each decoded batch before it is forwarded
/// to live subscribers.
pub type KvEventObserver = Arc<dyn Fn(&SequencedKvEventBatch) + Send + Sync>;

/// A KV event batch with the sequence number it was published with.
#[derive(Debug, Clone, PartialEq)]
pub struct SequencedKvEventBatch {
    pub sequence_number: u64,
    pub batch: KvEventBatch,
}

struct RankRelay {
    publisher: Option<PublisherAddress>,
    relay: OnceCell<KvEventRelay>,
    observer: OnceLock<KvEventObserver>,
}

/// The KV event relays of the connected engines.
pub(crate) struct KvEventRelays {
    /// By data-parallel rank: the private address its engine publishes on for
    /// this frontend, its relay, and an optional observer applied before
    /// forwarding.
    ranks: BTreeMap<u32, RankRelay>,
}

impl KvEventRelays {
    pub(crate) fn new(engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let publisher = PublisherAddress::of(ready.kv_events_config.as_ref());
                (
                    ready.data_parallel_rank,
                    RankRelay {
                        publisher,
                        relay: OnceCell::new(),
                        observer: OnceLock::new(),
                    },
                )
            })
            .collect();
        Self { ranks }
    }

    fn rank_entry(&self, rank: u32) -> Result<(&PublisherAddress, &RankRelay)> {
        let entry = self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
            rank,
            connected_ranks: self.ranks.keys().copied().collect(),
        })?;
        let publisher = entry.publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        Ok((publisher, entry))
    }

    /// Validates that `rank` is connected and publishes KV events.
    pub(crate) fn check_rank(&self, rank: u32) -> Result<()> {
        self.rank_entry(rank).map(|_| ())
    }

    /// Registers an observer to run on a blocking thread before each batch of
    /// `rank` is broadcast. Must be called before the relay connects.
    pub(crate) fn observe(&self, rank: u32, observer: KvEventObserver) -> Result<()> {
        let (_, entry) = self.rank_entry(rank)?;
        let _ = entry.observer.set(observer);
        Ok(())
    }

    async fn relay(&self, rank: u32, runtime: &Handle) -> Result<&KvEventRelay> {
        let (publisher, entry) = self.rank_entry(rank)?;
        let observer = entry.observer.get().cloned();
        // A failed connect is retried by the next caller.
        entry
            .relay
            .get_or_try_init(|| async {
                AbortOnDropHandle::new(
                    runtime.spawn(KvEventRelay::connect(publisher.clone(), observer)),
                )
                .await?
            })
            .await
    }

    /// Connects the relay of `rank` on `runtime` without creating a subscriber.
    pub(crate) async fn connect(&self, rank: u32, runtime: &Handle) -> Result<()> {
        self.relay(rank, runtime).await.map(|_| ())
    }

    /// Whether the relay of `rank` has connected to its engine's publisher.
    pub(crate) fn is_connected(&self, rank: u32) -> bool {
        self.ranks.get(&rank).is_some_and(|entry| entry.relay.get().is_some())
    }

    /// The batches the engine of `rank` publishes from now on. The relay and
    /// its socket run on `runtime`.
    pub(crate) async fn subscribe(
        &self,
        rank: u32,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        Ok(self.relay(rank, runtime).await?.live.subscribe())
    }

    /// The tasks of the relays started so far.
    pub(crate) fn into_tasks(self) -> impl Iterator<Item = AbortOnDropHandle<()>> {
        (self.ranks.into_values()).filter_map(|entry| Some(entry.relay.into_inner()?.task))
    }
}

/// Where an engine publishes its KV events for this frontend.
#[derive(Clone)]
struct PublisherAddress {
    endpoint: String,
    topic: String,
}

impl PublisherAddress {
    /// The private address of an engine that publishes KV events to this
    /// frontend, as its ZMQ publisher reports it bound.
    fn of(config: Option<&KvEventsConfig>) -> Option<Self> {
        let config =
            config.filter(|config| config.enable_kv_cache_events && config.publisher == "zmq")?;
        Some(Self {
            endpoint: config.frontend_endpoint.clone()?,
            topic: config.topic.clone(),
        })
    }
}

/// Forwards one engine's KV event batches, as its PUB socket delivers them,
/// to any number of subscribers.
struct KvEventRelay {
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
    task: AbortOnDropHandle<()>,
}

impl KvEventRelay {
    async fn connect(
        publisher: PublisherAddress,
        observer: Option<KvEventObserver>,
    ) -> Result<Self> {
        let subscriber = KvEventSubscriber::connect(&publisher.endpoint, &publisher.topic).await?;
        let (live, _) = broadcast::channel(LIVE_CAPACITY);
        let task = tokio::spawn(follow(subscriber, live.clone(), observer));
        Ok(Self {
            live,
            task: AbortOnDropHandle::new(task),
        })
    }
}

async fn follow(
    mut subscriber: KvEventSubscriber,
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
    observer: Option<KvEventObserver>,
) {
    loop {
        let (sequence_number, payload) = match subscriber.next().await {
            Ok(published) => published,
            Err(error) => {
                warn!(error = %error.as_report(), "failed to read KV events from the engine");
                tokio::time::sleep(RETRY_DELAY).await;
                continue;
            }
        };
        if observer.is_none() && live.receiver_count() == 0 {
            continue;
        }
        let batch = match KvEventBatch::decode(&payload) {
            Ok(batch) => batch,
            // A batch that cannot be decoded leaves a gap in the sequence numbers.
            Err(error) => {
                warn!(sequence_number, error = %error.as_report(), "dropping undecodable KV event batch");
                continue;
            }
        };
        let batch = Arc::new(SequencedKvEventBatch {
            sequence_number,
            batch,
        });
        if let Some(observer) = &observer {
            // The fold walks every block of the batch: keep it off the ZMQ runtime threads.
            let (observer, batch) = (observer.clone(), batch.clone());
            let _ = tokio::task::spawn_blocking(move || observer(&batch)).await;
        }
        // No receiver is not an error: subscribers come and go.
        let _ = live.send(batch);
    }
}

/// Subscriber to the PUB socket of one engine's `ZmqEventPublisher`.
struct KvEventSubscriber {
    events: SubSocket,
}

impl KvEventSubscriber {
    async fn connect(endpoint: &str, topic: &str) -> Result<Self> {
        let mut options = SocketOptions::default();
        options.connect_timeout(CONNECT_TIMEOUT);
        let mut events = SubSocket::with_options(options);
        events.connect(endpoint).await?;
        events.subscribe(topic).await?;
        Ok(Self { events })
    }

    /// The next batch the PUB socket delivers, with its sequence number. The
    /// socket drops batches its subscriber does not read in time.
    async fn next(&mut self) -> Result<(u64, Bytes)> {
        // `(topic, sequence number, payload)`.
        let mut frames = self.events.recv().await?.into_vec();
        let sequence_number = match frames.get(1).map(|frame| frame.as_ref()) {
            Some(&[b0, b1, b2, b3, b4, b5, b6, b7]) if frames.len() == 3 => {
                u64::from_be_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
            }
            _ => bail_unexpected_kv_event_message!(
                "expected 3 frames with an 8-byte sequence number, got frame lengths {:?}",
                frames.iter().map(Bytes::len).collect::<Vec<_>>()
            ),
        };
        Ok((sequence_number, frames.swap_remove(2)))
    }
}
