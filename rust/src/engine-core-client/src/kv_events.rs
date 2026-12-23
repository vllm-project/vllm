// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Subscription to the engines' KV-event publishers and snapshot recorders.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::sync::{OnceCell, Semaphore, broadcast};
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;
use tracing::warn;
use zeromq::prelude::{Socket, SocketRecv, SocketSend};
use zeromq::{ReqSocket, SocketOptions, SubSocket, ZmqMessage};

use crate::error::{Error, IntoSocket as _, Result, bail_unexpected_kv_event_message};
use crate::protocol::handshake::KvEventsConfig;
use crate::protocol::kv_events::KvEventBatch;
use crate::transport::{ConnectedEngine, NamedSocketExt as _};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const BOOTSTRAP_LIVE_TIMEOUT: Duration = Duration::from_secs(5);
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);
const LIVE_CAPACITY: usize = 1024;
const RETRY_DELAY: Duration = Duration::from_secs(1);
const SNAPSHOT_REQUEST: &[u8] = b"snapshot";
const PUBLISHER_ID_LEN: usize = 16;

/// A KV event batch with the sequence number it was published with.
#[derive(Debug, Clone, PartialEq)]
pub struct SequencedKvEventBatch {
    pub sequence_number: u64,
    pub batch: KvEventBatch,
}

/// Snapshot reply returned by an engine's `KVEventSnapshotRecorder`.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSnapshot {
    pub next_sequence_number: u64,
    pub publisher_id: [u8; PUBLISHER_ID_LEN],
    pub chunks: Vec<KvEventBatch>,
}

/// Validated snapshot plus any contiguous live batches buffered during bootstrap.
pub struct KvSnapshotSubscription {
    pub snapshot: KvSnapshot,
    pub buffered: Vec<SequencedKvEventBatch>,
    pub live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
}

/// Resolve a connectable ZMQ address (`tcp://` or `ipc://`) for the engine's
/// snapshot recorder, or `None` when snapshots are off or use a non-cross-process
/// transport such as `inproc://`.
pub fn connectable_snapshot_endpoint(config: &KvEventsConfig) -> Option<String> {
    if !config.enable_kv_cache_events || config.publisher != "zmq" {
        return None;
    }
    resolve_snapshot_endpoint(
        config.snapshot_endpoint.as_deref().filter(|s| !s.is_empty())?,
        config.frontend_endpoint.as_deref()?,
    )
}

struct RankEntry {
    publisher: Option<PublisherAddress>,
    relay: OnceCell<KvEventRelay>,
    one_snapshot: Arc<Semaphore>,
}

/// The KV event relays of the connected engines.
pub(crate) struct KvEventRelays {
    ranks: BTreeMap<u32, RankEntry>,
}

impl KvEventRelays {
    pub(crate) fn new(engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let ready = &engine.ready_response;
                let entry = RankEntry {
                    publisher: PublisherAddress::of(ready.kv_events_config.as_ref()),
                    relay: OnceCell::new(),
                    one_snapshot: Arc::new(Semaphore::new(1)),
                };
                (ready.data_parallel_rank, entry)
            })
            .collect();
        Self { ranks }
    }

    fn rank_entry(&self, rank: u32) -> Result<&RankEntry> {
        self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
            rank,
            connected_ranks: self.ranks.keys().copied().collect(),
        })
    }

    async fn subscribe_entry(
        entry: &RankEntry,
        publisher: &PublisherAddress,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        let relay = entry
            .relay
            .get_or_try_init(|| async {
                AbortOnDropHandle::new(runtime.spawn(KvEventRelay::connect(publisher.clone())))
                    .await?
            })
            .await?;
        Ok(relay.live.subscribe())
    }

    /// The batches the engine of `rank` publishes from now on.
    pub(crate) async fn subscribe(
        &self,
        rank: u32,
        runtime: &Handle,
    ) -> Result<broadcast::Receiver<Arc<SequencedKvEventBatch>>> {
        let entry = self.rank_entry(rank)?;
        let publisher = entry.publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        Self::subscribe_entry(entry, publisher, runtime).await
    }

    /// Subscribe to `rank`'s live KV events, confirm ZMQ SUB delivery, fetch
    /// a snapshot (one in-flight per rank), and validate post-snapshot continuity.
    pub(crate) async fn subscribe_with_snapshot(
        &self,
        rank: u32,
        runtime: &Handle,
        shutdown: &CancellationToken,
    ) -> Result<KvSnapshotSubscription> {
        let entry = self.rank_entry(rank)?;
        let publisher = entry.publisher.as_ref().ok_or(Error::KvEventsNotPublished { rank })?;
        let endpoint = publisher
            .snapshot_endpoint
            .clone()
            .ok_or(Error::KvSnapshotsNotEnabled { rank })?;

        let _permit = tokio::select! {
            _ = shutdown.cancelled() => return Err(shutdown_error()),
            res = tokio::time::timeout(SNAPSHOT_TIMEOUT, entry.one_snapshot.acquire()) => match res {
                Ok(Ok(permit)) => permit,
                Ok(Err(_)) => return Err(shutdown_error()),
                Err(_) => return Err(Error::KvSnapshotUnavailable { rank }),
            },
        };
        let mut live = Self::subscribe_entry(entry, publisher, runtime).await?;

        // Wait for one live batch (or 1s heartbeat) to confirm ZMQ SUB delivery.
        let first_batch = tokio::time::timeout(BOOTSTRAP_LIVE_TIMEOUT, async {
            loop {
                let recv = tokio::select! {
                    _ = shutdown.cancelled() => return Err(shutdown_error()),
                    recv = live.recv() => recv,
                };
                match recv {
                    Ok(batch) => return Ok(batch),
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => {
                        bail_unexpected_kv_event_message!("KV event relay stopped on rank {rank}")
                    }
                }
            }
        })
        .await
        .map_err(|_| Error::UnexpectedKvEventMessage {
            message: format!("timed out waiting for a live KV event on rank {rank}"),
        })??;

        let fetch = AbortOnDropHandle::new(runtime.spawn(async move {
            tokio::time::timeout(SNAPSHOT_TIMEOUT, async {
                let mut options = SocketOptions::default();
                options.connect_timeout(CONNECT_TIMEOUT);
                let mut req = ReqSocket::with_options(options);
                req.connect(&endpoint).await?;
                req.send(ZmqMessage::from(Bytes::from_static(SNAPSHOT_REQUEST))).await?;
                decode_snapshot_reply(rank, req.recv().await?.into_vec())
            })
            .await
            .map_err(|_| Error::UnexpectedKvEventMessage {
                message: format!("KV snapshot timed out for rank {rank}"),
            })?
        }));
        let snapshot = tokio::select! {
            _ = shutdown.cancelled() => return Err(shutdown_error()),
            res = fetch => res??,
        };

        let buffered = drain_and_validate_bootstrap(rank, first_batch, &snapshot, &mut live)?;
        Ok(KvSnapshotSubscription {
            snapshot,
            buffered,
            live,
        })
    }

    /// The tasks of the relays started so far.
    pub(crate) fn into_tasks(self) -> impl Iterator<Item = AbortOnDropHandle<()>> {
        (self.ranks.into_values()).filter_map(|entry| Some(entry.relay.into_inner()?.task))
    }
}

fn shutdown_error() -> Error {
    Error::ClientClosed {
        message: "the server is shutting down".to_string(),
    }
}

fn drain_and_validate_bootstrap(
    rank: u32,
    first_batch: Arc<SequencedKvEventBatch>,
    snapshot: &KvSnapshot,
    live: &mut broadcast::Receiver<Arc<SequencedKvEventBatch>>,
) -> Result<Vec<SequencedKvEventBatch>> {
    let mut expected_seq = snapshot.next_sequence_number;
    let mut buffered = Vec::new();
    let mut check = |batch: Arc<SequencedKvEventBatch>| -> Result<()> {
        if batch.batch.publisher_id.as_deref() != Some(&snapshot.publisher_id[..]) {
            return Err(Error::KvSnapshotDataLoss {
                rank,
                message: "publisher identity missing or changed during snapshot".to_string(),
            });
        }
        if batch.sequence_number < expected_seq {
            return Ok(());
        }
        if batch.sequence_number > expected_seq {
            return Err(Error::KvSnapshotDataLoss {
                rank,
                message: format!(
                    "sequence gap during snapshot: expected {expected_seq}, got {}",
                    batch.sequence_number
                ),
            });
        }
        expected_seq = batch.sequence_number.saturating_add(1);
        buffered.push(Arc::unwrap_or_clone(batch));
        Ok(())
    };

    check(first_batch)?;
    loop {
        match live.try_recv() {
            Ok(batch) => check(batch)?,
            Err(TryRecvError::Empty) => return Ok(buffered),
            Err(TryRecvError::Lagged(_)) => {
                return Err(Error::KvSnapshotDataLoss {
                    rank,
                    message: "missed live KV events during snapshot".to_string(),
                });
            }
            Err(TryRecvError::Closed) => {
                bail_unexpected_kv_event_message!("KV event relay stopped on rank {rank}")
            }
        }
    }
}

#[derive(Clone)]
struct PublisherAddress {
    endpoint: String,
    topic: String,
    snapshot_endpoint: Option<String>,
}

impl PublisherAddress {
    fn of(config: Option<&KvEventsConfig>) -> Option<Self> {
        let config =
            config.filter(|config| config.enable_kv_cache_events && config.publisher == "zmq")?;
        Some(Self {
            endpoint: config.frontend_endpoint.clone()?,
            topic: config.topic.clone(),
            snapshot_endpoint: connectable_snapshot_endpoint(config),
        })
    }
}

fn resolve_snapshot_endpoint(snapshot_endpoint: &str, frontend_endpoint: &str) -> Option<String> {
    if snapshot_endpoint.starts_with("ipc://") {
        return Some(snapshot_endpoint.to_string());
    }
    let (host, port) = snapshot_endpoint.strip_prefix("tcp://")?.rsplit_once(':')?;
    if port.is_empty() {
        return None;
    }
    let frontend_host = frontend_endpoint
        .strip_prefix("tcp://")
        .and_then(|s| s.rsplit_once(':'))
        .map(|(h, _)| h)
        .filter(|h| !matches!(*h, "*" | "0.0.0.0" | "::" | "[::]" | ""));
    let is_v6 = |h: &str| h.starts_with('[') || h.contains(':');
    let target = match host {
        "*" => frontend_host.unwrap_or("127.0.0.1"),
        "0.0.0.0" => frontend_host.filter(|h| !is_v6(h)).unwrap_or("127.0.0.1"),
        "::" | "[::]" => match frontend_host.filter(|h| is_v6(h)) {
            Some(h) if !h.starts_with('[') => return Some(format!("tcp://[{h}]:{port}")),
            Some(h) => h,
            None => "[::1]",
        },
        _ => return Some(snapshot_endpoint.to_string()),
    };
    Some(format!("tcp://{target}:{port}"))
}

fn decode_snapshot_reply(rank: u32, frames: Vec<Bytes>) -> Result<KvSnapshot> {
    let bad = |what| Error::UnexpectedKvEventMessage {
        message: format!(
            "invalid KV snapshot reply ({what}); frame lengths {:?}",
            frames.iter().map(Bytes::len).collect::<Vec<_>>()
        ),
    };
    let seq_bytes: [u8; 8] = frames
        .first()
        .and_then(|f| f.as_ref().try_into().ok())
        .ok_or_else(|| bad("expected 8-byte sequence"))?;
    let publisher_id: [u8; PUBLISHER_ID_LEN] = frames
        .get(1)
        .and_then(|f| f.as_ref().try_into().ok())
        .ok_or_else(|| bad("expected 16-byte publisher_id"))?;
    let next_sequence_number = match i64::from_be_bytes(seq_bytes) {
        -2 => return Err(Error::KvSnapshotUnavailable { rank }),
        -1 => 0,
        seq if seq >= 0 => (seq as u64) + 1,
        seq => bail_unexpected_kv_event_message!("invalid snapshot sequence {seq} on rank {rank}"),
    };
    let chunks = frames[2..]
        .iter()
        .map(|frame| KvEventBatch::decode(frame))
        .collect::<Result<Vec<_>>>()?;
    Ok(KvSnapshot {
        next_sequence_number,
        publisher_id,
        chunks,
    })
}

/// Forwards one engine's KV event batches, as its PUB socket delivers them,
/// to any number of subscribers.
struct KvEventRelay {
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
    task: AbortOnDropHandle<()>,
}

impl KvEventRelay {
    async fn connect(publisher: PublisherAddress) -> Result<Self> {
        let subscriber = KvEventSubscriber::connect(&publisher.endpoint, &publisher.topic).await?;
        let (live, _) = broadcast::channel(LIVE_CAPACITY);
        let task = tokio::spawn(follow(subscriber, live.clone()));
        Ok(Self {
            live,
            task: AbortOnDropHandle::new(task),
        })
    }
}

async fn follow(
    mut subscriber: KvEventSubscriber,
    live: broadcast::Sender<Arc<SequencedKvEventBatch>>,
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
        if live.receiver_count() == 0 {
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
        // No receiver is not an error: subscribers come and go.
        let _ = live.send(Arc::new(SequencedKvEventBatch {
            sequence_number,
            batch,
        }));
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
        events.connect_named("KV event", endpoint).await?;
        events.subscribe(topic).await.into_socket_with(|| {
            format!("failed to subscribe to KV event topic {topic:?} at {endpoint}")
        })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_endpoint_sentinel_and_bootstrap_validation() {
        for (snap, fe, expected) in [
            (
                "tcp://*:5559",
                "ipc:///tmp/kv0",
                Some("tcp://127.0.0.1:5559"),
            ),
            (
                "tcp://0.0.0.0:5559",
                "tcp://10.0.0.2:41233",
                Some("tcp://10.0.0.2:5559"),
            ),
            (
                "tcp://0.0.0.0:5559",
                "tcp://[fd00::1]:41233",
                Some("tcp://127.0.0.1:5559"),
            ),
            (
                "tcp://:::5559",
                "tcp://[fd00::1]:41233",
                Some("tcp://[fd00::1]:5559"),
            ),
            (
                "tcp://[::]:5559",
                "tcp://10.0.0.2:41233",
                Some("tcp://[::1]:5559"),
            ),
            (
                "ipc:///tmp/snap.sock",
                "ipc:///tmp/kv0",
                Some("ipc:///tmp/snap.sock"),
            ),
            ("inproc://kv-snap", "ipc:///tmp/kv0", None),
        ] {
            assert_eq!(resolve_snapshot_endpoint(snap, fe).as_deref(), expected);
        }

        let pub_id = [0xab; 16];
        let reply = |seq: i64| {
            decode_snapshot_reply(
                0,
                vec![
                    Bytes::copy_from_slice(&seq.to_be_bytes()),
                    Bytes::copy_from_slice(&pub_id),
                ],
            )
        };
        assert_eq!(reply(-1).unwrap().next_sequence_number, 0);
        assert_eq!(
            reply(i64::MAX).unwrap().next_sequence_number,
            (i64::MAX as u64) + 1
        );
        assert!(matches!(
            reply(-2),
            Err(Error::KvSnapshotUnavailable { rank: 0 })
        ));
        assert!(matches!(
            reply(-3),
            Err(Error::UnexpectedKvEventMessage { .. })
        ));

        let snapshot = KvSnapshot {
            next_sequence_number: 6,
            publisher_id: pub_id,
            chunks: vec![],
        };
        let batch = |seq, id: Option<[u8; 16]>| {
            Arc::new(SequencedKvEventBatch {
                sequence_number: seq,
                batch: KvEventBatch {
                    ts: 1.0,
                    events: vec![],
                    data_parallel_rank: Some(0),
                    publisher_id: id.map(|b| b.to_vec()),
                },
            })
        };

        let (tx, mut rx) = broadcast::channel(8);
        tx.send(batch(6, Some(pub_id))).unwrap();
        tx.send(batch(7, Some(pub_id))).unwrap();
        let kept =
            drain_and_validate_bootstrap(0, batch(5, Some(pub_id)), &snapshot, &mut rx).unwrap();
        assert_eq!(
            kept.iter().map(|b| b.sequence_number).collect::<Vec<_>>(),
            vec![6, 7]
        );

        for bad in [batch(6, None), batch(7, Some(pub_id))] {
            let (tx, mut rx) = broadcast::channel(8);
            tx.send(bad).unwrap();
            assert!(matches!(
                drain_and_validate_bootstrap(0, batch(5, Some(pub_id)), &snapshot, &mut rx),
                Err(Error::KvSnapshotDataLoss { rank: 0, .. })
            ));
        }
    }
}
