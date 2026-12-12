// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod ledger;
mod snapshot;

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::Stream;
use parking_lot::Mutex;
use thiserror_ext::AsReport as _;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::warn;
use vllm_engine_core_client::Error as EngineCoreError;
use vllm_engine_core_client::kv_events::SequencedKvEventBatch;
use vllm_engine_core_client::protocol::kv_events::{
    AllBlocksCleared, BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent,
    KvEventBatch,
};

use self::snapshot::Blocks;
use super::{KvEventsServer, pb};
use crate::state::AppState;

pub(crate) type KvEventsGrpcService = KvEventsServer<KvEventsServiceImpl>;

/// One item of a `SubscribeKvEvents` stream.
type SnapshotItem = pb::subscribe_kv_events_response::Item;

/// Snapshot responses built ahead of the client reading them. Arbitrary.
const SNAPSHOT_RESPONSES_AHEAD: usize = 2;
/// Total time a client has to finish reading a snapshot before it is aborted.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a caller waits for an in-flight snapshot of the same rank.
const SNAPSHOT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Snapshot state kept for one data-parallel rank unless `grpc_snapshot` is off.
struct RankSnapshot {
    blocks: Arc<Mutex<Blocks>>,
    /// Held while a snapshot is sent: each holds a copy of `blocks`.
    one_snapshot: Arc<tokio::sync::Mutex<()>>,
}

/// gRPC KV event service: re-publishes each engine's ZMQ KV events as typed
/// streams, and serves snapshots of the blocks they add up to.
pub struct KvEventsServiceImpl {
    state: Arc<AppState>,
    snapshots: BTreeMap<u32, RankSnapshot>,
    /// Ends the streams, which would otherwise hold up a graceful shutdown.
    shutdown: CancellationToken,
}

impl KvEventsServiceImpl {
    pub async fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        let client = state.engine_core_client();
        let mut snapshots = BTreeMap::new();
        for ready in client.ready_responses() {
            let Some(config) = ready.kv_events_config.as_ref() else {
                continue;
            };
            if !config.grpc_snapshot {
                continue;
            }
            let rank = ready.data_parallel_rank;
            let blocks: Arc<Mutex<Blocks>> = Arc::default();
            let blocks_for_observer = blocks.clone();
            let observer = Arc::new(move |sequenced: &SequencedKvEventBatch| {
                blocks_for_observer.lock().apply(sequenced);
            });
            match client.start_kv_events_observer(rank, observer).await {
                Ok(()) => {
                    snapshots.insert(
                        rank,
                        RankSnapshot {
                            blocks,
                            one_snapshot: Arc::default(),
                        },
                    );
                }
                Err(EngineCoreError::KvEventsNotPublished { .. }) => {}
                Err(error) => {
                    warn!(
                        rank,
                        error = %error.as_report(),
                        "failed to register KV snapshot observer"
                    );
                }
            }
        }
        Self {
            state,
            snapshots,
            shutdown,
        }
    }
}

#[tonic::async_trait]
impl pb::kv_events_server::KvEvents for KvEventsServiceImpl {
    type SubscribeKvEventsStream =
        Pin<Box<dyn Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + Send>>;

    async fn subscribe_kv_events(
        &self,
        request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        use pb::subscribe_kv_events_request::Start;

        let request = request.into_inner();
        let rank = request.data_parallel_rank;
        let stream = match request.start {
            None => {
                let live = (self.state.engine_core_client().subscribe_kv_events(rank).await)
                    .map_err(|error| subscribe_status(rank, error))?;
                Box::pin(kv_event_responses(live, rank, self.shutdown.clone())) as _
            }
            Some(Start::Snapshot(pb::KvSnapshotStart {})) => {
                Box::pin(self.subscribe_from_snapshot(rank).await?) as _
            }
        };
        Ok(Response::new(stream))
    }
}

impl KvEventsServiceImpl {
    /// A snapshot of `rank`, then every batch after it.
    async fn subscribe_from_snapshot(
        &self,
        rank: u32,
    ) -> Result<impl Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>> + use<>, Status>
    {
        let client = self.state.engine_core_client();
        client
            .check_kv_events_rank(rank)
            .map_err(|error| subscribe_status(rank, error))?;
        let snapshot = self.snapshots.get(&rank).ok_or_else(|| {
            Status::failed_precondition(format!(
                "KV cache snapshots of rank {rank} are turned off: `grpc_snapshot` is false in \
                 --kv-events-config"
            ))
        })?;
        if !client.kv_events_connected(rank) {
            return Err(Status::unavailable(format!(
                "not connected to the KV event publisher of rank {rank} yet"
            )));
        }

        let one_snapshot = tokio::select! {
            _ = self.shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            acquired = tokio::time::timeout(
                SNAPSHOT_WAIT_TIMEOUT,
                snapshot.one_snapshot.clone().lock_owned(),
            ) => acquired.map_err(|_| {
                Status::unavailable(format!(
                    "timed out waiting for another KV snapshot of rank {rank} to finish"
                ))
            })?,
        };
        // Subscribe before the snapshot is taken: the relay applies a batch to
        // `blocks` before it sends it, so every batch the snapshot lacks is
        // sent after this receiver exists.
        let live = (client.subscribe_kv_events(rank).await)
            .map_err(|error| subscribe_status(rank, error))?;
        let blocks = snapshot.blocks.clone();
        let (responses, received) = mpsc::channel(SNAPSHOT_RESPONSES_AHEAD);
        let timed_out = Arc::new(AtomicBool::new(false));
        let producer_timed_out = timed_out.clone();
        let runtime = tokio::runtime::Handle::current();
        let shutdown = self.shutdown.clone();
        let deadline = tokio::time::Instant::now() + SNAPSHOT_TIMEOUT;
        // The snapshot copies the rank's ledgers and walks every block.
        tokio::task::spawn_blocking(move || {
            let _one_snapshot = one_snapshot;
            let snapshot = blocks.lock().snapshot();
            for item in snapshot {
                // A client that went away or stopped reading must not hold up
                // the rank's next snapshot or server shutdown.
                let send = async {
                    tokio::select! {
                        _ = shutdown.cancelled() => false,
                        result = tokio::time::timeout_at(deadline, responses.send(item)) => {
                            match result {
                                Ok(Ok(())) => true,
                                Ok(Err(_)) => false,
                                Err(_) => {
                                    warn!(rank, "KV snapshot client timed out; aborting snapshot");
                                    producer_timed_out.store(true, Ordering::Relaxed);
                                    false
                                }
                            }
                        }
                    }
                };
                if !runtime.block_on(send) {
                    break;
                }
            }
        });
        Ok(snapshot_then_live_responses(
            received,
            timed_out,
            live,
            rank,
            self.shutdown.clone(),
        ))
    }
}

fn subscribe_status(rank: u32, error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::InvalidDataParallelRank { .. } => {
            Status::invalid_argument(error.to_report_string())
        }
        EngineCoreError::KvEventsNotPublished { .. } => Status::failed_precondition(format!(
            "{}; enable them with --kv-events-config",
            error.as_report()
        )),
        // A failed connect is retried by the next subscriber.
        error => Status::unavailable(format!(
            "failed to connect to the KV event publisher of rank {rank}: {}",
            error.as_report()
        )),
    }
}

#[try_stream]
async fn kv_event_responses(
    mut live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    data_parallel_rank: u32,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeKvEventsResponse, Status>,
) -> Result<(), Status> {
    loop {
        let batch = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            batch = live.recv() => batch,
        };
        let SequencedKvEventBatch {
            sequence_number,
            batch,
        } = match batch {
            Ok(batch) => Arc::unwrap_or_clone(batch),
            // The subscriber sees the skipped batches as a gap in sequence numbers.
            Err(RecvError::Lagged(skipped)) => {
                warn!(data_parallel_rank, skipped, "KV event subscriber lagged");
                continue;
            }
            Err(RecvError::Closed) => {
                return Err(Status::unavailable("the KV event relay stopped"));
            }
        };
        y.yield_ok(batch_response(sequence_number, batch)).await;
    }
}

#[try_stream]
async fn snapshot_then_live_responses(
    mut snapshot: mpsc::Receiver<SnapshotItem>,
    timed_out: Arc<AtomicBool>,
    mut live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    data_parallel_rank: u32,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeKvEventsResponse, Status>,
) -> Result<(), Status> {
    let mut next = loop {
        let item = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            item = snapshot.recv() => item,
        };
        let Some(item) = item else {
            if timed_out.load(Ordering::Relaxed) {
                return Err(Status::deadline_exceeded("KV snapshot read timed out"));
            }
            return Err(Status::internal("KV snapshot ended before completion"));
        };
        let next = match &item {
            SnapshotItem::SnapshotEnd(end) => Some(end.next_sequence_number),
            _ => None,
        };
        y.yield_ok(pb::SubscribeKvEventsResponse { item: Some(item) }).await;
        if let Some(next) = next {
            break next;
        }
    };

    loop {
        let batch = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            batch = live.recv() => batch,
        };
        let SequencedKvEventBatch {
            sequence_number,
            batch,
        } = match batch {
            Ok(batch) => Arc::unwrap_or_clone(batch),
            Err(RecvError::Lagged(skipped)) => {
                warn!(data_parallel_rank, skipped, "KV event subscriber lagged");
                return Err(Status::data_loss(format!(
                    "fell {skipped} batches behind the KV events of rank {data_parallel_rank}"
                )));
            }
            Err(RecvError::Closed) => {
                return Err(Status::unavailable("the KV event relay stopped"));
            }
        };
        // Batches the snapshot already holds.
        if sequence_number < next {
            continue;
        }
        if sequence_number > next {
            return Err(Status::data_loss(format!(
                "lost KV event batches {next} to {} of rank {data_parallel_rank}",
                sequence_number - 1
            )));
        }
        next += 1;
        y.yield_ok(batch_response(sequence_number, batch)).await;
    }
}

fn batch_response(sequence_number: u64, batch: KvEventBatch) -> pb::SubscribeKvEventsResponse {
    pb::SubscribeKvEventsResponse {
        item: Some(SnapshotItem::Batch(batch_to_proto(sequence_number, batch))),
    }
}

fn batch_to_proto(sequence_number: u64, batch: KvEventBatch) -> pb::KvEventBatch {
    pb::KvEventBatch {
        sequence_number,
        ts: batch.ts,
        data_parallel_rank: batch.data_parallel_rank,
        events: batch.events.into_iter().map(event_to_proto).collect(),
    }
}

fn event_to_proto(event: KvCacheEvent) -> pb::KvCacheEvent {
    use pb::kv_cache_event::Event;

    let event = match event {
        KvCacheEvent::BlockStored(stored) => Event::BlockStored(stored_to_proto(stored)),
        KvCacheEvent::BlockRemoved(removed) => Event::BlockRemoved(removed_to_proto(removed)),
        KvCacheEvent::AllBlocksCleared(AllBlocksCleared { medium }) => {
            Event::AllBlocksCleared(pb::AllBlocksCleared { medium })
        }
    };
    pb::KvCacheEvent { event: Some(event) }
}

fn stored_to_proto(stored: BlockStored) -> pb::BlockStored {
    let extra_keys =
        stored
            .extra_keys
            .unwrap_or_default()
            .into_iter()
            .map(|keys| pb::BlockExtraKeys {
                keys: keys.unwrap_or_default().into_iter().map(extra_key_to_proto).collect(),
            });

    pb::BlockStored {
        block_hashes: stored.block_hashes.into_iter().map(hash_to_proto).collect(),
        parent_block_hash: stored.parent_block_hash.map(hash_to_proto),
        token_ids: stored.token_ids,
        block_size: stored.block_size,
        lora_id: stored.lora_id,
        medium: stored.medium,
        lora_name: stored.lora_name,
        extra_keys: extra_keys.collect(),
        group_idx: stored.group_idx,
        kv_cache_spec_kind: stored.kv_cache_spec_kind,
        kv_cache_spec_sliding_window: stored.kv_cache_spec_sliding_window,
        locality: stored.locality,
        ownership: stored.ownership,
        session_id: stored.session_id,
        lookahead_token_ids: (stored.lookahead_token_ids.unwrap_or_default().into_iter())
            .map(|ids| pb::TokenIds { ids })
            .collect(),
        reuse_report: stored.reuse_report,
    }
}

fn removed_to_proto(removed: BlockRemoved) -> pb::BlockRemoved {
    pb::BlockRemoved {
        block_hashes: removed.block_hashes.into_iter().map(hash_to_proto).collect(),
        medium: removed.medium,
        group_idx: removed.group_idx,
        locality: removed.locality,
        ownership: removed.ownership,
    }
}

fn hash_to_proto(hash: ExternalBlockHash) -> pb::BlockHash {
    use pb::block_hash::Value;

    let value = match hash {
        ExternalBlockHash::Unsigned(value) => Value::UnsignedValue(value),
        ExternalBlockHash::Signed(value) => Value::SignedValue(value),
        ExternalBlockHash::Digest(digest) => Value::Digest(digest),
    };
    pb::BlockHash { value: Some(value) }
}

fn extra_key_to_proto(key: ExtraKeyValue) -> pb::ExtraKeyValue {
    use pb::extra_key_value::Value;

    let value = match key {
        ExtraKeyValue::Text(text) => Value::Text(text),
        ExtraKeyValue::Data(data) => Value::Data(data),
        ExtraKeyValue::Integer(value) => Value::Integer(value),
        ExtraKeyValue::Tuple(items) => Value::Tuple(pb::ExtraKeyTuple {
            items: items.into_iter().map(extra_key_to_proto).collect(),
        }),
    };
    pb::ExtraKeyValue { value: Some(value) }
}

#[cfg(test)]
mod tests {
    use futures::StreamExt as _;
    use tonic::Code;

    use super::*;

    fn snapshot_stream(
        items: Vec<SnapshotItem>,
        timed_out: bool,
        live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    ) -> Pin<Box<impl Stream<Item = Result<pb::SubscribeKvEventsResponse, Status>>>> {
        let (tx, rx) = mpsc::channel(items.len().max(1));
        for item in items {
            tx.try_send(item).unwrap();
        }
        drop(tx);
        Box::pin(snapshot_then_live_responses(
            rx,
            Arc::new(AtomicBool::new(timed_out)),
            live,
            0,
            CancellationToken::new(),
        ))
    }

    fn sequenced(sequence_number: u64) -> Arc<SequencedKvEventBatch> {
        Arc::new(SequencedKvEventBatch {
            sequence_number,
            batch: KvEventBatch {
                ts: 0.0,
                events: Vec::new(),
                data_parallel_rank: Some(0),
            },
        })
    }

    fn end(next_sequence_number: u64) -> SnapshotItem {
        SnapshotItem::SnapshotEnd(pb::KvSnapshotEnd {
            next_sequence_number,
            complete: true,
        })
    }

    fn sequence_number(response: pb::SubscribeKvEventsResponse) -> u64 {
        match response.item {
            Some(SnapshotItem::Batch(batch)) => batch.sequence_number,
            other => panic!("expected a batch, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn snapshot_stream_errors_when_producer_stops_before_end() {
        for (timed_out, expected_code) in [(false, Code::Internal), (true, Code::DeadlineExceeded)]
        {
            let (_live_tx, live) = broadcast::channel(4);
            let blocks = SnapshotItem::SnapshotBlocks(pb::KvSnapshotBlocks { events: Vec::new() });
            let mut stream = snapshot_stream(vec![blocks], timed_out, live);
            assert!(stream.next().await.unwrap().is_ok());
            let status = stream.next().await.unwrap().unwrap_err();
            assert_eq!(status.code(), expected_code);
        }
    }

    #[tokio::test]
    async fn snapshot_stream_forwards_the_batches_after_the_snapshot() {
        let (live_tx, live) = broadcast::channel(8);
        // Batches 3 and 4 were applied before the snapshot was taken.
        for sequence_number in [3, 4, 5, 6] {
            live_tx.send(sequenced(sequence_number)).unwrap();
        }
        let mut stream = snapshot_stream(vec![end(5)], false, live);
        let first = stream.next().await.unwrap().unwrap();
        assert!(matches!(first.item, Some(SnapshotItem::SnapshotEnd(_))));
        for expected in [5, 6] {
            assert_eq!(
                sequence_number(stream.next().await.unwrap().unwrap()),
                expected
            );
        }
    }

    #[tokio::test]
    async fn snapshot_stream_ends_with_data_loss_on_a_gap() {
        let (live_tx, live) = broadcast::channel(8);
        for sequence_number in [5, 7] {
            live_tx.send(sequenced(sequence_number)).unwrap();
        }
        let mut stream = snapshot_stream(vec![end(5)], false, live);
        stream.next().await.unwrap().unwrap();
        assert_eq!(sequence_number(stream.next().await.unwrap().unwrap()), 5);
        let status = stream.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::DataLoss);
    }

    #[tokio::test]
    async fn snapshot_stream_ends_with_data_loss_when_the_client_lags() {
        let (live_tx, live) = broadcast::channel(2);
        for sequence_number in 5..10 {
            live_tx.send(sequenced(sequence_number)).unwrap();
        }
        let mut stream = snapshot_stream(vec![end(5)], false, live);
        stream.next().await.unwrap().unwrap();
        let status = stream.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::DataLoss);
    }
}
