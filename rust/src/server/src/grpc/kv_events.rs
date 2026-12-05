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

/// Snapshot responses built ahead of the client reading them. Arbitrary.
const SNAPSHOT_RESPONSES_AHEAD: usize = 2;
/// Total time a client has to finish reading a snapshot before it is aborted.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a caller waits for an in-flight snapshot of the same rank.
const SNAPSHOT_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Snapshot state kept for one data-parallel rank when `grpc_snapshot` is on.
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
    pub fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        let client = state.engine_core_client();
        let mut snapshots = BTreeMap::new();
        for ready in client.ready_responses() {
            let Some(config) = ready.kv_events_config.as_ref() else {
                continue;
            };
            if !config.grpc_snapshot
                || client.check_kv_events_rank(ready.data_parallel_rank).is_err()
            {
                continue;
            }
            let rank = ready.data_parallel_rank;
            let blocks: Arc<Mutex<Blocks>> = Arc::default();
            let blocks_for_observer = blocks.clone();
            if client
                .start_kv_events_observer(
                    rank,
                    Arc::new(move |sequenced| {
                        blocks_for_observer.lock().apply(sequenced);
                    }),
                )
                .is_ok()
            {
                snapshots.insert(
                    rank,
                    RankSnapshot {
                        blocks,
                        one_snapshot: Arc::default(),
                    },
                );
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
        Pin<Box<dyn Stream<Item = Result<pb::KvEventBatch, Status>> + Send>>;
    type GetKvSnapshotStream =
        Pin<Box<dyn Stream<Item = Result<pb::GetKvSnapshotResponse, Status>> + Send>>;

    async fn subscribe_kv_events(
        &self,
        request: Request<pb::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        let rank = request.into_inner().data_parallel_rank;
        let live = (self.state.engine_core_client().subscribe_kv_events(rank).await)
            .map_err(|error| subscribe_status(rank, error))?;

        Ok(Response::new(Box::pin(kv_event_responses(
            live,
            rank,
            self.shutdown.clone(),
        ))))
    }

    async fn get_kv_snapshot(
        &self,
        request: Request<pb::GetKvSnapshotRequest>,
    ) -> Result<Response<Self::GetKvSnapshotStream>, Status> {
        let rank = request.into_inner().data_parallel_rank;
        let client = self.state.engine_core_client();
        client
            .check_kv_events_rank(rank)
            .map_err(|error| subscribe_status(rank, error))?;
        let snapshot = self.snapshots.get(&rank).ok_or_else(|| {
            Status::failed_precondition(format!(
                "KV cache snapshots of rank {rank} are off, as by default; turn them on with \
                 `\"grpc_snapshot\": true` in --kv-events-config"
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
            for response in snapshot {
                // A client that went away or stopped reading must not hold up
                // the rank's next snapshot or server shutdown.
                let send = async {
                    tokio::select! {
                        _ = shutdown.cancelled() => false,
                        result = tokio::time::timeout_at(deadline, responses.send(response)) => {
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
        Ok(Response::new(Box::pin(kv_snapshot_responses(
            received,
            timed_out,
            self.shutdown.clone(),
        ))))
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
    mut y: TryYielder<pb::KvEventBatch, Status>,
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
        y.yield_ok(batch_to_proto(sequence_number, batch)).await;
    }
}

#[try_stream]
async fn kv_snapshot_responses(
    mut responses: mpsc::Receiver<pb::GetKvSnapshotResponse>,
    timed_out: Arc<AtomicBool>,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::GetKvSnapshotResponse, Status>,
) -> Result<(), Status> {
    use pb::get_kv_snapshot_response::Item;

    let mut ended = false;
    loop {
        let response = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            response = responses.recv() => response,
        };
        let Some(response) = response else {
            if ended {
                return Ok(());
            }
            if timed_out.load(Ordering::Relaxed) {
                return Err(Status::deadline_exceeded("KV snapshot read timed out"));
            }
            return Err(Status::internal("KV snapshot ended before completion"));
        };
        if matches!(response.item, Some(Item::End(_))) {
            ended = true;
        }
        y.yield_ok(response).await;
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

    #[tokio::test]
    async fn snapshot_stream_errors_when_producer_stops_before_end() {
        for (timed_out_flag, expected_code) in
            [(false, Code::Internal), (true, Code::DeadlineExceeded)]
        {
            let (tx, rx) = mpsc::channel(2);
            tx.send(pb::GetKvSnapshotResponse {
                item: Some(pb::get_kv_snapshot_response::Item::Blocks(
                    pb::KvSnapshotBlocks { stored: Vec::new() },
                )),
            })
            .await
            .unwrap();
            drop(tx);

            let mut stream = Box::pin(kv_snapshot_responses(
                rx,
                Arc::new(AtomicBool::new(timed_out_flag)),
                CancellationToken::new(),
            ));
            assert!(stream.next().await.unwrap().is_ok());
            let status = stream.next().await.unwrap().unwrap_err();
            assert_eq!(status.code(), expected_code);
        }
    }
}
