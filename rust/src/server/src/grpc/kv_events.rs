// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::Stream;
use thiserror_ext::AsReport as _;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::warn;
use vllm_engine_core_client::Error as EngineCoreError;
use vllm_engine_core_client::kv_events::{
    KvSnapshot, KvSnapshotSubscription, SequencedKvEventBatch,
};
use vllm_engine_core_client::protocol::kv_events::{
    BlockRemoved, BlockStored, ExternalBlockHash, ExtraKeyValue, KvCacheEvent, KvEventBatch,
};

use super::{KvEventsServer, pb};
use crate::state::AppState;

pub(crate) type KvEventsGrpcService = KvEventsServer<KvEventsServiceImpl>;

type StreamItem = pb::subscribe_kv_events_response::Item;

/// gRPC KV event service: re-publishes each engine's ZMQ KV events as typed
/// streams and forwards snapshot requests to the engine's snapshot recorder.
pub struct KvEventsServiceImpl {
    state: Arc<AppState>,
    /// Ends the streams, which would otherwise hold up a graceful shutdown.
    shutdown: CancellationToken,
}

impl KvEventsServiceImpl {
    pub fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        Self { state, shutdown }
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
        let client = self.state.engine_core_client();
        let (live, snapshot) = match request.start {
            None => {
                let live = client
                    .subscribe_kv_events(rank)
                    .await
                    .map_err(|error| kv_events_status(rank, error))?;
                (live, None)
            }
            Some(Start::Snapshot(pb::KvSnapshotStart {})) => {
                let KvSnapshotSubscription {
                    snapshot,
                    buffered,
                    live,
                } = client
                    .subscribe_kv_events_with_snapshot(rank, &self.shutdown)
                    .await
                    .map_err(|error| kv_events_status(rank, error))?;
                (live, Some((snapshot, buffered)))
            }
        };

        Ok(Response::new(Box::pin(kv_event_responses(
            live,
            snapshot,
            rank,
            self.shutdown.clone(),
        ))))
    }
}

fn kv_events_status(rank: u32, error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::InvalidDataParallelRank { .. } => {
            Status::invalid_argument(error.to_report_string())
        }
        EngineCoreError::KvEventsNotPublished { .. } => Status::failed_precondition(format!(
            "{}; enable them with --kv-events-config",
            error.as_report()
        )),
        EngineCoreError::KvSnapshotsNotEnabled { .. } => Status::failed_precondition(format!(
            "{}; set snapshot_endpoint in --kv-events-config",
            error.as_report()
        )),
        EngineCoreError::KvSnapshotDataLoss { .. } => Status::data_loss(error.to_report_string()),
        EngineCoreError::KvSnapshotUnavailable { .. } => {
            Status::unavailable(error.to_report_string())
        }
        error => Status::unavailable(format!(
            "KV events unavailable for rank {rank}: {}",
            error.as_report()
        )),
    }
}

#[try_stream]
async fn kv_event_responses(
    mut live: broadcast::Receiver<Arc<SequencedKvEventBatch>>,
    snapshot: Option<(KvSnapshot, Vec<SequencedKvEventBatch>)>,
    data_parallel_rank: u32,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeKvEventsResponse, Status>,
) -> Result<(), Status> {
    let mut strict = if let Some((snapshot, buffered)) = snapshot {
        let mut expected_seq = snapshot.next_sequence_number;
        for chunk in snapshot.chunks {
            if shutdown.is_cancelled() {
                return Err(Status::unavailable("the server is shutting down"));
            }
            y.yield_ok(pb::SubscribeKvEventsResponse {
                item: Some(StreamItem::SnapshotBlocks(pb::KvSnapshotBlocks {
                    events: chunk.events.into_iter().map(event_to_proto).collect(),
                })),
            })
            .await;
        }
        if shutdown.is_cancelled() {
            return Err(Status::unavailable("the server is shutting down"));
        }
        y.yield_ok(pb::SubscribeKvEventsResponse {
            item: Some(StreamItem::SnapshotEnd(pb::KvSnapshotEnd {
                next_sequence_number: expected_seq,
                complete: true,
            })),
        })
        .await;
        for sequenced in buffered {
            if shutdown.is_cancelled() {
                return Err(Status::unavailable("the server is shutting down"));
            }
            expected_seq = sequenced.sequence_number.saturating_add(1);
            y.yield_ok(pb::SubscribeKvEventsResponse {
                item: Some(StreamItem::Batch(batch_to_proto(
                    sequenced.sequence_number,
                    sequenced.batch,
                ))),
            })
            .await;
        }
        Some((snapshot.publisher_id, expected_seq))
    } else {
        None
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
            Err(RecvError::Lagged(_)) if strict.is_some() => {
                return Err(Status::data_loss("the KV event subscriber fell behind"));
            }
            // Live-only subscribers see skipped batches as a gap in sequence numbers.
            Err(RecvError::Lagged(skipped)) => {
                warn!(data_parallel_rank, skipped, "KV event subscriber lagged");
                continue;
            }
            Err(RecvError::Closed) => {
                return Err(Status::unavailable("the KV event relay stopped"));
            }
        };
        if let Some((publisher_id, expected_seq)) = &mut strict {
            if batch.publisher_id.as_deref() != Some(&publisher_id[..]) {
                return Err(Status::data_loss(
                    "the KV event publisher identity was missing or changed",
                ));
            }
            if sequence_number < *expected_seq {
                continue;
            }
            if sequence_number > *expected_seq {
                return Err(Status::data_loss(format!(
                    "KV event sequence gap: expected {expected_seq}, got {sequence_number}"
                )));
            }
            *expected_seq = sequence_number.saturating_add(1);
        }
        let batch = batch_to_proto(sequence_number, batch);
        let item = Some(pb::subscribe_kv_events_response::Item::Batch(batch));
        y.yield_ok(pb::SubscribeKvEventsResponse { item }).await;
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
        KvCacheEvent::AllBlocksCleared => Event::AllBlocksCleared(pb::AllBlocksCleared {}),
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
