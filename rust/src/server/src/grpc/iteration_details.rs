// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::Stream;
use thiserror_ext::AsReport as _;
use tokio::sync::broadcast::error::RecvError;
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::warn;
use vllm_engine_core_client::Error as EngineCoreError;
use vllm_engine_core_client::iteration_details::IterationDetailsSubscription;
use vllm_engine_core_client::protocol::stats::{
    QueuedWorkload, ScheduledWorkload, SchedulerIterationDetails, SchedulerStats,
};

use super::{IterationDetailsServer, pb};
use crate::state::AppState;

pub(crate) type IterationDetailsGrpcService = IterationDetailsServer<IterationDetailsServiceImpl>;

/// gRPC iteration details service: streams the iteration details in each
/// engine's scheduler stats.
pub struct IterationDetailsServiceImpl {
    state: Arc<AppState>,
    /// Ends the streams, which would otherwise hold up a graceful shutdown.
    shutdown: CancellationToken,
}

impl IterationDetailsServiceImpl {
    pub fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        Self { state, shutdown }
    }
}

#[tonic::async_trait]
impl pb::iteration_details_server::IterationDetails for IterationDetailsServiceImpl {
    type SubscribeIterationDetailsStream =
        Pin<Box<dyn Stream<Item = Result<pb::SchedulerStats, Status>> + Send>>;

    async fn subscribe_iteration_details(
        &self,
        request: Request<pb::SubscribeIterationDetailsRequest>,
    ) -> Result<Response<Self::SubscribeIterationDetailsStream>, Status> {
        let rank = request.into_inner().data_parallel_rank;
        let subscription = (self.state.engine_core_client().subscribe_iteration_details(rank))
            .map_err(subscribe_status)?;

        Ok(Response::new(Box::pin(scheduler_stats_responses(
            self.state.clone(),
            subscription,
            rank,
            self.shutdown.clone(),
        ))))
    }
}

fn subscribe_status(error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::IterationDetailsNotReported { .. } => {
            Status::failed_precondition(format!(
                "{}; start it with --enable-logging-iteration-details and without --disable-log-stats",
                error.as_report()
            ))
        }
        // Otherwise a subscription fails only with `InvalidDataParallelRank`.
        error => Status::invalid_argument(error.to_report_string()),
    }
}

#[try_stream]
async fn scheduler_stats_responses(
    state: Arc<AppState>,
    subscription: IterationDetailsSubscription,
    data_parallel_rank: u32,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SchedulerStats, Status>,
) -> Result<(), Status> {
    let IterationDetailsSubscription {
        engine_idle,
        mut live,
    } = subscription;
    y.yield_ok(idle_state(engine_idle)).await;

    loop {
        let stats = tokio::select! {
            _ = shutdown.cancelled() => break,
            stats = live.recv() => stats,
        };
        match stats {
            Ok(stats) => y.yield_ok(stats_to_proto(&stats)).await,
            // Unlike KV event batches, scheduler stats have no sequence number
            // to show the gap, in which the engine may have gone idle: skip
            // the rest of what is unread and start again from the idle state.
            Err(RecvError::Lagged(skipped)) => {
                warn!(
                    data_parallel_rank,
                    skipped, "iteration details subscriber lagged"
                );
                let subscription = (state.engine_core_client())
                    .subscribe_iteration_details(data_parallel_rank)
                    .map_err(subscribe_status)?;
                live = subscription.live;
                y.yield_ok(idle_state(subscription.engine_idle)).await;
            }
            // The server drops the engine-core client only when shutting down.
            Err(RecvError::Closed) => break,
        }
    }
    Err(Status::unavailable("the server is shutting down"))
}

/// The message a subscription starts from.
fn idle_state(engine_idle: bool) -> pb::SchedulerStats {
    pb::SchedulerStats {
        engine_idle: Some(engine_idle),
        ..Default::default()
    }
}

fn stats_to_proto(stats: &SchedulerStats) -> pb::SchedulerStats {
    pb::SchedulerStats {
        iteration_records: stats.iteration_records.iter().map(record_to_proto).collect(),
        queued_workload: stats.queued_workload.as_ref().map(queued_workload_to_proto),
        engine_idle: stats.engine_idle,
    }
}

fn record_to_proto(record: &SchedulerIterationDetails) -> pb::SchedulerIterationDetails {
    pb::SchedulerIterationDetails {
        iteration_index: record.iteration_index,
        num_ctx_requests: record.num_ctx_requests,
        num_ctx_tokens: record.num_ctx_tokens,
        num_generation_requests: record.num_generation_requests,
        num_generation_tokens: record.num_generation_tokens,
        elapsed_ms: record.elapsed_ms,
        num_encoder_inputs: record.num_encoder_inputs,
        num_encoder_output_tokens: record.num_encoder_output_tokens,
        is_dummy: record.is_dummy,
        scheduled_workload: record.scheduled_workload.as_ref().map(scheduled_workload_to_proto),
    }
}

fn scheduled_workload_to_proto(workload: &ScheduledWorkload) -> pb::ScheduledWorkload {
    pb::ScheduledWorkload {
        sum_prefill_kv_tokens: workload.sum_prefill_kv_tokens,
        var_prefill_length: workload.var_prefill_length,
        sum_decode_kv_tokens: workload.sum_decode_kv_tokens,
        var_decode_kv_tokens: workload.var_decode_kv_tokens,
    }
}

fn queued_workload_to_proto(workload: &QueuedWorkload) -> pb::QueuedWorkload {
    pb::QueuedWorkload {
        num_prefill_requests: workload.num_prefill_requests,
        sum_prefill_tokens: workload.sum_prefill_tokens,
        var_prefill_length: workload.var_prefill_length,
        num_decode_requests: workload.num_decode_requests,
        sum_decode_kv_tokens: workload.sum_decode_kv_tokens,
        var_decode_kv_tokens: workload.var_decode_kv_tokens,
    }
}
