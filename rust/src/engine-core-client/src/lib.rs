// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod client;
mod coordinator;
mod error;
pub mod kv_events;
mod metrics;
pub mod mock_engine;
mod prompt_block_hasher;
pub mod protocol;
pub mod runtime;
#[cfg(any(test, feature = "test-util"))]
pub mod test_utils;
mod transport;

pub use client::{
    AbortCause, CoordinatorMode, EngineCoreClient, EngineCoreClientConfig, EngineCoreOutputStream,
    EngineCoreStreamDelivery, EngineCoreStreamOutput, NotReady, RequestObserver,
    SuffixCorpusAdmission, TransportMode,
};
pub use error::{Error, Result};
pub use metrics::EngineLoadReport;
pub use transport::{ENGINE_CORE_DEAD_SENTINEL, EngineId};

#[cfg(test)]
mod tests;
