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
    EngineCoreStreamDelivery, EngineCoreStreamOutput, NotReady, RequestObserver, TransportMode,
};
pub use error::{Error, Result};
/// The prompt block hasher and its inputs, for frontends that hash prompts
/// before sending them. `BlockHash` and `PrefixHashConfig` stay on their
/// protocol paths, where the wire types reference them.
pub use prompt_block_hasher::{HashRequest, LoraKey, PromptBlockHasher};
pub use transport::{ENGINE_CORE_DEAD_SENTINEL, EngineId};

#[cfg(test)]
mod tests;
