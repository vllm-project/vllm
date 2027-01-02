// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine. It knows nothing about Python;
//! `vllm-kv-cache-py` exposes it as `vllm._rust_kv_cache`.

mod allocation;
mod block_pool;
mod block_table;
mod coordinator;
pub mod error;
mod manager;
mod managers;

pub use allocation::{AllocOutcome, AllocRequest, AllocSlots};
pub use block_pool::{BlockHash, CacheKey, RawKVCacheEvent};
pub use block_table::{BlockHashSource, BlockLookup, BlockTable};
pub use manager::{KVCacheConfig, KVCacheManager};
pub use managers::{ManagerConfig, PendingCheckpointGroup};
