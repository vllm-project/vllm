// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine. It knows nothing about Python;
//! `vllm-kv-cache-py` exposes it as `vllm._rust_kv_cache`.

pub mod allocation;
pub mod block_pool;
pub mod block_table;
pub mod coordinator;
pub mod error;
pub mod managers;
