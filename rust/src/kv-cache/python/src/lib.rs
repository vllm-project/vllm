// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine exposed to Python.

mod block_pool;
mod block_table;
mod coordinator;
mod engine;
mod managers;

use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<engine::KVCacheEngine>()?;
    m.add_class::<managers::ManagerConfig>()?;
    m.add_class::<block_table::NativeBlockView>()?;
    Ok(())
}
