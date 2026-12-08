// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine exposed to Python.

mod allocator;
mod block_pool;
mod mamba;
mod prefix_index;

use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<allocator::AllocOptions>()?;
    m.add_class::<allocator::KVCacheEngine>()?;
    m.add_class::<prefix_index::GroupConfig>()?;
    m.add_class::<prefix_index::NativeBlockView>()?;
    Ok(())
}
