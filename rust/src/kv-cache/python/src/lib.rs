// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Python binding for the `vllm-kv-cache` metadata engine.

mod error;
mod manager_core;

use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<manager_core::KVCacheManagerCore>()?;
    m.add_class::<manager_core::PyManagerConfig>()?;
    m.add_class::<manager_core::NativeBlockView>()?;
    Ok(())
}
