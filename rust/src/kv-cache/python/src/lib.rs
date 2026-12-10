// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine exposed to Python.

mod block_pool;
mod block_table;
mod coordinator;
mod engine;
mod error;
mod managers;

use pyo3::exceptions::{PyAssertionError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

impl From<error::KVCacheError> for PyErr {
    fn from(err: error::KVCacheError) -> Self {
        let (kind, msg) = err.into_parts();
        match kind {
            error::ErrorKind::Value => PyValueError::new_err(msg),
            error::ErrorKind::Assertion => PyAssertionError::new_err(msg),
            error::ErrorKind::Key => PyKeyError::new_err(msg),
        }
    }
}

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<engine::KVCacheEngine>()?;
    m.add_class::<managers::ManagerConfig>()?;
    m.add_class::<block_table::NativeBlockView>()?;
    Ok(())
}
