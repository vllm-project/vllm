// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Self-contained KV-cache metadata engine exposed to Python.

mod block_pool;
mod block_table;
mod coordinator;
mod error;
mod manager_core;
mod managers;

use pyo3::exceptions::{PyAssertionError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use thiserror_ext::AsReport;

use crate::error::{ErrorKind, KVCacheError};

impl From<KVCacheError> for PyErr {
    fn from(err: KVCacheError) -> Self {
        match err.into_inner() {
            kind @ (ErrorKind::InvalidConfig { .. }
            | ErrorKind::InvalidArgument { .. }
            | ErrorKind::BlockIdOutOfRange { .. }
            | ErrorKind::NoFreeBlocks) => PyValueError::new_err(kind.to_string()),
            kind @ ErrorKind::UnknownRequest { .. } => PyKeyError::new_err(kind.to_string()),
            kind @ ErrorKind::Invariant { .. } => PyAssertionError::new_err(kind.to_string()),
            // Re-raise the caller's own exception with its type and traceback.
            ErrorKind::BlockHashSource(source) => match source.downcast::<PyErr>() {
                Ok(err) => *err,
                Err(source) => PyRuntimeError::new_err(source.to_report_string()),
            },
        }
    }
}

#[pymodule]
fn _rust_kv_cache(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<manager_core::KVCacheManagerCore>()?;
    m.add_class::<manager_core::PyManagerConfig>()?;
    m.add_class::<manager_core::NativeBlockView>()?;
    Ok(())
}
