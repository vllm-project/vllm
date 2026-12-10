// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The one place that decides which Python exception a KV-cache core error
//! raises.

use pyo3::PyErr;
use pyo3::exceptions::{PyAssertionError, PyKeyError, PyRuntimeError, PyValueError};
use thiserror_ext::AsReport;
use vllm_kv_cache::error::{ErrorKind, KVCacheError};

/// An error raised to Python: either a Python error passed through, or a core
/// error mapped to its exception class. The orphan rule forbids
/// `impl From<KVCacheError> for PyErr` outside the core crate, so binding
/// methods return this type and `?` works on both.
pub(crate) struct Error(PyErr);

pub(crate) type Result<T> = std::result::Result<T, Error>;

impl From<PyErr> for Error {
    fn from(err: PyErr) -> Self {
        Self(err)
    }
}

impl From<Error> for PyErr {
    fn from(err: Error) -> Self {
        err.0
    }
}

impl From<KVCacheError> for Error {
    fn from(err: KVCacheError) -> Self {
        Self(match err.into_inner() {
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
        })
    }
}
