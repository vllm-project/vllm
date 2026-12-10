// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Pure-Rust error type for the KV-cache core; converted to `PyErr` only at
//! the Python binding boundary.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorKind {
    Value,
    Assertion,
    Key,
    Type,
    Index,
    Runtime,
}

/// Compact boxed error (`size_of::<KVCacheError>() == size_of::<usize>()`) so
/// `Result<T>` keeps the same hot-path stack layout as `PyResult<T>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KVCacheError(Box<(ErrorKind, String)>);

pub(crate) type Result<T> = std::result::Result<T, KVCacheError>;

impl KVCacheError {
    #[cold]
    pub(crate) fn value(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Value, msg.into())))
    }

    #[cold]
    pub(crate) fn assertion(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Assertion, msg.into())))
    }

    #[cold]
    pub(crate) fn key(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Key, msg.into())))
    }

    #[cold]
    pub(crate) fn type_err(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Type, msg.into())))
    }

    #[cold]
    pub(crate) fn index(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Index, msg.into())))
    }

    #[cold]
    pub(crate) fn runtime(msg: impl Into<String>) -> Self {
        Self(Box::new((ErrorKind::Runtime, msg.into())))
    }

    pub(crate) fn into_parts(self) -> (ErrorKind, String) {
        *self.0
    }
}

impl fmt::Display for KVCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.1)
    }
}

impl std::error::Error for KVCacheError {}
