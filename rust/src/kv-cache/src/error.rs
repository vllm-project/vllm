// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Pure-Rust error type for the KV-cache core; converted to `PyErr` only at
//! the Python binding boundary.

use thiserror::Error;
use thiserror_ext::{Construct, Macro};

pub type BoxedError = Box<dyn std::error::Error + Send + Sync>;

/// Failures of the KV-cache core, one variant per category a caller handles
/// differently.
#[derive(Debug, Error, Construct, Macro, thiserror_ext::Box)]
#[thiserror_ext(newtype(name = KVCacheError), macro(path = "crate::error"))]
pub enum ErrorKind {
    /// The cache layout cannot be served; detected when the manager is built.
    #[error("{message}")]
    InvalidConfig { message: String },
    /// A caller argument breaks the call's contract, such as an unaligned
    /// token count or a block table with the wrong number of groups.
    #[error("{message}")]
    InvalidArgument { message: String },
    #[error("block ID {block_id} is outside a {num_blocks}-block pool")]
    BlockIdOutOfRange { block_id: u32, num_blocks: usize },
    #[error("request {request_id:?} has no allocated blocks")]
    UnknownRequest { request_id: String },
    #[error("no free KV cache blocks")]
    NoFreeBlocks,
    /// The core's own bookkeeping is inconsistent. This is a bug, and the
    /// manager state can no longer be trusted.
    #[error("{message}")]
    Invariant { message: String },
    /// The caller's request state, such as an attribute or a block hash,
    /// could not be read. The source stays intact so the binding can re-raise
    /// the caller's original error.
    #[error("failed to read request state")]
    RequestSource(#[source] BoxedError),
}

// Keep `Result<T>` one pointer wide so hot paths have the same stack layout
// as `PyResult<T>`.
const _: () = assert!(size_of::<KVCacheError>() == size_of::<usize>());

pub type Result<T> = std::result::Result<T, KVCacheError>;
