// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use bytes::Bytes;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tracing::warn;
use zeromq::RouterSendHalf;

use crate::protocol::encode_msgpack;
use crate::protocol::request::EngineCoreRequestType;
use crate::transport::{self, ConnectedEngine};

struct ApprovedOutput {
    token_ids: Vec<u32>,
    _permit: OwnedSemaphorePermit,
}

/// Best-effort suffix corpus updates scoped to one engine.
#[derive(Clone)]
pub struct SuffixCorpusAdmission {
    pending: mpsc::Sender<ApprovedOutput>,
    budget: Arc<Semaphore>,
    capacity: NonZeroU32,
}

impl fmt::Debug for SuffixCorpusAdmission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SuffixCorpusAdmission")
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl PartialEq for SuffixCorpusAdmission {
    fn eq(&self, other: &Self) -> bool {
        self.pending.same_channel(&other.pending)
    }
}

impl SuffixCorpusAdmission {
    pub(crate) fn new(
        engine: &ConnectedEngine,
        input_send: &RouterSendHalf,
        handle: &Handle,
    ) -> Option<Self> {
        let capacity =
            NonZeroU32::new(engine.ready_response.suffix_corpus_capacity.try_into().ok()?)?;
        let budget = Arc::new(Semaphore::new(capacity.get() as usize + 1));
        let queued = engine.ready_response.max_num_seqs.min(u64::from(capacity.get())).max(1);
        let (pending, mut incoming) = mpsc::channel::<ApprovedOutput>(queued as usize);
        let engine_id = engine.engine_id.clone();
        let mut input_send = input_send.clone();
        handle.spawn(async move {
            while let Some(output) = incoming.recv().await {
                let payload = match encode_msgpack(&[output.token_ids]) {
                    Ok(payload) => Bytes::from(payload),
                    Err(error) => {
                        warn!(error = %error.as_report(), "could not encode a suffix corpus update");
                        continue;
                    }
                };
                if let Err(error) = transport::send_message(
                    &mut input_send,
                    &engine_id,
                    EngineCoreRequestType::AddSuffixCorpus.to_frame(),
                    payload,
                    Vec::new(),
                )
                .await
                {
                    warn!(error = %error.as_report(), "could not update the suffix corpus");
                }
            }
        });
        Some(Self {
            pending,
            budget,
            capacity,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity.get() as usize
    }

    /// Queue a document without blocking response completion.
    pub fn admit(self, token_ids: Vec<u32>) {
        if token_ids.is_empty() || token_ids.len() > self.capacity() {
            return;
        }
        let Ok(cost) = u32::try_from(token_ids.len() + 1) else {
            return;
        };
        if let Ok(permit) = self.budget.try_acquire_many_owned(cost) {
            let _ = self.pending.try_send(ApprovedOutput {
                token_ids,
                _permit: permit,
            });
        }
    }
}
