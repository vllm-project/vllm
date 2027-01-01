// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use bytes::Bytes;
use serde_tuple::Serialize_tuple;
use thiserror_ext::AsReport as _;
use tokio::runtime::Handle;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use tracing::warn;
use zeromq::RouterSendHalf;

use crate::protocol::request::{EngineCoreRequest, EngineCoreRequestType};
use crate::transport::{self, ConnectedEngine};

#[derive(Clone, Default, PartialEq, Serialize_tuple)]
struct SuffixCorpusKey {
    cache_salt: Option<String>,
    lora_name: Option<String>,
    lora_path: Option<String>,
}

struct ApprovedOutput {
    token_ids: Vec<u32>,
    key: SuffixCorpusKey,
    _permit: OwnedSemaphorePermit,
}

/// Best-effort suffix corpus updates scoped to one engine.
#[derive(Clone)]
pub struct SuffixCorpusAdmission {
    pending: mpsc::Sender<ApprovedOutput>,
    budget: Arc<Semaphore>,
    capacity: NonZeroU32,
    key: SuffixCorpusKey,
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
        self.pending.same_channel(&other.pending) && self.key == other.key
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
                let payload = match rmp_serde::to_vec(&[(output.token_ids, output.key)]) {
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
            key: SuffixCorpusKey::default(),
        })
    }

    pub(crate) fn for_request(&self, request: &EngineCoreRequest) -> Self {
        let lora = request.lora_request.as_ref();
        Self {
            key: SuffixCorpusKey {
                cache_salt: request.cache_salt.clone(),
                lora_name: lora.map(|adapter| adapter.lora_name.clone()),
                lora_path: lora.map(|adapter| adapter.lora_path.clone()),
            },
            ..self.clone()
        }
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
                key: self.key,
                _permit: permit,
            });
        }
    }
}
