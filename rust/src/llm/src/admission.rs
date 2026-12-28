// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Frontend admission limits: `--max-num-queued-reqs` and
//! `--max-num-queued-tokens`.
//!
//! Every request of this frontend goes through one process, so a pair of
//! atomic counters is the whole state. Python's API servers instead aggregate
//! per-process slots kept in shared memory.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;
use vllm_engine_core_client::RequestObserver;
use vllm_engine_core_client::protocol::output::EngineCoreOutput;

use crate::request_metrics::AdmissionRejectionCounters;
use crate::{Error, Result};

/// Queue limits checked before a request reaches engine-core. A request over
/// either one is rejected with a retryable error, served as HTTP 503 so that
/// clients and load balancers retry it elsewhere.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct AdmissionLimits {
    /// Maximum number of unfinished engine requests (waiting or running). A
    /// request with `n` samples takes `n`.
    pub max_num_queued_reqs: Option<u64>,
    /// Maximum total prompt tokens of requests that have not finished
    /// prefill. New requests are rejected once the backlog reaches it.
    pub max_num_queued_tokens: Option<u64>,
}

#[derive(Debug, Default)]
struct Counters {
    /// Unfinished engine requests.
    requests: AtomicU64,
    /// Prompt tokens of engine requests that have produced no output yet.
    prefill_tokens: AtomicU64,
}

/// Admission state shared by every request of one [`crate::EngineCoreLlm`].
#[derive(Debug)]
pub(crate) struct Admission {
    limits: AdmissionLimits,
    counters: Arc<Counters>,
    rejections: AdmissionRejectionCounters,
}

impl Admission {
    pub(crate) fn new(model_name: &str, limits: AdmissionLimits) -> Self {
        Self {
            limits,
            counters: Arc::default(),
            rejections: AdmissionRejectionCounters::resolve(model_name),
        }
    }

    /// Admit `n` engine requests, returning a permit for their request slots.
    ///
    /// Both limits are checked here and nowhere else, so a request that fans
    /// out into several engine requests admits them all at once or none of
    /// them. Their prompts are not needed yet: the token limit compares only
    /// the current backlog, and each prompt joins it when the permit is
    /// handed to [`Self::take`] at submission.
    pub(crate) fn admit(&self, n: usize) -> Result<AdmissionPermit> {
        let counters = &self.counters;
        let n = n as u64;

        // Reserve the request slots in one step, so that concurrent admissions
        // never exceed the limit together.
        let max_reqs = self.limits.max_num_queued_reqs;
        (counters.requests)
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |requests| {
                let requests = requests.checked_add(n)?;
                max_reqs.is_none_or(|max| requests <= max).then_some(requests)
            })
            .map_err(|_| {
                self.rejections.queued_reqs.inc();
                Error::QueueFull
            })?;
        // Dropped with a token rejection below, freeing the slots.
        let permit = AdmissionPermit {
            counters: Some(counters.clone()),
            slots: n,
        };

        if let Some(max) = self.limits.max_num_queued_tokens
            && counters.prefill_tokens.load(Ordering::Acquire) >= max
        {
            self.rejections.queued_tokens.inc();
            return Err(Error::PrefillBacklogFull);
        }
        Ok(permit)
    }

    /// Hand the slots of `permit` to `n` engine requests sharing a prompt of
    /// `prompt_len` tokens, which join the prefill backlog. Returns one guard
    /// per request.
    ///
    /// # Panics
    ///
    /// If `permit` was not admitted here for exactly `n` requests, which is a
    /// bug in the caller.
    pub(crate) fn take(
        &self,
        mut permit: AdmissionPermit,
        n: u32,
        prompt_len: u64,
    ) -> Vec<AdmissionGuard> {
        assert!(
            (permit.counters.as_ref())
                .is_some_and(|counters| Arc::ptr_eq(counters, &self.counters)),
            "admission permit from another Llm"
        );
        let n = u64::from(n);
        assert_eq!(
            permit.slots, n,
            "admission permit for a different number of requests"
        );
        // The guards own the slots from here on.
        permit.slots = 0;

        self.counters.prefill_tokens.fetch_add(n * prompt_len, Ordering::AcqRel);
        (0..n)
            .map(|_| AdmissionGuard {
                counters: self.counters.clone(),
                prefill_tokens: prompt_len,
            })
            .collect()
    }
}

/// Request slots admitted under the queue limits and not yet handed to an
/// engine request. [`crate::Llm::admit`] returns one, and
/// [`crate::Llm::generate_n`] takes one holding exactly its `n` slots; a
/// request that fans out splits them off with [`Self::split`]. Slots never
/// handed over are freed when the permit drops.
#[derive(Debug)]
#[must_use = "dropping a permit frees its request slots"]
pub struct AdmissionPermit {
    /// `None` for an `Llm` without frontend admission limits.
    counters: Option<Arc<Counters>>,
    slots: u64,
}

impl AdmissionPermit {
    /// A permit that counts nowhere, for an `Llm` without admission limits.
    pub(crate) fn unmetered(slots: usize) -> Self {
        Self {
            counters: None,
            slots: slots as u64,
        }
    }

    /// Split `n` slots off into a new permit, or return `None` if this one
    /// holds fewer.
    pub fn split(&mut self, n: usize) -> Option<Self> {
        let n = n as u64;
        self.slots = self.slots.checked_sub(n)?;
        Some(Self {
            counters: self.counters.clone(),
            slots: n,
        })
    }
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        if let Some(counters) = &self.counters
            && self.slots > 0
        {
            counters.requests.fetch_sub(self.slots, Ordering::AcqRel);
        }
    }
}

/// One admitted engine request, owned by engine-core-client for the
/// request's lifetime. Its prompt tokens leave the prefill backlog with the
/// first output the client receives, and its request slot is freed when the
/// request leaves the client.
#[derive(Debug)]
pub(crate) struct AdmissionGuard {
    counters: Arc<Counters>,
    /// Prompt tokens still counted in the prefill backlog.
    prefill_tokens: u64,
}

impl AdmissionGuard {
    fn end_prefill(&mut self) {
        let tokens = std::mem::take(&mut self.prefill_tokens);
        if tokens > 0 {
            self.counters.prefill_tokens.fetch_sub(tokens, Ordering::AcqRel);
        }
    }
}

impl RequestObserver for AdmissionGuard {
    fn observe_output(&mut self, _output: &EngineCoreOutput) {
        // Like Python, any output from engine-core ends the request's prefill.
        self.end_prefill();
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        self.end_prefill();
        self.counters.requests.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_limits(
        max_num_queued_reqs: Option<u64>,
        max_num_queued_tokens: Option<u64>,
    ) -> Admission {
        // The metrics registry is global: give each admission its own series.
        static NEXT_MODEL: AtomicU64 = AtomicU64::new(0);
        let model_name = format!(
            "admission-test-{}",
            NEXT_MODEL.fetch_add(1, Ordering::Relaxed)
        );
        let limits = AdmissionLimits {
            max_num_queued_reqs,
            max_num_queued_tokens,
        };
        Admission::new(&model_name, limits)
    }

    fn counts(admission: &Admission) -> (u64, u64) {
        let counters = &admission.counters;
        (
            counters.requests.load(Ordering::Acquire),
            counters.prefill_tokens.load(Ordering::Acquire),
        )
    }

    /// `vllm:admission_rejections` by `max_num_queued_reqs` and by
    /// `max_num_queued_tokens`.
    fn rejections(admission: &Admission) -> (u64, u64) {
        (
            admission.rejections.queued_reqs.get(),
            admission.rejections.queued_tokens.get(),
        )
    }

    /// Admit `n` requests sharing a prompt of `prompt_len` tokens and hand
    /// them their slots at once, as a request with `n` samples does.
    fn admit_and_take(
        admission: &Admission,
        n: u32,
        prompt_len: u64,
    ) -> Result<Vec<AdmissionGuard>> {
        let permit = admission.admit(n as usize)?;
        Ok(admission.take(permit, n, prompt_len))
    }

    #[test]
    fn unlimited_admission_still_counts() {
        let admission = with_limits(None, None);
        let guards = admit_and_take(&admission, 3, 10).unwrap();
        assert_eq!(counts(&admission), (3, 30));
        drop(guards);
        assert_eq!(counts(&admission), (0, 0));
    }

    #[test]
    fn request_limit_counts_every_sample() {
        let admission = with_limits(Some(3), None);
        let first = admit_and_take(&admission, 2, 1).unwrap();
        assert!(matches!(
            admit_and_take(&admission, 2, 1),
            Err(Error::QueueFull)
        ));
        let second = admit_and_take(&admission, 1, 1).unwrap();
        assert!(matches!(
            admit_and_take(&admission, 1, 1),
            Err(Error::QueueFull)
        ));
        assert_eq!(counts(&admission), (3, 3));
        // A rejection counts once, whatever its number of samples.
        assert_eq!(rejections(&admission), (2, 0));

        drop(first);
        assert!(admit_and_take(&admission, 2, 1).is_ok());
        drop(second);
    }

    #[test]
    fn token_limit_rejects_once_the_backlog_reaches_it() {
        let admission = with_limits(None, Some(10));
        let mut first = admit_and_take(&admission, 1, 6).unwrap();
        // Below the limit, a request is admitted even if its own prompt
        // takes the backlog past it.
        let second = admit_and_take(&admission, 1, 6).unwrap();
        assert!(matches!(
            admit_and_take(&admission, 1, 1),
            Err(Error::PrefillBacklogFull)
        ));
        // A rejection takes no request slot.
        assert_eq!(counts(&admission), (2, 12));
        assert_eq!(rejections(&admission), (0, 1));

        first[0].observe_output(&EngineCoreOutput::default());
        assert_eq!(counts(&admission), (2, 6));
        assert!(admit_and_take(&admission, 1, 1).is_ok());
        drop(second);
    }

    #[test]
    fn outputs_end_prefill_once_and_drop_frees_the_slot() {
        let admission = with_limits(Some(1), Some(10));
        let mut guard = admit_and_take(&admission, 1, 4).unwrap().pop().unwrap();
        guard.observe_output(&EngineCoreOutput::default());
        guard.observe_output(&EngineCoreOutput::default());
        assert_eq!(counts(&admission), (1, 0));
        drop(guard);
        assert_eq!(counts(&admission), (0, 0));
    }

    #[test]
    fn concurrent_admissions_never_exceed_the_request_limit() {
        let admission = with_limits(Some(8), None);
        let admitted: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> =
                (0..32).map(|_| scope.spawn(|| admit_and_take(&admission, 1, 1).ok())).collect();
            handles.into_iter().filter_map(|handle| handle.join().unwrap()).collect()
        });
        assert_eq!(admitted.len(), 8);
        assert_eq!(counts(&admission), (8, 8));
    }

    #[test]
    fn a_permit_holds_its_slots_until_handed_over_or_dropped() {
        let admission = with_limits(Some(4), None);
        let mut permit = admission.admit(3).unwrap();
        // Admitted slots count before any prompt joins the backlog.
        assert_eq!(counts(&admission), (3, 0));
        assert!(permit.split(4).is_none());

        let guards = admission.take(permit.split(1).unwrap(), 1, 5);
        assert_eq!(counts(&admission), (3, 5));
        // Slots never handed over are freed with the permit.
        drop(permit);
        assert_eq!(counts(&admission), (1, 5));
        drop(guards);
        assert_eq!(counts(&admission), (0, 0));
    }

    #[test]
    fn a_group_is_admitted_whole_or_not_at_all() {
        let admission = with_limits(Some(4), Some(10));
        let first = admit_and_take(&admission, 3, 1).unwrap();
        // One slot is left, so a group of two takes none.
        assert!(matches!(admission.admit(2), Err(Error::QueueFull)));
        assert_eq!(counts(&admission), (3, 3));
        drop(first);

        // The backlog is checked once for the whole group, so its prompts may
        // take the backlog past the limit together, like the samples of one
        // request.
        let mut group = admission.admit(3).unwrap();
        let guards: Vec<_> = [6, 6, 6]
            .into_iter()
            .flat_map(|prompt_len| admission.take(group.split(1).unwrap(), 1, prompt_len))
            .collect();
        assert_eq!(counts(&admission), (3, 18));
        // A token rejection frees the slot it reserved.
        assert!(matches!(admission.admit(1), Err(Error::PrefillBacklogFull)));
        assert_eq!(counts(&admission), (3, 18));
        assert_eq!(rejections(&admission), (1, 1));

        drop((group, guards));
        assert_eq!(counts(&admission), (0, 0));
    }

    #[test]
    fn concurrent_groups_never_split_the_last_slots() {
        let admission = with_limits(Some(6), None);
        let admitted: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> =
                (0..16).map(|_| scope.spawn(|| admission.admit(4).ok())).collect();
            handles.into_iter().filter_map(|handle| handle.join().unwrap()).collect()
        });
        // Six slots fit one group of four; every other group takes none.
        assert_eq!(admitted.len(), 1);
        assert_eq!(counts(&admission), (4, 0));
        assert_eq!(rejections(&admission), (15, 0));
    }
}
