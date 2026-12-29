// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-level `allocate_slots`, mirroring `KVCacheManager.allocate_slots` in
//! `vllm/v1/core/kv_cache_manager.py`: admission checks followed by the ordered
//! coordinator steps (skip eviction, adoption, allocation, caching).

use crate::block_table::{BlockHashSource, BlockTable};
use crate::coordinator::KVCacheCoordinator;
use crate::error::{Result, bail_invalid_argument};
use crate::managers::{AllocCheckContext, StepOutputs};

/// Request state read by [`KVCacheCoordinator::allocate_slots`].
///
/// Only `request_id` and `num_computed_tokens` are read on every call; the
/// other methods are called only when the configured policies need them, so
/// steady-state decode steps skip them. `num_tokens` and `block_hashes` may be
/// called more than once per allocation.
pub trait AllocRequest {
    fn request_id(&self) -> Result<&str>;
    fn num_computed_tokens(&self) -> Result<usize>;
    fn num_prompt_tokens(&self) -> Result<usize>;
    fn num_in_flight_tokens(&self) -> Result<usize>;
    fn num_tokens(&self) -> Result<usize>;
    fn block_hashes(&self) -> Result<&dyn BlockHashSource>;
    fn shared_prefix_boundary(&self) -> Result<usize>;
}

/// Scheduler arguments of one `allocate_slots` call.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllocSlots<'a> {
    pub num_new_tokens: usize,
    pub num_new_computed_tokens: usize,
    pub new_computed_blocks: Option<&'a [BlockTable]>,
    pub num_lookahead_tokens: usize,
    pub num_external_computed_tokens: usize,
    pub delay_cache_blocks: bool,
    pub num_encoder_tokens: usize,
    pub full_sequence_must_fit: bool,
    pub reserved_blocks: usize,
    pub watermark_blocks: usize,
    pub skip_zeroing_group_ids: &'a [usize],
    pub num_decode_step_tokens: usize,
}

#[derive(Debug)]
pub enum AllocOutcome {
    /// Not enough free blocks. Blocks outside the sliding windows may already
    /// have been freed, as in the Python manager.
    DoesNotFit,
    NoNewBlocks,
    NewBlocks(Vec<BlockTable>),
}

impl KVCacheCoordinator {
    pub fn allocate_slots(
        &mut self,
        outputs: &mut StepOutputs,
        request: &impl AllocRequest,
        args: AllocSlots<'_>,
    ) -> Result<AllocOutcome> {
        let AllocSlots {
            num_new_tokens,
            num_new_computed_tokens,
            new_computed_blocks,
            num_lookahead_tokens,
            num_external_computed_tokens,
            delay_cache_blocks,
            num_encoder_tokens,
            full_sequence_must_fit,
            reserved_blocks,
            watermark_blocks,
            skip_zeroing_group_ids,
            num_decode_step_tokens,
        } = args;
        if num_new_tokens == 0 && num_external_computed_tokens == 0 && num_new_computed_tokens == 0
        {
            bail_invalid_argument!(
                "num_new_tokens must be greater than 0 when there are no computed tokens to adopt"
            );
        }

        let request_id = request.request_id()?;
        let num_computed_tokens = request.num_computed_tokens()?;
        let num_prompt_tokens = if self.needs_prompt_metadata {
            Some(request.num_prompt_tokens()?)
        } else {
            None
        };
        let num_in_flight_tokens = if self.has_remove_skipped {
            request.num_in_flight_tokens()?
        } else {
            0
        };
        let mut req_id_opt = self.req_ids.get(request_id);

        let num_local_computed_tokens = num_computed_tokens + num_new_computed_tokens;
        if num_new_computed_tokens > 0
            && let Some(computed) = new_computed_blocks
            && self.has_unmaterialized_hit(computed, num_local_computed_tokens)?
        {
            return Ok(AllocOutcome::DoesNotFit);
        }
        let unclamped_total = num_local_computed_tokens + num_external_computed_tokens;
        let clamped_total = unclamped_total.min(self.max_model_len);
        let num_tokens_main_model = clamped_total + num_new_tokens;
        let num_tokens = (num_tokens_main_model + num_lookahead_tokens).min(self.max_model_len);

        let prefill_end = if self.has_mamba_prefix_cached
            && (full_sequence_must_fit || num_tokens_main_model > unclamped_total + 1)
        {
            let req_num_tokens = request.num_tokens()?;
            num_prompt_tokens.unwrap_or(0).max(req_num_tokens.saturating_sub(1))
        } else {
            0
        };
        let (boundaries_buf, boundaries_len, cached_shared_boundary) = if self.has_sparse_swa {
            let shared = request.shared_prefix_boundary()?;
            let (buf, len) = self.compute_reachable_boundaries(num_prompt_tokens, shared);
            (buf, len, Some(shared))
        } else {
            ([0; 3], 0, None)
        };
        let boundaries = &boundaries_buf[..boundaries_len];

        let step = AllocCheckContext {
            req_id: req_id_opt,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens: unclamped_total,
            num_local_computed_tokens,
            prefill_end,
            num_prompt_tokens,
            apply_admission_cap: false,
            reachable_boundaries: boundaries,
        };
        if full_sequence_must_fit {
            let full_num_tokens = request.num_tokens()?.min(self.max_model_len);
            let admission = AllocCheckContext {
                num_tokens: full_num_tokens
                    .saturating_add(num_decode_step_tokens)
                    .min(self.max_model_len),
                num_tokens_main_model: full_num_tokens,
                total_computed_tokens: clamped_total,
                apply_admission_cap: true,
                ..step
            };
            let full_required = self.get_num_blocks_to_allocate(
                &admission,
                new_computed_blocks.unwrap_or(&self.empty_groups),
            )?;
            if full_required.saturating_add(watermark_blocks).saturating_add(reserved_blocks)
                > self.pool.num_free_blocks()
            {
                return Ok(AllocOutcome::DoesNotFit);
            }
        }

        let processed_computed_tokens = if self.has_remove_skipped {
            let processed = clamped_total.saturating_sub(num_in_flight_tokens);
            if let Some(req_id) = req_id_opt {
                self.remove_skipped_blocks_by_id(req_id, processed, num_prompt_tokens)?;
            }
            processed
        } else {
            0
        };

        let needed = self
            .get_num_blocks_to_allocate(&step, new_computed_blocks.unwrap_or(&self.empty_groups))?;
        if needed.saturating_add(watermark_blocks).saturating_add(reserved_blocks)
            > self.pool.num_free_blocks()
        {
            return Ok(AllocOutcome::DoesNotFit);
        }

        if new_computed_blocks.is_some() || num_external_computed_tokens > 0 {
            req_id_opt = Some(self.allocate_new_computed_blocks(
                outputs,
                req_id_opt,
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                num_external_computed_tokens,
                num_tokens_main_model,
                skip_zeroing_group_ids,
            )?);
        }

        let (req_id, new_groups) = self.allocate_new_blocks(
            outputs,
            req_id_opt,
            request_id,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            boundaries,
        )?;
        let outcome = new_groups.map_or(AllocOutcome::NoNewBlocks, AllocOutcome::NewBlocks);

        if delay_cache_blocks {
            return Ok(outcome);
        }

        let event_checkpoint = self.pool.raw_events_len();
        let cache_res: Result<()> = (|| {
            if self.has_mamba_prefix_cached && num_tokens_main_model > unclamped_total + 1 {
                let block_hashes = if self.config.enable_caching {
                    Some(request.block_hashes()?)
                } else {
                    None
                };
                self.prepare_prefill_checkpoints(
                    outputs,
                    req_id,
                    request_id,
                    block_hashes,
                    unclamped_total,
                    num_tokens_main_model,
                    prefill_end,
                    num_prompt_tokens,
                )?;
            }

            if self.config.enable_caching
                && self.needs_caching(
                    req_id,
                    num_tokens_main_model,
                    processed_computed_tokens,
                    num_prompt_tokens,
                )
            {
                let num_tokens_to_cache = num_tokens_main_model.min(request.num_tokens()?);
                if num_tokens_to_cache > 0 {
                    let shared_prefix_boundary = if let Some(shared) = cached_shared_boundary {
                        shared
                    } else if self.has_mamba_prefix_cached
                        || self.config.retention_interval.is_some()
                    {
                        request.shared_prefix_boundary()?
                    } else {
                        0
                    };
                    let block_hashes = request.block_hashes()?;
                    self.cache_blocks_by_id(
                        outputs,
                        req_id,
                        request_id,
                        block_hashes,
                        num_tokens_to_cache,
                        num_prompt_tokens,
                        shared_prefix_boundary,
                        num_computed_tokens,
                    )?;
                }
            }
            Ok(())
        })();
        if let Err(err) = cache_res {
            self.pool.drop_stored_events_since(event_checkpoint);
            return Err(err);
        }
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use expect_test::expect;

    use super::*;
    use crate::block_pool::BlockPool;
    use crate::managers::ManagerConfig;

    const BLOCK_SIZE: usize = 16;

    /// One distinct hash per full block of the request.
    struct Hashes(Vec<[u8; 1]>);

    impl BlockHashSource for Hashes {
        fn len(&self) -> Result<usize> {
            Ok(self.0.len())
        }

        fn lookup_groups(
            &self,
            pool: &BlockPool,
            hash_idx: usize,
            group_ids: &[usize],
            out: &mut Vec<u32>,
        ) -> Result<bool> {
            out.clear();
            for &gid in group_ids {
                let Some(block_id) = pool.find_cached(&self.0[hash_idx], gid) else {
                    return Ok(false);
                };
                out.push(block_id);
            }
            Ok(true)
        }

        fn extract_boxed(&self, hash_idx: usize) -> Result<Box<[u8]>> {
            Ok(self.0[hash_idx].into())
        }
    }

    /// Request that records every field `allocate_slots` reads.
    struct Request {
        num_computed_tokens: usize,
        num_tokens: usize,
        hashes: Hashes,
        reads: RefCell<Vec<&'static str>>,
    }

    impl Request {
        fn new(num_tokens: usize) -> Self {
            Self {
                num_computed_tokens: 0,
                num_tokens,
                hashes: Hashes((0..num_tokens / BLOCK_SIZE).map(|i| [i as u8]).collect()),
                reads: RefCell::default(),
            }
        }

        fn read<T>(&self, field: &'static str, value: T) -> Result<T> {
            self.reads.borrow_mut().push(field);
            Ok(value)
        }
    }

    impl AllocRequest for Request {
        fn request_id(&self) -> Result<&str> {
            self.read("request_id", "r0")
        }

        fn num_computed_tokens(&self) -> Result<usize> {
            self.read("num_computed_tokens", self.num_computed_tokens)
        }

        fn num_prompt_tokens(&self) -> Result<usize> {
            self.read("num_prompt_tokens", self.num_tokens)
        }

        fn num_in_flight_tokens(&self) -> Result<usize> {
            self.read("num_in_flight_tokens", 0)
        }

        fn num_tokens(&self) -> Result<usize> {
            self.read("num_tokens", self.num_tokens)
        }

        fn block_hashes(&self) -> Result<&dyn BlockHashSource> {
            self.read("block_hashes", &self.hashes as &dyn BlockHashSource)
        }

        fn shared_prefix_boundary(&self) -> Result<usize> {
            self.read("shared_prefix_boundary", 0)
        }
    }

    const FULL: ManagerConfig = ManagerConfig::FullAttention {
        block_size: BLOCK_SIZE,
        max_admission_blocks: 0,
    };

    fn coordinator(num_blocks: usize, manager_configs: Vec<ManagerConfig>) -> KVCacheCoordinator {
        KVCacheCoordinator::new(
            num_blocks,
            128,
            BLOCK_SIZE,
            BLOCK_SIZE,
            0,
            true,
            false,
            false,
            false,
            false,
            None,
            manager_configs,
            None,
        )
        .unwrap()
    }

    fn allocate(
        coordinator: &mut KVCacheCoordinator,
        request: &Request,
        args: AllocSlots<'_>,
    ) -> (AllocOutcome, Vec<&'static str>) {
        let outcome =
            coordinator.allocate_slots(&mut StepOutputs::default(), request, args).unwrap();
        (outcome, request.reads.take())
    }

    fn new_tokens(num_new_tokens: usize) -> AllocSlots<'static> {
        AllocSlots {
            num_new_tokens,
            ..AllocSlots::default()
        }
    }

    #[test]
    fn evict_only_complete_skipped_blocks_per_group() {
        let mut coordinator = coordinator(
            16,
            vec![
                FULL,
                ManagerConfig::SlidingWindow {
                    block_size: BLOCK_SIZE,
                    window_size: 32,
                    extra_retained_tokens: 0,
                    prefix_cacheable: true,
                    same_step_hits: true,
                    max_admission_blocks: 0,
                },
                ManagerConfig::ChunkedLocal {
                    block_size: BLOCK_SIZE,
                    chunk_size: 32,
                    max_admission_blocks: 0,
                },
            ],
        );
        allocate(&mut coordinator, &Request::new(64), new_tokens(64));
        let mut expected = coordinator.get_block_ids("r0");
        let free = coordinator.pool.num_free_blocks();
        expected[1][0] = 0;
        expected[2][..2].fill(0);
        for _ in 0..2 {
            coordinator.remove_skipped_blocks("r0", 48, None).unwrap();
            assert_eq!(coordinator.get_block_ids("r0"), expected);
            assert_eq!(coordinator.pool.num_free_blocks(), free + 3);
        }
    }

    #[test]
    fn decode_reads_request_state_only_when_needed() {
        let mut coordinator = coordinator(8, vec![FULL]);
        let mut request = Request::new(32);
        let prefill = allocate(&mut coordinator, &request, new_tokens(32));
        (request.num_computed_tokens, request.num_tokens) = (32, 33);
        let first_decode = allocate(&mut coordinator, &request, new_tokens(1));
        (request.num_computed_tokens, request.num_tokens) = (33, 34);
        let steady_decode = allocate(&mut coordinator, &request, new_tokens(1));
        expect![[r#"
            [
                (
                    NewBlocks(
                        [
                            BlockTable {
                                blocks: [
                                    1,
                                    2,
                                ],
                                first_live: 0,
                            },
                        ],
                    ),
                    [
                        "request_id",
                        "num_computed_tokens",
                        "num_tokens",
                        "block_hashes",
                    ],
                ),
                (
                    NewBlocks(
                        [
                            BlockTable {
                                blocks: [
                                    3,
                                ],
                                first_live: 0,
                            },
                        ],
                    ),
                    [
                        "request_id",
                        "num_computed_tokens",
                    ],
                ),
                (
                    NoNewBlocks,
                    [
                        "request_id",
                        "num_computed_tokens",
                    ],
                ),
            ]
        "#]]
        .assert_debug_eq(&[prefill, first_decode, steady_decode]);
    }

    #[test]
    fn delayed_caching_skips_hash_reads() {
        let mut coordinator = coordinator(8, vec![FULL]);
        let request = Request::new(32);
        let args = AllocSlots {
            delay_cache_blocks: true,
            ..new_tokens(32)
        };
        expect![[r#"
            (
                NewBlocks(
                    [
                        BlockTable {
                            blocks: [
                                1,
                                2,
                            ],
                            first_live: 0,
                        },
                    ],
                ),
                [
                    "request_id",
                    "num_computed_tokens",
                ],
            )
        "#]]
        .assert_debug_eq(&allocate(&mut coordinator, &request, args));
    }

    #[test]
    fn free_clears_request_bookkeeping() {
        for deferred in [false, true] {
            let window = ManagerConfig::SlidingWindow {
                block_size: BLOCK_SIZE,
                window_size: 2 * BLOCK_SIZE,
                extra_retained_tokens: 0,
                prefix_cacheable: true,
                same_step_hits: true,
                max_admission_blocks: 0,
            };
            let mut coord = coordinator(8, vec![FULL, window]);
            let request = Request::new(32);
            allocate(&mut coord, &request, new_tokens(32));
            let id = coord.req_ids.get("r0").unwrap();
            for manager in &coord.managers {
                assert!(manager.has_cached_entry(id));
            }

            let mut outputs = StepOutputs::default();
            if deferred {
                coord.pop_blocks_for_free(&mut outputs, "r0", None, 32, None, 0, false).unwrap();
            } else {
                coord.free(&mut outputs, "r0", None, 32, None, 0, false).unwrap();
            }
            assert!(coord.req_ids.get("r0").is_none());
            for manager in &coord.managers {
                assert!(manager.request_block_slice(id).is_empty());
                assert!(!manager.has_cached_entry(id));
            }
        }
    }

    #[test]
    fn free_block_margins_reject_before_allocating() {
        // Block 0 is the null block, so 3 of the 4 blocks are free; the
        // request needs 2.
        let mut coordinator = coordinator(4, vec![FULL]);
        let request = Request::new(32);
        let args = new_tokens(32);
        let rejected = [
            AllocSlots {
                watermark_blocks: 2,
                ..args
            },
            AllocSlots {
                reserved_blocks: 2,
                ..args
            },
            AllocSlots {
                full_sequence_must_fit: true,
                watermark_blocks: 2,
                ..args
            },
        ]
        .map(|args| allocate(&mut coordinator, &request, args).0);
        let free_after_rejects = coordinator.pool.num_free_blocks();
        let admitted = allocate(
            &mut coordinator,
            &request,
            AllocSlots {
                watermark_blocks: 1,
                ..args
            },
        )
        .0;
        expect![[r#"
            (
                [
                    DoesNotFit,
                    DoesNotFit,
                    DoesNotFit,
                ],
                3,
                NewBlocks(
                    [
                        BlockTable {
                            blocks: [
                                1,
                                2,
                            ],
                            first_live: 0,
                        },
                    ],
                ),
            )
        "#]]
        .assert_debug_eq(&(rejected, free_after_rejects, admitted));
    }

    #[test]
    fn rejects_an_empty_step_before_reading_the_request() {
        let mut coordinator = coordinator(4, vec![FULL]);
        let request = Request::new(32);
        let err = coordinator
            .allocate_slots(&mut StepOutputs::default(), &request, AllocSlots::default())
            .unwrap_err();
        expect![[r#"
            (
                InvalidArgument {
                    message: "num_new_tokens must be greater than 0 when there are no computed tokens to adopt",
                },
                [],
            )
        "#]].assert_debug_eq(&(err.into_inner(), request.reads.take()));
    }
}
