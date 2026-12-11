// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Request-level `allocate_slots`, mirroring `KVCacheManager.allocate_slots` in
//! `vllm/v1/core/kv_cache_manager.py`: admission checks followed by the ordered
//! coordinator steps (skip eviction, adoption, allocation, caching).

use crate::block_table::{BlockHashSource, BlockTable};
use crate::coordinator::{CoordAllocCheck, KVCacheCoordinator};
use crate::error::{Result, bail_invalid_argument};
use crate::managers::StepOutputs;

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

        if full_sequence_must_fit {
            let full_num_tokens = request.num_tokens()?.min(self.max_model_len);
            let full_required = self.get_num_blocks_to_allocate(&CoordAllocCheck {
                req_id: req_id_opt,
                num_tokens: full_num_tokens,
                num_tokens_main_model: full_num_tokens,
                num_encoder_tokens,
                total_computed_tokens: clamped_total,
                num_local_computed_tokens,
                computed_groups: new_computed_blocks.unwrap_or(&self.empty_groups),
                prefill_end,
                num_prompt_tokens,
                apply_admission_cap: true,
            })?;
            if full_required + watermark_blocks > self.pool.num_free_blocks() {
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

        let needed = self.get_num_blocks_to_allocate(&CoordAllocCheck {
            req_id: req_id_opt,
            num_tokens,
            num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens: unclamped_total,
            num_local_computed_tokens,
            computed_groups: new_computed_blocks.unwrap_or(&self.empty_groups),
            prefill_end,
            num_prompt_tokens,
            apply_admission_cap: false,
        })?;
        let available = self.pool.num_free_blocks() as isize - reserved_blocks as isize;
        if (needed + watermark_blocks) as isize > available {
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
        )?;
        let outcome = new_groups.map_or(AllocOutcome::NoNewBlocks, AllocOutcome::NewBlocks);

        if delay_cache_blocks {
            return Ok(outcome);
        }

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
                let shared_prefix_boundary =
                    if self.has_mamba_prefix_cached || self.config.retention_interval.is_some() {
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
        Ok(outcome)
    }
}
