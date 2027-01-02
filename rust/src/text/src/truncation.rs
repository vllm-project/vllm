// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Which side of the prompt to discard when truncation is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TruncationSide {
    /// Keep the last N tokens, discarding the prompt prefix.
    Left,
    /// Keep the first N tokens, discarding the prompt suffix.
    Right,
}

/// Maximum number of prompt tokens to retain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptTruncationLimit {
    /// Retain `max_model_len - 1` tokens, holding one token of context back
    /// so generation always has room for at least one output token.
    ///
    /// Python's `TokenizeParams.max_truncation_tokens`; `max_tokens` is an
    /// upper bound that is clamped after tokenization, not a reservation.
    InputBudget,
    /// Retain at most the given number of prompt tokens.
    Fixed(u64),
}

/// Typed prompt-truncation policy used inside the text frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTruncation {
    /// Maximum number of prompt tokens to retain.
    pub limit: PromptTruncationLimit,
    /// Side from which excess prompt tokens are discarded.
    pub side: TruncationSide,
}

impl PromptTruncation {
    /// Convert the OpenAI-compatible integer representation into a typed policy.
    pub fn from_wire(limit: i64, side: TruncationSide) -> Result<Self> {
        let limit = match limit {
            -1 => PromptTruncationLimit::InputBudget,
            0.. => PromptTruncationLimit::Fixed(limit as u64),
            _ => return Err(Error::InvalidTruncatePromptTokens { value: limit }),
        };
        Ok(Self { limit, side })
    }

    /// Truncate `prompt_token_ids` to the limit.
    ///
    /// `special_tokens_mask`, one entry per token, marks the special tokens the
    /// tokenizer added to a text prompt. As in transformers' truncation, all of
    /// them are kept and only the text is truncated, unless there are more of
    /// them than the limit. Keep the mask aligned with the retained IDs so
    /// callers can reconstruct the visible prompt.
    pub(crate) fn apply(
        self,
        prompt_token_ids: &mut Vec<u32>,
        special_tokens_mask: Option<&mut Vec<bool>>,
        max_model_len: u32,
    ) -> Result<()> {
        let max_input_tokens = match self.limit {
            PromptTruncationLimit::InputBudget => max_model_len.saturating_sub(1),
            PromptTruncationLimit::Fixed(limit) => {
                if limit > u64::from(max_model_len) {
                    return Err(Error::TruncatePromptTokensExceedsMaxModelLen {
                        value: limit,
                        max_model_len,
                    });
                }
                limit as u32
            }
        } as usize;

        if prompt_token_ids.len() <= max_input_tokens {
            return Ok(());
        }

        let num_added = special_tokens_mask
            .as_ref()
            .map_or(0, |mask| mask.iter().filter(|&&added| added).count());
        if num_added > 0
            && num_added <= max_input_tokens
            && let Some(mask) = special_tokens_mask
        {
            let num_text = prompt_token_ids.len() - num_added;
            let num_kept_text = max_input_tokens - num_added;
            let kept_text = match self.side {
                TruncationSide::Left => num_text - num_kept_text..num_text,
                TruncationSide::Right => 0..num_kept_text,
            };
            let mut text_index = 0..;
            let mut write = 0;
            for read in 0..mask.len() {
                if mask[read] || kept_text.contains(&text_index.next().unwrap()) {
                    prompt_token_ids[write] = prompt_token_ids[read];
                    mask[write] = mask[read];
                    write += 1;
                }
            }
            prompt_token_ids.truncate(write);
            mask.truncate(write);
            return Ok(());
        }

        let len = prompt_token_ids.len();
        let discarded = match self.side {
            TruncationSide::Left => 0..len - max_input_tokens,
            TruncationSide::Right => max_input_tokens..len,
        };
        prompt_token_ids.drain(discarded.clone());
        if let Some(mask) = special_tokens_mask {
            mask.drain(discarded);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn parses_wire_limits() {
        assert_eq!(
            PromptTruncation::from_wire(-1, TruncationSide::Left).unwrap(),
            PromptTruncation {
                limit: PromptTruncationLimit::InputBudget,
                side: TruncationSide::Left,
            }
        );
        assert_eq!(
            PromptTruncation::from_wire(0, TruncationSide::Right).unwrap(),
            PromptTruncation {
                limit: PromptTruncationLimit::Fixed(0),
                side: TruncationSide::Right,
            }
        );
        assert_matches!(
            PromptTruncation::from_wire(-2, TruncationSide::Left),
            Err(Error::InvalidTruncatePromptTokens { value: -2 })
        );
    }

    #[test]
    fn applies_fixed_limit_from_either_side() {
        let mut left = vec![1, 2, 3, 4, 5];
        PromptTruncation {
            limit: PromptTruncationLimit::Fixed(3),
            side: TruncationSide::Left,
        }
        .apply(&mut left, None, 90)
        .unwrap();
        assert_eq!(left, vec![3, 4, 5]);

        let mut right = vec![1, 2, 3, 4, 5];
        PromptTruncation {
            limit: PromptTruncationLimit::Fixed(3),
            side: TruncationSide::Right,
        }
        .apply(&mut right, None, 90)
        .unwrap();
        assert_eq!(right, vec![1, 2, 3]);
    }

    #[test]
    fn keeps_added_special_tokens_and_truncates_the_text() {
        // `[CLS] 1 2 3 4 5 [SEP]` with the tokenizer's `[CLS]` and `[SEP]` marked.
        let truncate = |limit, side| {
            let mut prompt = vec![100, 1, 2, 3, 4, 5, 101];
            let mut mask = vec![true, false, false, false, false, false, true];
            PromptTruncation {
                limit: PromptTruncationLimit::Fixed(limit),
                side,
            }
            .apply(&mut prompt, Some(&mut mask), 90)
            .unwrap();
            assert_eq!(
                mask,
                prompt.iter().map(|id| matches!(id, 100 | 101)).collect::<Vec<_>>()
            );
            prompt
        };
        assert_eq!(truncate(4, TruncationSide::Left), vec![100, 4, 5, 101]);
        assert_eq!(truncate(4, TruncationSide::Right), vec![100, 1, 2, 101]);
        assert_eq!(truncate(2, TruncationSide::Left), vec![100, 101]);
        // With more added tokens than the limit, the prompt is sliced as is.
        assert_eq!(truncate(1, TruncationSide::Left), vec![101]);
        assert_eq!(truncate(1, TruncationSide::Right), vec![100]);
    }

    #[test]
    fn input_budget_holds_back_one_token_for_output() {
        let mut prompt = vec![0; 100];
        PromptTruncation {
            limit: PromptTruncationLimit::InputBudget,
            side: TruncationSide::Left,
        }
        .apply(&mut prompt, None, 70)
        .unwrap();
        assert_eq!(prompt.len(), 69);
    }

    #[test]
    fn fixed_limit_cannot_exceed_max_model_len() {
        let mut prompt = vec![1, 2, 3];
        let error = PromptTruncation {
            limit: PromptTruncationLimit::Fixed(80),
            side: TruncationSide::Left,
        }
        .apply(&mut prompt, None, 70)
        .unwrap_err();
        assert_matches!(
            error,
            Error::TruncatePromptTokensExceedsMaxModelLen {
                value: 80,
                max_model_len: 70
            }
        );

        let mut prompt = vec![1, 2, 3];
        PromptTruncation {
            limit: PromptTruncationLimit::Fixed(70),
            side: TruncationSide::Left,
        }
        .apply(&mut prompt, None, 70)
        .unwrap();
        assert_eq!(prompt, vec![1, 2, 3]);
    }

    #[test]
    fn zero_limit_clears_prompt() {
        let mut prompt = vec![1, 2, 3];
        PromptTruncation {
            limit: PromptTruncationLimit::Fixed(0),
            side: TruncationSide::Left,
        }
        .apply(&mut prompt, None, 90)
        .unwrap();
        assert!(prompt.is_empty());
    }

    #[test]
    fn limit_at_or_above_prompt_length_is_a_noop() {
        for limit in [3, 10] {
            let mut prompt = vec![1, 2, 3];
            PromptTruncation {
                limit: PromptTruncationLimit::Fixed(limit),
                side: TruncationSide::Left,
            }
            .apply(&mut prompt, None, 90)
            .unwrap();
            assert_eq!(prompt, vec![1, 2, 3]);
        }
    }
}
