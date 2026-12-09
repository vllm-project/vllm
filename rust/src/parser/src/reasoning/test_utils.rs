// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Helpers for testing reasoning parsers.

use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution, Tokenizer as _};

use super::{ReasoningDelta, ReasoningParser};

/// Token IDs of the reasoning delimiters in [`fake_tokenizer`].
pub const THINK_START_ID: u32 = 256;
pub const THINK_END_ID: u32 = 257;
pub const START_THINKING_ID: u32 = 258;
pub const END_THINKING_ID: u32 = 259;
pub const MINIMAX_THINK_START_ID: u32 = 260;
pub const MINIMAX_THINK_END_ID: u32 = 261;
pub const SPECIAL_BOUNDARY_ID: u32 = 262;
pub const MM_THINK_START_ID: u32 = 263;
pub const MM_THINK_END_ID: u32 = 264;
pub const SEED_THINK_START_ID: u32 = 265;
pub const SEED_THINK_END_ID: u32 = 266;
pub const MISTRAL_THINK_START_ID: u32 = 267;
pub const MISTRAL_THINK_END_ID: u32 = 268;

/// A tokenizer with the reasoning delimiters of the built-in families as
/// dedicated tokens, plus one special token.
pub fn fake_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<think>", THINK_START_ID)
        .with_regular_token("</think>", THINK_END_ID)
        .with_regular_token("<|START_THINKING|>", START_THINKING_ID)
        .with_regular_token("<|END_THINKING|>", END_THINKING_ID)
        .with_regular_token("◁think▷", MINIMAX_THINK_START_ID)
        .with_regular_token("◁/think▷", MINIMAX_THINK_END_ID)
        .with_special_token("<special-boundary>", SPECIAL_BOUNDARY_ID)
        .with_regular_token("<mm:think>", MM_THINK_START_ID)
        .with_regular_token("</mm:think>", MM_THINK_END_ID)
        .with_regular_token("<seed:think>", SEED_THINK_START_ID)
        .with_regular_token("</seed:think>", SEED_THINK_END_ID)
        .with_regular_token("[THINK]", MISTRAL_THINK_START_ID)
        .with_regular_token("[/THINK]", MISTRAL_THINK_END_ID)
}

/// Decode `chunks` with [`fake_tokenizer`] as the frontend streams them:
/// delimiters spelled in full are their dedicated tokens, and a delimiter split
/// across chunks keeps its token anchor.
pub fn decode<const N: usize>(chunks: [&str; N]) -> [DecodedText; N] {
    decode_chunks(&fake_tokenizer(), &chunks).try_into().unwrap()
}

/// Feed one text delta into a reasoning parser as the frontend delivers it.
pub fn push_str<P: ReasoningParser + ?Sized>(parser: &mut P, delta: &str) -> ReasoningDelta {
    let [delta] = decode([delta]);
    parser.push(delta).unwrap()
}

/// Return the reasoning text of a delta, if any.
pub fn reasoning_str(delta: &ReasoningDelta) -> Option<&str> {
    delta.reasoning.as_ref().map(|piece| piece.text.as_str())
}

/// Return the content text of a delta, if any.
pub fn content_str(delta: &ReasoningDelta) -> Option<&str> {
    delta.content.as_ref().map(|piece| piece.text.as_str())
}

/// Build one chunk per piece, each carrying a single token attributed to it.
///
/// A `Some(text)` piece produces one token visibly anchored at the piece start;
/// a `None` piece produces one zero-width token. A piece spelling a delimiter
/// of [`fake_tokenizer`] carries that delimiter's token ID; every other token
/// ID is the 1-based position in the script.
pub fn attributed_chunks(pieces: &[Option<&str>]) -> Vec<DecodedText> {
    let tokenizer = fake_tokenizer();
    pieces
        .iter()
        .enumerate()
        .map(|(index, piece)| {
            let token_id =
                piece.and_then(|text| tokenizer.token_to_id(text)).unwrap_or(index as u32 + 1);
            match piece {
                Some(text) => DecodedText {
                    text: (*text).to_string(),
                    attributions: [TokenAttribution {
                        token_id,
                        anchor: TokenAnchor::Visible { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                },
                None => DecodedText {
                    text: String::new(),
                    attributions: [TokenAttribution {
                        token_id,
                        anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                },
            }
        })
        .collect()
}

/// Token attributions and text collected from a stream of reasoning deltas.
#[derive(Default)]
pub struct CollectedAttributions {
    pub reasoning_ids: Vec<u32>,
    pub content_ids: Vec<u32>,
    pub reasoning_text: String,
    pub content_text: String,
}

impl CollectedAttributions {
    /// Collect the text and token IDs of one delta.
    pub fn record(&mut self, delta: ReasoningDelta) {
        if let Some(reasoning) = delta.reasoning {
            self.reasoning_ids
                .extend(reasoning.attributions.iter().map(|attr| attr.token_id));
            self.reasoning_text.push_str(&reasoning.text);
        }
        if let Some(content) = delta.content {
            self.content_ids.extend(content.attributions.iter().map(|attr| attr.token_id));
            self.content_text.push_str(&content.text);
        }
    }
}

/// Push attributed chunks through a reasoning parser and collect what is
/// attributed to reasoning and content pieces.
pub fn collect_attributed(
    parser: &mut dyn ReasoningParser,
    chunks: Vec<DecodedText>,
) -> CollectedAttributions {
    let mut collected = CollectedAttributions::default();
    for chunk in chunks {
        collected.record(parser.push(chunk).unwrap());
    }
    collected.record(parser.finish().unwrap());
    collected
}
