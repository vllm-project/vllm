// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use itertools::Itertools as _;
use serde::{Deserialize, Serialize};
use vllm_llm::{Logprobs, PositionLogprobs};
use vllm_tokenizer::{IncrementalDecoder, Tokenizer};

use super::decoded::TokenOnlyDecoder;
use crate::error::Error;

/// One decoded token candidate and its logprob metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedTokenLogprob {
    /// Original vocabulary token ID for this candidate.
    pub token_id: u32,
    /// Log probability of this token candidate.
    pub logprob: f32,
    /// Vocabulary rank of this token candidate.
    pub rank: u32,
    /// The candidate's text; `None` when the request outputs no text. Boxed to
    /// keep such candidates small.
    pub text: Option<Box<DecodedTokenText>>,
}

/// The decoded text of one token candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedTokenText {
    /// Best-effort decoded token string.
    pub token: String,
    /// Raw bytes this candidate contributes to decoded text, so tokens that
    /// split a multi-byte character join back into it. Backends without
    /// per-token bytes give the UTF-8 of `token`.
    pub bytes: Vec<u8>,
}

impl DecodedTokenLogprob {
    /// The decoded token string; empty when the request outputs no text.
    pub fn token(&self) -> &str {
        self.text.as_ref().map_or("", |text| &text.token)
    }

    /// The raw token bytes; empty when the request outputs no text.
    pub fn bytes(&self) -> &[u8] {
        self.text.as_ref().map_or(&[], |text| &text.bytes)
    }

    /// A test candidate whose bytes are the UTF-8 of `token`, as from a backend
    /// without per-token bytes.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_text(token_id: u32, token: impl Into<String>, logprob: f32, rank: u32) -> Self {
        let token = token.into();
        Self {
            token_id,
            logprob,
            rank,
            text: Some(Box::new(DecodedTokenText {
                bytes: token.clone().into_bytes(),
                token,
            })),
        }
    }
}

/// One position's decoded token candidates and their logprobs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedPositionLogprobs {
    /// Candidate tokens for this position.
    pub entries: Vec<DecodedTokenLogprob>,
}

/// Decoded sample logprobs for generated token positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedLogprobs {
    /// Generated token positions covered by this payload.
    pub positions: Vec<DecodedPositionLogprobs>,
}

/// Decoded prompt logprobs for prompt token positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedPromptLogprobs {
    /// Original vocabulary token ID for the first prompt token.
    pub first_token_id: u32,
    /// Best-effort decoded string for the first prompt token; empty when the
    /// request outputs no text.
    ///
    /// The first prompt token has no left context to score against, so it is
    /// stored separately instead of appearing in `scored_positions`.
    pub first_token: String,
    /// Whether the token strings were decoded, rather than left empty because
    /// the request outputs no text.
    pub detokenized: bool,
    /// Scored prompt positions after the first prompt token.
    ///
    /// They are the prompt's last positions: `scored_positions[i]` corresponds
    /// to the prompt token at position `i + 1 + prompt_logprob_start`.
    pub scored_positions: Vec<DecodedPositionLogprobs>,
}

/// Decode one position's logprobs on the history of tokens pushed to `decoder`
/// before it.
///
/// Each candidate's string is the text that pushing it there would release, so
/// a token completing a character split across tokens carries the whole
/// character and a token still waiting for more bytes carries none. The strings
/// of the pushed tokens concatenate to the decoded text, except for an
/// incomplete character the output ends with. Special tokens the output skips
/// keep their spelling. Without a tokenizer the request outputs no text, so the
/// candidates carry none.
///
/// Each candidate's bytes are its own raw bytes from `tokenizer`, whatever the
/// history, or the UTF-8 of its string where the backend has none.
pub(super) fn decode_position_logprobs<T: Tokenizer + ?Sized>(
    tokenizer: Option<&T>,
    decoder: &mut dyn IncrementalDecoder,
    position: &PositionLogprobs,
) -> Result<DecodedPositionLogprobs, Error> {
    // Sized exactly: rows are held until the request finishes.
    let mut entries = Vec::with_capacity(position.entries.len());
    for entry in &position.entries {
        let text = match tokenizer {
            Some(tokenizer) => {
                let token = decoder.preview_token(entry.token_id)?;
                let bytes = tokenizer
                    .token_bytes(entry.token_id)
                    .unwrap_or_else(|| token.clone().into_bytes());
                Some(Box::new(DecodedTokenText { token, bytes }))
            }
            None => None,
        };
        entries.push(DecodedTokenLogprob {
            token_id: entry.token_id,
            logprob: entry.logprob,
            rank: entry.rank,
            text,
        });
    }
    Ok(DecodedPositionLogprobs { entries })
}

/// Decode prompt logprobs from the raw `llm` token-ID shape into the text-layer
/// decoded-token representation.
///
/// The returned payload stores the first prompt token separately and decodes
/// the remaining scored prompt positions into `scored_positions`, matching
/// vLLM's prompt-logprobs semantics. Each scored position's candidates are
/// decoded on the prompt before it, as generated positions are on the output,
/// and the first token on an empty history.
pub(super) fn decode_prompt_logprobs<T: Tokenizer + ?Sized>(
    tokenizer: Option<&T>,
    prompt_token_ids: &[u32],
    logprobs: &Logprobs,
) -> Result<DecodedPromptLogprobs, Error> {
    let first_token_id = prompt_token_ids
        .first()
        .copied()
        .expect("prompt logprobs require at least one prompt token");
    let new_decoder = |context: &[u32]| -> Box<dyn IncrementalDecoder + '_> {
        match tokenizer {
            Some(tokenizer) => tokenizer.create_decode_stream(context, false, 0),
            None => Box::new(TokenOnlyDecoder),
        }
    };
    // Like Python, which echoes it with `decode`, this drops a SentencePiece
    // dummy-prefix space, keeping the echoed prompt's `text_offset` aligned.
    let first_token = new_decoder(&[]).preview_token(first_token_id)?;

    // Rows before `prompt_logprob_start` are not scored, so the rows are the
    // prompt's last positions.
    let scored_from = prompt_token_ids.len() - logprobs.positions.len();
    let mut decoder = new_decoder(&prompt_token_ids[..scored_from]);
    let scored_positions = logprobs
        .positions
        .iter()
        .zip(&prompt_token_ids[scored_from..])
        .map(|(position, &token_id)| {
            let decoded = decode_position_logprobs(tokenizer, &mut *decoder, position)?;
            decoder.push_token(token_id)?;
            Ok::<_, Error>(decoded)
        })
        .try_collect()?;

    Ok(DecodedPromptLogprobs {
        first_token_id,
        first_token,
        detokenized: tokenizer.is_some(),
        scored_positions,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tempfile::tempdir;
    use vllm_llm::{Logprobs, PositionLogprobs, TokenLogprob};
    use vllm_tokenizer::{HuggingFaceTokenizer, test_utils::TestTokenizer};

    use super::*;

    #[test]
    fn position_previews_every_candidate_without_pushing() {
        let tokenizer = TestTokenizer::new();
        let mut decoder = tokenizer.create_decode_stream(&[], false, 0);
        let position = PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id: b'a' as u32,
                    logprob: -0.1,
                    rank: 3,
                },
                TokenLogprob {
                    token_id: b'b' as u32,
                    logprob: -0.2,
                    rank: 1,
                },
            ],
        };

        assert_eq!(
            decode_position_logprobs(Some(&tokenizer), &mut *decoder, &position).unwrap(),
            DecodedPositionLogprobs {
                entries: vec![
                    DecodedTokenLogprob::from_text(b'a' as u32, "a", -0.1, 3),
                    DecodedTokenLogprob::from_text(b'b' as u32, "b", -0.2, 1),
                ],
            }
        );
        assert_eq!(decoder.output(), "");
    }

    /// Candidates carry their own raw bytes where the backend has them,
    /// whatever their string on the history; otherwise the UTF-8 of the string.
    #[test]
    fn logprob_candidates_carry_raw_token_bytes() {
        // 你 = E4 BD A0, one byte per token; 300 is the character U+FFFD.
        let tokenizer = TestTokenizer::new().with_regular_token("\u{FFFD}", 300);
        let position = PositionLogprobs {
            entries: [0xbd, 300, u32::from(b'a')]
                .into_iter()
                .map(|token_id| TokenLogprob {
                    token_id,
                    logprob: -0.1,
                    rank: 1,
                })
                .collect(),
        };
        let decoded = |tokenizer: Option<&TestTokenizer>| {
            let mut decoder: Box<dyn IncrementalDecoder> = match tokenizer {
                Some(tokenizer) => tokenizer.create_decode_stream(&[0xe4], false, 0),
                None => Box::new(TokenOnlyDecoder),
            };
            let decoded = decode_position_logprobs(tokenizer, &mut *decoder, &position).unwrap();
            decoded
                .entries
                .iter()
                .map(|entry| format!("{:?} {:x?}", entry.token(), entry.bytes()))
                .join("\n")
        };

        expect_test::expect![[r#"
            "" [bd]
            "" [ef, bf, bd]
            "�a" [61]"#]]
        .assert_eq(&decoded(Some(&tokenizer)));
        expect_test::expect![[r#"
            "" []
            "" []
            "" []"#]]
        .assert_eq(&decoded(None));
    }

    fn metaspace_tokenizer(sequenced: bool) -> HuggingFaceTokenizer {
        let metaspace = json!({
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": "always",
            "split": true
        });
        let pre_tokenizer = if sequenced {
            json!({
                "type": "Sequence",
                "pretokenizers": [metaspace]
            })
        } else {
            metaspace
        };
        let config = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": pre_tokenizer,
            "post_processor": null,
            "decoder": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "always",
                "split": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {"<unk>": 0, "▁the": 1, "the": 2, "▁": 3, "▁▁": 4},
                "merges": []
            }
        });
        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&config).expect("serialize tokenizer"),
        )
        .expect("write tokenizer");
        HuggingFaceTokenizer::new(&path).expect("load metaspace tokenizer")
    }

    /// Candidates get leading spaces from the history they are previewed on,
    /// for generated and prompt positions alike.
    #[test]
    fn logprob_tokens_preserve_metaspace_leading_spaces() {
        let position = PositionLogprobs {
            entries: (1..=4)
                .map(|token_id| TokenLogprob {
                    token_id,
                    logprob: -0.1,
                    rank: token_id,
                })
                .collect(),
        };
        let tokens = |position: &DecodedPositionLogprobs| {
            position
                .entries
                .iter()
                .map(|entry| entry.token().to_owned())
                .collect::<Vec<_>>()
        };

        for sequenced in [false, true] {
            let tokenizer = metaspace_tokenizer(sequenced);
            assert_eq!(tokenizer.decode(&[1], false).unwrap(), "the");
            assert_eq!(tokenizer.decode(&[2], false).unwrap(), "the");
            assert_eq!(tokenizer.decode(&[3], false).unwrap(), "");

            let mut decoder = tokenizer.create_decode_stream(&[1], false, 0);
            let sample =
                decode_position_logprobs(Some(&tokenizer), &mut *decoder, &position).unwrap();
            let prompt = decode_prompt_logprobs(
                Some(&tokenizer),
                &[1, 1],
                &Logprobs {
                    positions: vec![position.clone()],
                },
            )
            .unwrap();
            for decoded in [&sample, &prompt.scored_positions[0]] {
                assert_eq!(
                    tokens(decoded),
                    [" the", "the", " ", "  "],
                    "sequenced={sequenced}"
                );
                // Metaspace has no per-token bytes: they are the token string's.
                assert!(
                    decoded.entries.iter().all(|entry| entry.bytes() == entry.token().as_bytes())
                );
            }
        }
    }

    /// A prompt character split across tokens belongs to the token that
    /// completes it, as in generated output, also when it starts the prompt and
    /// when the rows before `prompt_logprob_start` are not scored.
    #[test]
    fn prompt_logprob_tokens_carry_the_text_they_release() {
        let tokenizer = TestTokenizer::new();
        // 你 = E4 BD A0, one byte per token.
        let prompt = [0xe4, 0xbd, 0xa0, b'!' as u32];
        let mut results = Vec::new();
        for prompt_logprob_start in [0, 1] {
            let logprobs = Logprobs {
                positions: prompt[1 + prompt_logprob_start..]
                    .iter()
                    .map(|&token_id| PositionLogprobs {
                        entries: vec![TokenLogprob {
                            token_id,
                            logprob: -0.1,
                            rank: 1,
                        }],
                    })
                    .collect(),
            };

            let decoded = decode_prompt_logprobs(Some(&tokenizer), &prompt, &logprobs).unwrap();
            let scored = decoded
                .scored_positions
                .iter()
                .map(|position| position.entries[0].token().to_owned())
                .collect::<Vec<_>>();
            results.push((decoded.first_token, scored));
        }
        expect_test::expect![[r#"[("", ["", "你", "!"]), ("", ["你", "!"])]"#]]
            .assert_eq(&format!("{results:?}"));
    }

    #[test]
    fn decode_prompt_logprobs_keeps_first_metaspace_token_undecorated() {
        let tokenizer = metaspace_tokenizer(false);
        let logprobs = Logprobs {
            positions: vec![PositionLogprobs {
                entries: vec![TokenLogprob {
                    token_id: 1,
                    logprob: -0.1,
                    rank: 1,
                }],
            }],
        };

        let decoded = decode_prompt_logprobs(Some(&tokenizer), &[1, 1], &logprobs).unwrap();
        assert_eq!(decoded.first_token, "the");
        assert_eq!(decoded.scored_positions[0].entries[0].token(), " the");
    }

    #[test]
    fn decode_prompt_logprobs_separates_first_prompt_token() {
        let tokenizer = TestTokenizer::new();
        let logprobs = Logprobs {
            positions: vec![PositionLogprobs {
                entries: vec![TokenLogprob {
                    token_id: b'x' as u32,
                    logprob: -0.4,
                    rank: 1,
                }],
            }],
        };

        assert_eq!(
            decode_prompt_logprobs(Some(&tokenizer), &[b'p' as u32, b'x' as u32], &logprobs)
                .unwrap(),
            DecodedPromptLogprobs {
                first_token_id: b'p' as u32,
                first_token: "p".to_string(),
                detokenized: true,
                scored_positions: vec![DecodedPositionLogprobs {
                    entries: vec![DecodedTokenLogprob::from_text(b'x' as u32, "x", -0.4, 1)],
                }],
            }
        );
    }
}
