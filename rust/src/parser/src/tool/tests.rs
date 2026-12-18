// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::{
    Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserEvent, ToolParserOutput,
};
use crate::tool::ToolParserTestExt as _;

struct DefaultParser;

impl ToolParser for DefaultParser {
    fn parse_into(&mut self, _chunk: DecodedText, _output: &mut ToolParserOutput) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        Ok(ToolParserOutput::default())
    }

    fn reset(&mut self) -> DecodedText {
        DecodedText::default()
    }
}

#[test]
fn tool_parser_does_not_preserve_special_tokens_by_default() {
    let parser = DefaultParser;

    assert!(!parser.preserve_special_tokens());
}

#[test]
fn tool_parser_output_coalesces_adjacent_text_events() {
    let mut output = ToolParserOutput::default();
    output.push_text(DecodedText::unattributed("hello"));
    output.push_text(DecodedText::unattributed(" "));
    output.push_text(DecodedText::unattributed("world"));
    output.push_call(ToolCallDelta {
        tool_index: 0,
        name: Some("lookup".to_string()),
        arguments: "{}".to_string(),
    });
    output.push_text(DecodedText::unattributed("!"));

    assert_eq!(
        output.events,
        vec![
            ToolParserEvent::Text(DecodedText::unattributed("hello world")),
            ToolParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: Some("lookup".to_string()),
                arguments: "{}".to_string(),
            }),
            ToolParserEvent::Text(DecodedText::unattributed("!")),
        ]
    );
}

#[test]
fn tool_parser_output_append_coalesces_adjacent_text_events() {
    let mut output = ToolParserOutput::default();
    output.push_text(DecodedText::unattributed("hello"));

    let mut other = ToolParserOutput::default();
    other.push_text(DecodedText::unattributed(" "));
    other.push_text(DecodedText::unattributed("world"));
    output.append(other);

    let mut after_call = ToolParserOutput::default();
    after_call.push_call(ToolCallDelta {
        tool_index: 0,
        name: Some("lookup".to_string()),
        arguments: "{}".to_string(),
    });
    after_call.push_text(DecodedText::unattributed("!"));
    output.append(after_call);

    assert_eq!(
        output.events,
        vec![
            ToolParserEvent::Text(DecodedText::unattributed("hello world")),
            ToolParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: Some("lookup".to_string()),
                arguments: "{}".to_string(),
            }),
            ToolParserEvent::Text(DecodedText::unattributed("!")),
        ]
    );
}

#[test]
fn default_parse_complete_delegates_through_parse_chunk_and_finish() {
    struct StreamingParser;

    impl ToolParser for StreamingParser {
        fn parse_into(&mut self, _chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
            output.push_text(DecodedText::unattributed("prefix "));
            for call in [
                ToolCallDelta {
                    tool_index: 0,
                    name: Some("weather".to_string()),
                    arguments: "{\"location\":".to_string(),
                },
                ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: "\"Paris\"".to_string(),
                },
                ToolCallDelta {
                    tool_index: 1,
                    name: Some("time".to_string()),
                    arguments: "{\"timezone\":".to_string(),
                },
            ] {
                output.push_call(call);
            }
            Ok(())
        }

        fn finish(&mut self) -> Result<ToolParserOutput> {
            let mut output = ToolParserOutput::default();
            output.push_text(DecodedText::unattributed("suffix"));
            output.push_call(ToolCallDelta {
                tool_index: 0,
                name: None,
                arguments: "}".to_string(),
            });
            output.push_call(ToolCallDelta {
                tool_index: 1,
                name: None,
                arguments: "\"UTC\"}".to_string(),
            });
            Ok(output)
        }

        fn reset(&mut self) -> DecodedText {
            DecodedText::default()
        }
    }

    let mut parser = StreamingParser;
    let output = parser.parse_complete("ignored").unwrap();
    assert_eq!(output.normal_text(), "prefix suffix");
    assert_eq!(
        output.calls().into_iter().cloned().collect::<Vec<_>>(),
        vec![
            ToolCallDelta {
                tool_index: 0,
                name: Some("weather".to_string()),
                arguments: "{\"location\":\"Paris\"}".to_string(),
            },
            ToolCallDelta {
                tool_index: 1,
                name: Some("time".to_string()),
                arguments: "{\"timezone\":\"UTC\"}".to_string(),
            },
        ]
    );
}

pub(super) fn assert_tool_framing_preserves_body_whitespace(
    create: impl Fn(ToolParserContext<'_>) -> Result<Box<dyn ToolParser>>,
    framing: &str,
    call: &str,
) {
    assert_tool_framing_preserves_body_whitespace_with(create, TestTokenizer::new(), framing, call);
}

/// [`assert_tool_framing_preserves_body_whitespace`] for a parser that resolves
/// marker tokens from `tokenizer`, fed attributed output.
pub(super) fn assert_tool_framing_preserves_body_whitespace_with(
    create: impl Fn(ToolParserContext<'_>) -> Result<Box<dyn ToolParser>>,
    tokenizer: TestTokenizer,
    framing: &str,
    call: &str,
) {
    use super::test_utils::{collect_attributed_stream, decode_ids, test_tools};

    let tokenizer: DynTokenizer = Arc::new(tokenizer);
    let collect_stream = |parser: &mut dyn ToolParser, chunks: &[&str]| {
        collect_attributed_stream(parser, tokenizer.as_ref(), chunks)
    };
    let decode =
        |text: &str| decode_ids(tokenizer.as_ref(), &tokenizer.encode(text, false).unwrap());
    let body = "  before\n";
    let wire = format!("{body}{framing}{call}");
    // The text keeps the attributions of the tokens that produced it.
    let body_text = decode(&wire).drain_prefix(body.len());
    for split in wire.char_indices().map(|(i, _)| i).chain(std::iter::once(wire.len())) {
        let mut parser = create(ToolParserContext {
            tools: &test_tools(),
            tokenizer: tokenizer.clone(),
        })
        .unwrap();
        let output = collect_stream(&mut *parser, &[&wire[..split], &wire[split..]]);
        assert_eq!(
            output.events.first(),
            Some(&ToolParserEvent::Text(body_text.clone())),
            "split {split}"
        );
        assert_eq!(output.calls().len(), 1, "split {split}");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }
    let plain = "  no tool\n\n<to";
    let mut parser = create(ToolParserContext {
        tools: &test_tools(),
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    // A held marker prefix is released with its attributions at the end.
    assert_eq!(
        collect_stream(&mut parser, &[plain]).events,
        [ToolParserEvent::Text(decode(plain))]
    );
}
