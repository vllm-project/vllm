// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::DecodedText;

use super::qwen_coder::{Qwen3CoderToolParser, QwenCoderConfig};
use super::{Result, ToolParser, ToolParserContext, ToolParserOutput};

pub(crate) const ZAYA_TOOL_CALL_START: &str = "<zyphra_tool_call>";

const ZAYA_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "ZAYA1",
    tool_call_start: ZAYA_TOOL_CALL_START,
    first_tool_call_framing: "\n\n",
    next_tool_call_framing: "\n",
    tool_call_end: "</zyphra_tool_call>",
    consume_trailing_framing: true,
    trim_parameter_newlines: true,
    // xgrammar has no ZAYA1 model, as in Python `ZayaEngineToolParser`.
    structural_tag_builder: None,
};

/// Tool parser for ZAYA1, which wraps Qwen3-Coder XML tool calls in
/// `<zyphra_tool_call>` / `</zyphra_tool_call>`.
///
/// ```text
/// <zyphra_tool_call>
/// <function=get_weather>
/// <parameter=city>
/// Paris
/// </parameter>
/// </function>
/// </zyphra_tool_call>
/// ```
///
/// This mirrors Python `ZayaParser(Qwen3Parser)` in `vllm/parser/zaya.py`.
pub struct ZayaToolParser {
    inner: Qwen3CoderToolParser,
}

impl ZayaToolParser {
    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self {
            inner: Qwen3CoderToolParser::with_config(
                ctx.tools,
                ZAYA_CONFIG,
                ctx.tokenizer.as_ref(),
            ),
        }))
    }
}

impl ToolParser for ZayaToolParser {
    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.inner.parse_into(chunk, output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        self.inner.finish()
    }

    fn reset(&mut self) -> String {
        self.inner.reset()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{Value, json};
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::ZayaToolParser;
    use crate::tool::test_utils::{
        collect_attributed_stream, decode_ids, split_by_chars, test_tools,
    };
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace_with;
    use crate::tool::{ToolParser, ToolParserContext, ToolParserOutput};

    /// The ZAYA1 tokenizer has the tool-call wrappers as non-special added tokens.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token("<zyphra_tool_call>", 256)
            .with_regular_token("</zyphra_tool_call>", 257)
    }

    fn call(name: &str, params: &str) -> String {
        format!("<zyphra_tool_call>\n<function={name}>\n{params}</function>\n</zyphra_tool_call>\n")
    }

    #[test]
    fn tool_framing_preserves_body_whitespace_across_chunk_boundaries() {
        assert_tool_framing_preserves_body_whitespace_with(
            ZayaToolParser::create,
            tokenizer(),
            "\n\n",
            "<zyphra_tool_call>\n<function=get_weather>\n</function>\n</zyphra_tool_call>",
        );
    }

    /// Parallel calls as the chat template renders them, streamed at every
    /// chunk size.
    #[test]
    fn template_calls_stream_like_complete_output() {
        let input = format!(
            "Checking.\n\n{}{}",
            call(
                "get_weather",
                "<parameter=location>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
            ),
            call(
                "add",
                "<parameter=x>\n1\n</parameter>\n<parameter=y>\n2\n</parameter>\n"
            ),
        );
        let tokenizer = tokenizer();
        let collect = |chunks: &[&str]| {
            let mut parser = ZayaToolParser::create(ToolParserContext {
                tools: &test_tools(),
                tokenizer: Arc::new(tokenizer.clone()),
            });
            collect_attributed_stream(parser.as_mut().unwrap().as_mut(), &tokenizer, chunks)
        };

        let expected = collect(&[&input]);
        assert_eq!(expected.normal_text(), "Checking.");
        let calls: Vec<_> = expected
            .calls()
            .iter()
            .map(|call| {
                let arguments: Value = serde_json::from_str(&call.arguments).unwrap();
                (call.name.clone().unwrap(), arguments)
            })
            .collect();
        assert_eq!(
            calls,
            [
                (
                    "get_weather".into(),
                    json!({"location": "Paris", "days": 3})
                ),
                ("add".into(), json!({"x": 1, "y": 2})),
            ]
        );
        for size in 1..=input.chars().count() {
            assert_eq!(
                collect(&split_by_chars(&input, size)),
                expected,
                "size {size}"
            );
        }
    }

    /// Only the dedicated wrapper token opens a call: the Qwen3 wrapper and the
    /// ZAYA1 wrapper spelled with ordinary tokens stay text.
    #[test]
    fn other_wrappers_stay_text() {
        let tokenizer = tokenizer();
        let qwen = "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>";
        let zaya = call("get_weather", "");
        for decoded in [
            decode_ids(&tokenizer, &tokenizer.encode(qwen, false).unwrap()),
            decode_ids(&tokenizer, &tokenizer.encode_ordinary(&zaya).unwrap()),
        ] {
            let text = decoded.text.clone();
            let mut parser = ZayaToolParser::create(ToolParserContext {
                tools: &test_tools(),
                tokenizer: Arc::new(tokenizer.clone()),
            })
            .unwrap();
            let mut output = ToolParserOutput::default();
            parser.parse_into(decoded, &mut output).unwrap();
            output.append(parser.finish().unwrap());
            assert_eq!(output.normal_text(), text);
            assert!(output.calls().is_empty());
        }
    }
}
