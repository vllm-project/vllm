// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::U64Counter;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolParserRequestType {
    ChatCompletions,
    Responses,
    #[default]
    Other,
}

impl ToolParserRequestType {
    const ALL: [Self; 3] = [Self::ChatCompletions, Self::Responses, Self::Other];

    fn as_str(self) -> &'static str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::Responses => "responses",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct ToolParserLabels {
    pub model_name: String,
    pub mode: &'static str,
    pub outcome: &'static str,
    pub request_type: &'static str,
}

pub struct ParserMetrics {
    pub tool_call_parser_invocations: Family<ToolParserLabels, U64Counter>,
}

impl ParserMetrics {
    pub(crate) fn register(registry: &mut Registry) -> Self {
        let tool_call_parser_invocations = Family::default();
        registry.register(
            "vllm:tool_call_parser_invocations",
            "Total number of ToolParser invocations. Non-streaming increments once per choice; \
             streaming increments once per delta",
            tool_call_parser_invocations.clone(),
        );

        Self {
            tool_call_parser_invocations,
        }
    }

    pub fn resolve(&self, model_name: &str) -> ToolParserHandles {
        let counters = |streaming: bool, request_type: ToolParserRequestType| {
            let counter = |outcome| {
                self.tool_call_parser_invocations.get_or_create_owned(&ToolParserLabels {
                    model_name: model_name.to_owned(),
                    mode: if streaming {
                        "streaming"
                    } else {
                        "non_streaming"
                    },
                    outcome,
                    request_type: request_type.as_str(),
                })
            };
            ToolParserCounters {
                streaming,
                tool_call: counter("tool_call"),
                no_tool_call: counter("no_tool_call"),
            }
        };
        ToolParserHandles {
            counters: [false, true].map(|streaming| {
                ToolParserRequestType::ALL.map(|request_type| counters(streaming, request_type))
            }),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolParserHandles {
    counters: [[ToolParserCounters; 3]; 2],
}

impl ToolParserHandles {
    pub fn counters(
        &self,
        streaming: bool,
        request_type: ToolParserRequestType,
    ) -> ToolParserCounters {
        self.counters[usize::from(streaming)][request_type as usize].clone()
    }
}

#[derive(Clone, Debug)]
pub struct ToolParserCounters {
    streaming: bool,
    tool_call: U64Counter,
    no_tool_call: U64Counter,
}

impl ToolParserCounters {
    pub fn streaming(&self) -> bool {
        self.streaming
    }

    pub fn record(&self, tool_called: bool, invocations: u64) {
        let counter = if tool_called {
            &self.tool_call
        } else {
            &self.no_tool_call
        };
        counter.inc_by(invocations);
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use prometheus_client::encoding::text::encode;
    use prometheus_client::registry::Registry;

    use super::{ParserMetrics, ToolParserRequestType};

    #[test]
    fn tool_call_parser_invocations_match_python_exposition() {
        let mut registry = Registry::default();
        let metrics = ParserMetrics::register(&mut registry);
        let counters = metrics
            .resolve("served-model")
            .counters(true, ToolParserRequestType::ChatCompletions);
        counters.record(true, 1);
        counters.record(false, 2);

        let mut rendered = String::new();
        encode(&mut rendered, &registry).unwrap();
        let mut lines = rendered.lines().collect::<Vec<_>>();
        lines.sort_unstable();
        expect![[r##"
            # EOF
            # HELP vllm:tool_call_parser_invocations Total number of ToolParser invocations. Non-streaming increments once per choice; streaming increments once per delta.
            # TYPE vllm:tool_call_parser_invocations counter
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="no_tool_call",request_type="chat_completions"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="no_tool_call",request_type="other"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="no_tool_call",request_type="responses"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="tool_call",request_type="chat_completions"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="tool_call",request_type="other"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="non_streaming",outcome="tool_call",request_type="responses"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="no_tool_call",request_type="chat_completions"} 2
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="no_tool_call",request_type="other"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="no_tool_call",request_type="responses"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="tool_call",request_type="chat_completions"} 1
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="tool_call",request_type="other"} 0
            vllm:tool_call_parser_invocations_total{model_name="served-model",mode="streaming",outcome="tool_call",request_type="responses"} 0"##]].assert_eq(&lines.join("\n"));
    }
}
