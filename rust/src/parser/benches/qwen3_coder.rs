// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;
use std::time::Duration;

use criterion::{BatchSize, Criterion, Throughput, black_box, criterion_group, criterion_main};
use tool_parser::parsers::QwenCoderParser as ExternalQwenCoderParser;
use vllm_parser::tool::test_utils::{split_by_chars, test_tools};
use vllm_parser::tool::{Qwen3CoderToolParser, Tool, ToolParser, ToolParserContext};
use vllm_tokenizer::test_utils::TestTokenizer;

mod utils;
use utils::{attributed_chunks, feed_attributed_parser, feed_external_parser, openai_tools};

const CHUNK_CHARS: usize = 7;
const LONG_NORMAL_TEXT_REPEATS: usize = 2048;
const LONG_TOOL_BODY_REPEATS: usize = 8192;

fn mixed_fixture() -> String {
    concat!(
        "I will check two cities before answering.\n",
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=location>Hangzhou</parameter>\n",
        "<parameter=date>2026-04-29</parameter>\n",
        "<parameter=unit>celsius</parameter>\n",
        "<parameter=days>3</parameter>\n",
        "</function>\n",
        "</tool_call>\n",
        "<tool_call>\n",
        "<function=get_weather>\n",
        "<parameter=location>San Francisco</parameter>\n",
        "<parameter=date>2026-04-29</parameter>\n",
        "<parameter=unit>fahrenheit</parameter>\n",
        "<parameter=days>2</parameter>\n",
        "</function>\n",
        "</tool_call>",
    )
    .to_string()
}

fn long_normal_text_fixture() -> String {
    let line = "This is ordinary assistant text with no Qwen Coder tool markers at all.\n";
    line.repeat(LONG_NORMAL_TEXT_REPEATS)
}

fn long_tool_call_fixture() -> String {
    let location = "x".repeat(LONG_TOOL_BODY_REPEATS);
    format!(
        "<tool_call>\n\
         <function=get_weather>\n\
         <parameter=location>{location}</parameter>\n\
         </function>\n\
         </tool_call>"
    )
}

/// The Qwen3 tokenizers have the tool-call wrappers as added tokens, so the
/// parser guards them.
fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<tool_call>", 256)
        .with_regular_token("</tool_call>", 257)
}

fn native_parser(tools: &[Tool], tokenizer: &TestTokenizer) -> Box<dyn ToolParser> {
    Qwen3CoderToolParser::create(ToolParserContext {
        tools,
        tokenizer: Arc::new(tokenizer.clone()),
    })
    .expect("Qwen Coder parser should initialize")
}

fn run_stream_group(
    c: &mut Criterion,
    name: &str,
    tools: &[Tool],
    text: &str,
    chunk_chars: usize,
    expected_normal_text: &str,
    expected_native_calls_len: usize,
) {
    let chunks = split_by_chars(text, chunk_chars);
    let openai_tools = openai_tools(tools);
    let tokenizer = tokenizer();
    let attributed = attributed_chunks(&tokenizer, text, chunk_chars);

    // Check the fixture once, outside the measurement: a marker lost to
    // missing attribution would silently turn every call into text.
    let result = feed_attributed_parser(&mut *native_parser(tools, &tokenizer), attributed.clone());
    assert_eq!(result.0, expected_normal_text, "{name}");
    assert_eq!(result.1, expected_native_calls_len, "{name}");

    let mut group = c.benchmark_group(name);
    group.sample_size(50);
    group.warm_up_time(Duration::from_millis(300));
    group.measurement_time(Duration::from_secs(2));
    group.throughput(Throughput::Bytes(text.len() as u64));

    group.bench_function("native_reuse_parser", |b| {
        let mut parser = native_parser(tools, &tokenizer);
        b.iter_batched(
            || attributed.clone(),
            |chunks| black_box(feed_attributed_parser(&mut *parser, black_box(chunks))),
            BatchSize::SmallInput,
        )
    });

    group.bench_function("native_create_parser", |b| {
        b.iter_batched(
            || (native_parser(tools, &tokenizer), attributed.clone()),
            |(mut parser, chunks)| {
                black_box(feed_attributed_parser(&mut *parser, black_box(chunks)))
            },
            BatchSize::SmallInput,
        )
    });

    group.bench_function("external_reuse_parser", |b| {
        let mut parser = ExternalQwenCoderParser::new();
        b.iter(|| {
            let result = feed_external_parser(&mut parser, &openai_tools, black_box(&chunks));
            debug_assert_eq!(result.0, expected_normal_text);
            black_box(result);
        })
    });

    group.bench_function("external_create_parser", |b| {
        b.iter_batched(
            ExternalQwenCoderParser::new,
            |mut parser| {
                let result = feed_external_parser(&mut parser, &openai_tools, black_box(&chunks));
                debug_assert_eq!(result.0, expected_normal_text);
                black_box(result);
            },
            BatchSize::SmallInput,
        )
    });

    group.finish();
}

fn bench_qwen3_coder(c: &mut Criterion) {
    let tools = test_tools();
    let mixed_text = mixed_fixture();
    let long_normal_text = long_normal_text_fixture();
    let long_tool_call = long_tool_call_fixture();

    run_stream_group(
        c,
        "qwen3_coder/mixed_text_tool_call",
        &tools,
        &mixed_text,
        CHUNK_CHARS,
        "I will check two cities before answering.\n",
        2,
    );

    run_stream_group(
        c,
        "qwen3_coder/long_normal_text",
        &tools,
        &long_normal_text,
        CHUNK_CHARS,
        &long_normal_text,
        0,
    );

    run_stream_group(
        c,
        "qwen3_coder/long_tool_call_body",
        &tools,
        &long_tool_call,
        CHUNK_CHARS,
        "",
        1,
    );
}

criterion_group!(benches, bench_qwen3_coder);
criterion_main!(benches);
