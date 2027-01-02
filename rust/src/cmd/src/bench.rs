// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The benchmark commands of `vllm-rs`.

use anyhow::Result;
use clap::Subcommand;
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

use crate::process::execute;

/// Supported benchmark commands.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Benchmark online serving throughput.
    Serve(vllm_bench::BenchServeArgs),
}

impl BenchCommand {
    /// Run the benchmark as this process's command: set up its logging and
    /// open-file limit, then run it on a new runtime.
    pub fn run(self) -> Result<()> {
        match self {
            Self::Serve(args) => {
                vllm_tracing::init_tracing(
                    "Bench",
                    LogLevel::from_env(),
                    LogFormatter::Text,
                    LogStream::from_env(),
                );
                vllm_bench::prepare_process();
                execute(vllm_bench::run(args))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command::{Cli, Command};

    #[test]
    fn bench_serve_args_parse_without_managed_engine_repartition() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--backend",
            "openai-chat",
            "--request-rate",
            "inf",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(args.backend, vllm_bench::BackendKind::OpenaiChat);
        assert!(args.request_rate.is_infinite());
    }

    #[test]
    fn bench_serve_expands_dotted_json_flags_with_types_and_nesting() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--backend",
            "openai",
            "--extra-body.top_k",
            "5",
            "--extra-body.temperature=0.5",
            "--extra-body.chat_template_kwargs.enable_thinking",
            "false",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            args.parse_extra_body().unwrap(),
            Some(serde_json::json!({
                "top_k": 5,
                "temperature": 0.5,
                "chat_template_kwargs": {"enable_thinking": false},
            }))
        );
    }

    #[test]
    fn bench_serve_expands_dotted_list_append_syntax() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--extra-body.stop+",
            "a,b",
            "--extra-body.stop+=c",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            args.parse_extra_body().unwrap(),
            Some(serde_json::json!({"stop": ["a", "b", "c"]}))
        );

        // Appending to a missing key with an unrelated field present, null, or an existing array.
        for (raw, expected) in [
            (
                r#"{"top_k": 5}"#,
                serde_json::json!({"top_k": 5, "stop": ["a", "b"]}),
            ),
            (r#"{"stop": null}"#, serde_json::json!({"stop": ["a", "b"]})),
            (
                r#"{"stop": ["x"]}"#,
                serde_json::json!({"stop": ["x", "a", "b"]}),
            ),
        ] {
            let cli = Cli::try_parse_from([
                "vllm-rs",
                "bench",
                "serve",
                "--extra-body",
                raw,
                "--extra-body.stop+",
                "a,b",
            ])
            .unwrap();
            let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
                panic!("expected bench serve args");
            };
            assert_eq!(args.parse_extra_body().unwrap(), Some(expected), "{raw}");
        }
    }

    #[test]
    fn bench_serve_rejects_dotted_list_append_on_non_array_fields() {
        for (raw, flag, expected_msg) in [
            (
                r#"{"stop": "not-an-array"}"#,
                "--extra-body.stop+",
                "cannot append to non-array JSON field 'stop' in --extra-body (found string)",
            ),
            (
                r#"{"stop": 42}"#,
                "--extra-body.stop+=a,b",
                "cannot append to non-array JSON field 'stop' in --extra-body (found number)",
            ),
            (
                r#"{"stop": true}"#,
                "--extra-body.stop+",
                "cannot append to non-array JSON field 'stop' in --extra-body (found boolean)",
            ),
            (
                r#"{"stop": {"k": "v"}}"#,
                "--extra-body.stop+",
                "cannot append to non-array JSON field 'stop' in --extra-body (found object)",
            ),
            (
                r#"{"nested": {"stop": "x"}}"#,
                "--extra-body.nested.stop+",
                "cannot append to non-array JSON field 'nested.stop' in --extra-body (found string)",
            ),
            (
                r#"{"nested": "scalar"}"#,
                "--extra-body.nested.stop+",
                "cannot append to non-array JSON field 'nested.stop' in --extra-body: 'nested' is not an object (found string)",
            ),
            (
                r#"{"nested": ["x"]}"#,
                "--extra-body.nested.stop+",
                "cannot append to non-array JSON field 'nested.stop' in --extra-body: 'nested' is not an object (found array)",
            ),
            (
                r#"{"a": {"b": 42}}"#,
                "--extra-body.a.b.stop+",
                "cannot append to non-array JSON field 'a.b.stop' in --extra-body: 'a.b' is not an object (found number)",
            ),
        ] {
            let args = if flag.contains('=') {
                vec!["vllm-rs", "bench", "serve", "--extra-body", raw, flag]
            } else {
                vec![
                    "vllm-rs",
                    "bench",
                    "serve",
                    "--extra-body",
                    raw,
                    flag,
                    "a,b",
                ]
            };
            let err = Cli::try_parse_from(args).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue, "{raw}");
            assert!(
                err.to_string().contains(expected_msg),
                "expected {expected_msg:?} in {err}"
            );
        }
    }

    #[test]
    fn bench_serve_merges_raw_json_and_dotted_flags_left_to_right() {
        let cli_dotted_last = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--extra-body",
            r#"{"top_p": 0.9, "top_k": 1}"#,
            "--extra-body.top_k",
            "5",
        ])
        .unwrap();
        let Command::Bench(BenchCommand::Serve(args)) = cli_dotted_last.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            args.parse_extra_body().unwrap(),
            Some(serde_json::json!({"top_p": 0.9, "top_k": 5}))
        );

        let cli_raw_last = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--extra-body.top_k",
            "5",
            "--extra-body",
            r#"{"top_p": 0.9, "top_k": 1}"#,
        ])
        .unwrap();
        let Command::Bench(BenchCommand::Serve(args)) = cli_raw_last.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            args.parse_extra_body().unwrap(),
            Some(serde_json::json!({"top_p": 0.9, "top_k": 1}))
        );
    }

    #[test]
    fn bench_serve_normalizes_underscores_in_dotted_flag_name_only() {
        let cli =
            Cli::try_parse_from(["vllm-rs", "bench", "serve", "--extra_body.top_k", "5"]).unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            args.parse_extra_body().unwrap(),
            Some(serde_json::json!({"top_k": 5}))
        );
    }

    #[test]
    fn bench_serve_expands_other_json_flags() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--random-range-ratio.input",
            "0.3",
            "--random-range-ratio.output",
            "0.5",
            "--random-mm-limit-mm-per-prompt.image",
            "3",
            "--random-mm-limit-mm-per-prompt.video",
            "0",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args.random_range_ratio).unwrap(),
            serde_json::json!({"input": 0.3, "output": 0.5})
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&args.random_mm_limit_mm_per_prompt).unwrap(),
            serde_json::json!({"image": 3, "video": 0})
        );
    }

    #[test]
    fn bench_serve_does_not_misinterpret_dots_in_values() {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--temperature=0.5",
            "--base-url=http://127.0.0.1:8000",
            "--result-filename=out.json",
        ])
        .unwrap();

        let Command::Bench(BenchCommand::Serve(args)) = cli.command else {
            panic!("expected bench serve args");
        };
        assert_eq!(args.temperature, Some(0.5));
        assert_eq!(args.base_url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(args.result_filename.as_deref(), Some("out.json"));
    }

    #[test]
    fn bench_serve_dotted_json_error_cases_and_scope_isolation() {
        let non_json =
            Cli::try_parse_from(["vllm-rs", "bench", "serve", "--host.foo", "5"]).unwrap_err();
        assert_eq!(non_json.kind(), clap::error::ErrorKind::UnknownArgument);

        let missing_val =
            Cli::try_parse_from(["vllm-rs", "bench", "serve", "--extra-body.top_k"]).unwrap_err();
        assert_eq!(missing_val.kind(), clap::error::ErrorKind::InvalidValue);

        let non_object_merge = Cli::try_parse_from([
            "vllm-rs",
            "bench",
            "serve",
            "--random-range-ratio",
            "0.5",
            "--random-range-ratio.input",
            "0.3",
        ])
        .unwrap_err();
        assert_eq!(
            non_object_merge.kind(),
            clap::error::ErrorKind::InvalidValue
        );

        // Other subcommands are untouched by the bench serve dotted-JSON middleware.
        let render_err = Cli::try_parse_from([
            "vllm-rs",
            "render",
            "--default-chat-template-kwargs.foo",
            "1",
        ])
        .unwrap_err();
        assert_eq!(render_err.kind(), clap::error::ErrorKind::UnknownArgument);
    }
}
