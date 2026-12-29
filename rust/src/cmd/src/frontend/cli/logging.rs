// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use clap::Args;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use vllm_tracing::{LogConfig, LogFormatter, LogLevel};

use super::parse_json;

/// Logging of the `vllm-rs` process, and of the Python engine it manages.
///
/// Process-level flags, not frontend arguments: `vllm-rs frontend` takes them
/// on the command line, outside `--args-json`, so they apply before the
/// frontend arguments are read.
#[derive(Clone, Debug, PartialEq, Eq, Args)]
pub struct LoggingArgs {
    /// Log level of the Rust frontend and the managed Python engine, one of
    /// Python's level names (CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET; any
    /// case). Overrides `--logging-config.log_level` and `VLLM_LOGGING_LEVEL`.
    #[arg(long)]
    pub log_level: Option<LogLevel>,

    /// vLLM logging configuration as a JSON object. The Rust frontend's own
    /// logs honor `log_level` and `formatter` (`text` or `json`); the
    /// remaining fields apply to Python logging only. The Python supervisor
    /// sends the resolved `log_level` and `formatter`.
    #[arg(long, value_parser = parse_json::<LoggingConfig>, value_name = "JSON")]
    pub logging_config: Option<LoggingConfig>,

    /// The defaults that the arguments above override.
    #[command(flatten)]
    pub base: LogConfig,
}

impl LoggingArgs {
    /// The logging of the Rust frontend itself.
    pub fn log_config(&self) -> LogConfig {
        let formatter = self.logging_config.as_ref().and_then(|config| config.formatter);
        LogConfig {
            level: self.effective_log_level(),
            formatter: formatter.unwrap_or(self.base.formatter),
            ..self.base.clone()
        }
    }

    /// The level of the Rust frontend's own logs, with Python's precedence:
    /// `--log-level`, then `--logging-config.log_level`, then
    /// `VLLM_LOGGING_LEVEL`, then `INFO`. `RUST_LOG` still refines it per
    /// target (`vllm_tracing`).
    fn effective_log_level(&self) -> LogLevel {
        self.log_level
            .or_else(|| self.logging_config.as_ref()?.log_level)
            .unwrap_or(self.base.level)
    }

    /// Return the logging config as JSON for managed Python engine forwarding,
    /// with the level resolved as for this frontend, or `None` when no logging
    /// argument is given and the engine reads the env vars itself.
    pub fn logging_config_json(&self) -> Option<String> {
        if self.log_level.is_none() && self.logging_config.is_none() {
            return None;
        }
        let config = LoggingConfig {
            log_level: Some(self.effective_log_level()),
            ..self.logging_config.clone().unwrap_or_default()
        };
        Some(serde_json::to_string(&config).expect("logging config serialization should not fail"))
    }
}

/// Python's `LoggingConfig`, from `--logging-config` and its dotted forms
/// (`--logging-config.log_level DEBUG`).
///
/// The Rust frontend's own logs honor `log_level` and `formatter`. The other
/// fields configure Python logging only: they are kept as given and forwarded
/// to the managed engine, which validates them.
#[serde_with::skip_serializing_none]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct LoggingConfig {
    #[serde(default)]
    pub log_level: Option<LogLevel>,
    #[serde(default)]
    pub formatter: Option<LogFormatter>,
    #[serde(flatten)]
    pub python_only: Map<String, Value>,
}
