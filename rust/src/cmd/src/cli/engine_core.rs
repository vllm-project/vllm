// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Arguments that only a frontend driving engine-core can honor.

use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::time::Duration;

use clap::{ArgAction, Args};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DefaultOnNull, serde_as};
use vllm_engine_core_client::TransportMode;
use vllm_managed_engine::cli::parse_human_readable_int;
use vllm_server::{
    AdmissionLimits, CoordinatorMode, CustomHistogramBuckets, DEFAULT_LOG_STATS_INTERVAL,
    DefaultMmLoras, EngineCoreConfig, LoraModulePath,
};

use super::args_json::argument_name;
use super::{parse_int_flag, parse_json, parse_truthy_flag};

/// Arguments that configure the engine-core connection, or that only it can
/// serve.
///
/// [`Self::non_default_names`] compares the fields, so a value that means the
/// same as leaving the argument out must parse into its default.
#[serde_as]
#[derive(Clone, Debug, Args, PartialEq, Deserialize, Serialize)]
pub struct EngineCoreArgs {
    /// Maximum time to wait for each engine startup stage, model loading
    /// included. No limit when not set.
    #[arg(
        long = "engine-ready-timeout-secs",
        env = "VLLM_ENGINE_READY_TIMEOUT_S"
    )]
    #[serde(default)]
    pub engine_ready_timeout_secs: Option<u64>,
    /// The interval (or buffer size) for streaming in terms of token length.
    /// A smaller value (1) makes streaming smoother by sending each token
    /// immediately, while a larger value (e.g., 10) reduces host overhead and
    /// may increase throughput by batching multiple tokens before sending.
    #[arg(long, default_value_t = NonZeroU32::MIN)]
    #[serde(default = "default_stream_interval")]
    pub stream_interval: NonZeroU32,
    /// Maximum number of requests that can be in-flight (waiting or running)
    /// at the same time. A request with `n` samples counts as `n`. When the
    /// limit is reached, new requests are rejected with HTTP 503 so the
    /// client can retry on another instance.
    #[arg(long)]
    #[serde(default)]
    pub max_num_queued_reqs: Option<u64>,
    /// Maximum total prompt tokens of requests currently in the prefill phase.
    /// Once the backlog reaches it, new requests are rejected with HTTP 503.
    /// Accepts human-readable counts such as `32k`, like Python.
    #[arg(long, value_parser = parse_token_count)]
    #[serde(default)]
    pub max_num_queued_tokens: Option<u64>,

    /// LoRA adapters to load before serving, each as `name=path` or a JSON
    /// object: `{"name": "name", "path": "lora_path", "base_model_name": "id"}`.
    /// Requires `--enable-lora`; startup fails if any adapter cannot be loaded.
    #[arg(long, num_args = 1.., value_name = "MODULE")]
    #[serde(default)]
    pub lora_modules: Vec<LoraModulePath>,

    /// Default LoRA adapter per modality, as a JSON object mapping a modality
    /// to an adapter path or repo id (e.g. `{"audio": "org/speech-lora"}`).
    /// Each adapter is loaded at startup under its modality's name and serves
    /// chat requests that name no adapter but carry that modality. Requires
    /// `--enable-lora`.
    #[arg(long, value_parser = parse_json::<DefaultMmLoras>, value_name = "JSON", default_value = "{}")]
    #[serde(default)]
    pub default_mm_loras: DefaultMmLoras,

    /// Disable periodic logging of engine statistics (throughput, queue depth,
    /// cache usage). Engines also stop recording stats, so metrics derived from
    /// engine-reported scheduler stats and request lifecycle events are not
    /// exported.
    #[arg(long)]
    #[serde(default)]
    pub disable_log_stats: bool,

    /// Custom Prometheus histogram bucket boundaries, as a JSON mapping from
    /// bucket-family key to a list of strictly increasing, positive, finite
    /// upper bounds. When a family key is present, its list replaces the
    /// default buckets for every histogram in that family; families not listed
    /// keep their defaults. Known families: `request_latency`,
    /// `time_to_first_token`, `inter_token_latency`, `iteration_tokens`,
    /// `request_params_n`, `request_num_preemptions`, `request_tokens`,
    /// `kv_cache_residency`.
    #[arg(long, value_parser = parse_json::<CustomHistogramBuckets>, default_value = "{}", value_name = "JSON")]
    #[serde(default)]
    pub custom_histogram_buckets: CustomHistogramBuckets,

    /// Seconds between periodic engine statistics logs (default 10). Like
    /// Python, it is set only through `VLLM_LOG_STATS_INTERVAL`.
    #[arg(long, hide = true, env = "VLLM_LOG_STATS_INTERVAL", default_value_t)]
    #[serde_as(as = "DefaultOnNull")]
    #[serde(default)]
    pub log_stats_interval: LogStatsInterval,

    /// Keep external request IDs as engine-core request IDs instead of adding
    /// a random suffix. Like Python, it is set only through the deprecated
    /// `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION",
        action = ArgAction::Set,
        value_parser = parse_int_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub disable_request_id_randomization: bool,

    /// Register the development routes and default `--log-error-stack`. Like
    /// Python, it is set only through `VLLM_SERVER_DEV_MODE`, which must be an
    /// integer.
    #[arg(
        long,
        hide = true,
        env = "VLLM_SERVER_DEV_MODE",
        action = ArgAction::Set,
        value_parser = parse_int_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub server_dev_mode: bool,

    /// Register the routes that load and unload LoRA adapters at runtime. Like
    /// Python, it is set only through `VLLM_ALLOW_RUNTIME_LORA_UPDATING`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
        action = ArgAction::Set,
        value_parser = parse_truthy_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub allow_runtime_lora_updating: bool,

    /// Profiler configuration forwarded by the Python supervisor.
    ///
    /// When set with a non-null `profiler` type, the Rust frontend registers
    /// the `/start_profile` and `/stop_profile` routes and forwards calls to
    /// the engine via the `"profile"` utility RPC.
    #[arg(long, value_parser = parse_json::<ProfilerConfig>, value_name = "JSON", default_value = "{}")]
    #[serde_as(as = "DefaultOnNull")]
    #[serde(default)]
    pub profiler_config: ProfilerConfig,
}

impl EngineCoreArgs {
    /// The arguments set to other than their default, named as the user set
    /// them. An explicit default counts as not set. A field that Rust only
    /// forwards to the Python engine always counts as set, since its default is
    /// known to Python alone.
    pub fn non_default_names(&self) -> Vec<String> {
        let to_map = |args: &Self| match serde_json::to_value(args) {
            Ok(Value::Object(map)) => map,
            other => unreachable!("arguments serialize to a JSON object, got {other:?}"),
        };
        let defaults = Self::deserialize(Value::Object(Map::new()));
        let defaults = to_map(&defaults.expect("every argument has a default"));
        (to_map(self).iter())
            .filter(|&(key, value)| *value != defaults[key])
            .map(|(key, _)| argument_name(key))
            .collect()
    }

    /// Maximum time to wait for each engine startup stage, if set.
    pub fn ready_timeout(&self) -> Option<Duration> {
        self.engine_ready_timeout_secs.map(Duration::from_secs)
    }

    /// Interval between periodic engine statistics logs, or `None` to never
    /// log.
    pub fn log_stats_interval(&self) -> Option<Duration> {
        match self.log_stats_interval {
            LogStatsInterval::Every(interval) => Some(interval),
            LogStatsInterval::Never => None,
        }
    }

    /// Return the configured profiler mode, when profiling is enabled.
    pub fn profiler(&self) -> Option<String> {
        self.profiler_config.profiler.clone()
    }

    /// Return the profiler config JSON for managed Python engine forwarding, or
    /// `None` when nothing is configured.
    pub fn profiler_config_json(&self) -> Option<String> {
        (self.profiler_config != ProfilerConfig::default()).then(|| {
            serde_json::to_string(&self.profiler_config)
                .expect("profiler config serialization should not fail")
        })
    }

    /// Build the engine-core config reaching the engines over `transport_mode`.
    pub fn config(
        &self,
        transport_mode: TransportMode,
        coordinator_mode: CoordinatorMode,
        manages_engine: bool,
    ) -> EngineCoreConfig {
        EngineCoreConfig {
            transport_mode,
            coordinator_mode,
            lora_modules: self.lora_modules.clone(),
            default_mm_loras: self.default_mm_loras.clone(),
            stream_interval: self.stream_interval,
            admission_limits: self.admission_limits(),
            disable_log_stats: self.disable_log_stats,
            log_stats_interval: self.log_stats_interval(),
            custom_histogram_buckets: self.custom_histogram_buckets.clone(),
            disable_request_id_randomization: self.disable_request_id_randomization,
            manages_engine,
            profiler: self.profiler(),
        }
    }

    fn admission_limits(&self) -> AdmissionLimits {
        AdmissionLimits {
            max_num_queued_reqs: self.max_num_queued_reqs,
            max_num_queued_tokens: self.max_num_queued_tokens,
        }
    }
}

/// Parse a token count written as Python's `human_readable_int`.
fn parse_token_count(value: &str) -> Result<u64, String> {
    parse_human_readable_int(value)
        .and_then(|count| u64::try_from(count).ok())
        .ok_or_else(|| format!("expected a token count such as 32768 or 32k, got `{value}`"))
}

fn default_stream_interval() -> NonZeroU32 {
    NonZeroU32::MIN
}

/// Minimal profiler configuration parsed from `--profiler-config`.
///
/// Only the `profiler` field is inspected by the Rust frontend to decide
/// whether to register the `/start_profile` and `/stop_profile` routes.
/// All other fields are accepted but ignored — they are consumed by the
/// Python engine layer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProfilerConfig {
    /// Profiler backend type (e.g. `"torch"`, `"cuda"`). When `null` or
    /// absent, profiling is disabled.
    #[serde(default)]
    pub profiler: Option<String>,
    /// Additional Python profiler config fields consumed by the engine layer.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Parsed `VLLM_LOG_STATS_INTERVAL`, deserialized from seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(from = "f64")]
pub enum LogStatsInterval {
    Every(Duration),
    /// Too long to ever elapse, such as `inf`, which Python sleeps forever on.
    Never,
}

impl Default for LogStatsInterval {
    fn default() -> Self {
        Self::Every(DEFAULT_LOG_STATS_INTERVAL)
    }
}

/// The seconds that parse back into the interval.
impl fmt::Display for LogStatsInterval {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Every(interval) => interval.as_secs_f64().fmt(f),
            Self::Never => f64::INFINITY.fmt(f),
        }
    }
}

/// Interpret seconds like Python: a non-positive value falls back to the
/// default, and any positive one is slept on as is.
impl From<f64> for LogStatsInterval {
    fn from(seconds: f64) -> Self {
        if seconds.is_nan() || seconds <= 0.0 {
            return Self::default();
        }
        Duration::try_from_secs_f64(seconds).map_or(Self::Never, Self::Every)
    }
}

impl FromStr for LogStatsInterval {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let seconds: f64 = value
            .trim()
            .parse()
            .map_err(|_| format!("`{value}` is not a number of seconds"))?;
        Ok(seconds.into())
    }
}
