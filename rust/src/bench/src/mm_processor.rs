// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal preprocessing benchmark (`vllm-bench mm-processor`), mirroring
//! `vllm bench mm-processor`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use futures::future::join_all;
use serde::Serialize;
use tokio::sync::Semaphore;

use vllm_chat::multimodal::MmProcessorCache;
use vllm_chat::{
    ChatContent, ChatContentPart, ChatLlm, ChatMessage, ChatRequest, LoadModelBackendsOptions,
    ModelRegistry, load_model_backends, register_builtin_models,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, TransportMode};
use vllm_llm::EngineCoreLlm;
use vllm_managed_engine::cli::ManagedEngineArgs;
use vllm_managed_engine::{ManagedEngineConfig, ManagedEngineHandle};
use vllm_mm_cache::MmCacheConfig;
use vllm_text::TextLlm;
use vllm_tracing::timing::RequestTimingStats;

use crate::config::RangeRatio;
use crate::datasets::SampleRequest;
use crate::datasets::random_mm::{
    MmBucketKey, MmLimitPerPrompt, RandomMmImageShare, generate_random_mm_dataset,
    parse_bucket_config, parse_limit_mm_per_prompt,
};
use crate::error::BenchError;
use crate::metrics::calculator::{mean, median_sorted, percentile_sorted, sort_clone, std_dev};
use crate::tokenizer::{TokenizerKind, load_tokenizer};

/// Seconds -> milliseconds.
const SEC_TO_MS: f64 = 1000.0;

/// Preferred column order; other stages appended alphabetically.
const STAGE_ORDER: &[&str] = &[
    "preprocessor_total_ms",
    "media_fetch_ms",
    "preprocess_image_ms",
    "preprocess_video_ms",
    "preprocess_audio_ms",
    "prompt_expansion_ms",
];

/// Time to wait for managed engines to register.
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(600);

/// Maximum time to wait for the managed engine to drain on shutdown.
const ENGINE_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(120);

/// Default SHM multimodal processor cache size in GiB (matches Python/vllm-cmd).
const DEFAULT_MM_PROCESSOR_CACHE_GB: f64 = 4.0;

/// Default maximum cached multimodal object size in MiB (matches Python/vllm-cmd).
const DEFAULT_MM_SHM_CACHE_MAX_OBJECT_SIZE_MB: u64 = 128;

/// Multimodal processor cache backend supported by the Rust frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum MmProcessorCacheType {
    /// Shared-memory ring buffer between the Rust frontend and managed workers.
    Shm,
}

#[derive(Args, Debug, Clone)]
pub struct MmProcessorArgs {
    /// Model to serve and benchmark (Hugging Face id or local path).
    #[arg(long)]
    pub model: String,

    /// Number of prompts to process, excluding warmups.
    #[arg(long, default_value_t = 10)]
    pub num_prompts: usize,

    /// Number of warmup prompts processed and discarded before timing.
    #[arg(long, default_value_t = 1)]
    pub num_warmups: usize,

    /// Comma-separated percentiles to report, e.g. "50,90,99".
    #[arg(long, default_value = "99")]
    pub metric_percentiles: String,

    /// Path to write the aggregate stats as JSON.
    #[arg(long)]
    pub output_json: Option<String>,

    /// Text input length per prompt (before range scaling).
    #[arg(long, default_value_t = 1024)]
    pub random_input_len: usize,

    /// Expected output length per prompt.
    #[arg(long, default_value_t = 128)]
    pub random_output_len: usize,

    /// Prefix token length per prompt.
    #[arg(long, default_value_t = 0)]
    pub random_prefix_len: usize,

    /// Input/output length range ratio: a float or `{"input": i, "output": o}`.
    #[arg(long, default_value = "0.0")]
    pub random_range_ratio: String,

    /// Base number of multimodal items per request.
    #[arg(long, default_value_t = 1)]
    pub random_mm_base_items_per_request: usize,

    /// Range ratio (in [0, 1]) for the number of mm items per request.
    #[arg(long, default_value_t = 0.0)]
    pub random_mm_num_mm_items_range_ratio: f64,

    /// Per-modality item caps, e.g. `{"image": 255, "video": 1}`.
    #[arg(long, default_value = "{\"image\": 255, \"video\": 1}")]
    pub random_mm_limit_mm_per_prompt: String,

    /// Bucket config, e.g. `{(256,256,1): 0.5, (720,1280,1): 0.5}`.
    #[arg(long, default_value = "{(256,256,1): 0.5, (720,1280,1): 0.5}")]
    pub random_mm_bucket_config: String,

    /// Reuse one deterministic image per bucket across requests (cache-hit workload).
    #[arg(long, default_value_t = false)]
    pub random_mm_share_image: bool,

    /// Attach a stable per-bucket `uuid` to each shared image part
    /// (requires `--random-mm-share-image`).
    #[arg(long, default_value_t = false)]
    pub random_mm_share_image_uuid: bool,

    /// Fraction of requests in `[0.0, 1.0]` that reuse the per-bucket shared
    /// image (default `1.0`; requires `--random-mm-share-image`).
    #[arg(long, allow_negative_numbers = true)]
    pub random_mm_hit_rate: Option<f64>,

    /// Multimodal processor cache backend (`shm` enables the shared-memory cache).
    #[arg(long, value_enum)]
    pub mm_processor_cache_type: Option<MmProcessorCacheType>,

    /// Size of the multimodal processor SHM cache in GiB (`0` disables caching).
    #[arg(long, default_value_t = DEFAULT_MM_PROCESSOR_CACHE_GB, allow_negative_numbers = true)]
    pub mm_processor_cache_gb: f64,

    /// Maximum single object size in MiB for the multimodal SHM cache.
    #[arg(long, default_value_t = DEFAULT_MM_SHM_CACHE_MAX_OBJECT_SIZE_MB)]
    pub mm_shm_cache_max_object_size_mb: u64,

    /// Seed for dataset generation.
    #[arg(long)]
    pub seed: Option<u64>,

    /// Request-id prefix for per-request timing keys.
    #[arg(long, default_value = "mm-proc-")]
    pub request_id_prefix: String,

    /// Maximum concurrent requests (default 1, matching Python's serial driver).
    #[arg(long, default_value_t = 1)]
    pub max_concurrency: usize,

    /// Trust remote code for the tokenizer and the managed engine.
    #[arg(long, default_value_t = false)]
    pub trust_remote_code: bool,

    /// Optional chat-template override (inline text or path).
    #[arg(long)]
    pub chat_template: Option<String>,

    /// Managed headless-engine options.
    #[command(flatten)]
    pub engine: ManagedEngineArgs,
}

/// Entry point for `vllm-bench mm-processor`.
pub async fn run_mm_processor(args: MmProcessorArgs, timing: RequestTimingStats) -> Result<()> {
    if args.max_concurrency == 0 {
        anyhow::bail!("--max-concurrency must be greater than 0");
    }
    if args.engine.data_parallel_size_local == Some(0) {
        anyhow::bail!(
            "`--data-parallel-size-local 0` is not supported; the benchmark requires \
             a local managed engine"
        );
    }
    let image_share = RandomMmImageShare::from_flags(
        args.random_mm_share_image,
        args.random_mm_share_image_uuid,
        args.random_mm_hit_rate,
    )?;
    let mm_cache_config = resolve_mm_cache_config(&args)?;

    // Spawn the managed headless Python engine (real weights, real encoder).
    let handshake_port = args
        .engine
        .resolve_handshake_port()
        .context("failed to allocate handshake port")?;
    let mut python_args = args.engine.python_args.clone();
    if args.trust_remote_code {
        python_args.push("--trust-remote-code".to_string());
    }
    if let Some(config) = &mm_cache_config {
        append_mm_cache_python_args(&mut python_args, &args, &config.shm_name);
    }
    // Create the SHM segment before spawning so workers can attach on startup.
    let mm_cache = mm_cache_config
        .map(MmProcessorCache::create)
        .transpose()
        .context("failed to create the shm multi-modal processor cache")?
        .map(Arc::new);
    let engine_config = ManagedEngineConfig {
        python: args.engine.python.clone(),
        model: args.model.clone(),
        handshake_host: args.engine.handshake_host.clone(),
        handshake_port,
        data_parallel_size: args.engine.data_parallel_size,
        client_handshake_address: None,
        python_args,
    };
    eprintln!(
        "Spawning managed headless engine: python={} model={} data_parallel_size={}",
        engine_config.python, engine_config.model, engine_config.data_parallel_size
    );
    let engine = ManagedEngineHandle::spawn(engine_config)
        .await
        .context("failed to start managed Python headless engine")?;

    let result =
        run_mm_processor_with_engine(args, handshake_port, &timing, mm_cache, image_share).await;
    let shutdown_result = engine
        .shutdown(ENGINE_SHUTDOWN_TIMEOUT)
        .await
        .context("failed to shut down managed engine");
    result?;
    shutdown_result?;
    Ok(())
}

fn gib_to_bytes(gib: f64) -> Result<usize> {
    let bytes = gib * (1u64 << 30) as f64;
    if !bytes.is_finite() || bytes > usize::MAX as f64 {
        anyhow::bail!("`--mm-processor-cache-gb` is too large: {gib}");
    }
    Ok(bytes as usize)
}

/// Validate SHM processor cache CLI options and build the segment config when enabled.
fn resolve_mm_cache_config(args: &MmProcessorArgs) -> Result<Option<MmCacheConfig>> {
    if !args.mm_processor_cache_gb.is_finite() || args.mm_processor_cache_gb < 0.0 {
        anyhow::bail!(
            "`--mm-processor-cache-gb` must be finite and non-negative, got {}",
            args.mm_processor_cache_gb
        );
    }
    if args.mm_processor_cache_type.is_none() {
        if args.mm_processor_cache_gb != DEFAULT_MM_PROCESSOR_CACHE_GB {
            anyhow::bail!("`--mm-processor-cache-gb` requires `--mm-processor-cache-type shm`");
        }
        if args.mm_shm_cache_max_object_size_mb != DEFAULT_MM_SHM_CACHE_MAX_OBJECT_SIZE_MB {
            anyhow::bail!(
                "`--mm-shm-cache-max-object-size-mb` requires `--mm-processor-cache-type shm`"
            );
        }
        return Ok(None);
    }
    if args.mm_processor_cache_gb == 0.0 {
        return Ok(None);
    }
    let colocated = args.engine.data_parallel_size == 1
        && args.engine.data_parallel_size_local.unwrap_or(1) == 1;
    if !colocated {
        tracing::warn!(
            "The SHM multimodal cache requires one colocated engine. Sending media inline."
        );
        return Ok(None);
    }
    let max_object_size = usize::try_from(args.mm_shm_cache_max_object_size_mb)
        .ok()
        .and_then(|mb| mb.checked_mul(1 << 20))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "`--mm-shm-cache-max-object-size-mb` is too large: {}",
                args.mm_shm_cache_max_object_size_mb
            )
        })?;
    Ok(Some(MmCacheConfig {
        shm_name: MmCacheConfig::unique_shm_name(),
        data_buffer_size: gib_to_bytes(args.mm_processor_cache_gb)?,
        max_object_size,
    }))
}

/// Forward SHM cache flags to the managed headless Python engine.
fn append_mm_cache_python_args(
    python_args: &mut Vec<String>,
    args: &MmProcessorArgs,
    shm_name: &str,
) {
    python_args.extend([
        "--mm-processor-cache-type".to_string(),
        "shm".to_string(),
        "--mm-processor-cache-gb".to_string(),
        args.mm_processor_cache_gb.to_string(),
        "--mm-shm-cache-max-object-size-mb".to_string(),
        args.mm_shm_cache_max_object_size_mb.to_string(),
        "--mm-shm-cache-buffer-name".to_string(),
        shm_name.to_string(),
    ]);
}

async fn run_mm_processor_with_engine(
    args: MmProcessorArgs,
    handshake_port: u16,
    timing: &RequestTimingStats,
    mm_cache: Option<Arc<MmProcessorCache>>,
    image_share: RandomMmImageShare,
) -> Result<()> {
    let range_ratio =
        RangeRatio::parse(&args.random_range_ratio).context("invalid --random-range-ratio")?;
    let limit: MmLimitPerPrompt = parse_limit_mm_per_prompt(&args.random_mm_limit_mm_per_prompt)
        .context("invalid --random-mm-limit-mm-per-prompt")?;
    let buckets: Vec<(MmBucketKey, f64)> = parse_bucket_config(&args.random_mm_bucket_config)
        .context("invalid --random-mm-bucket-config")?;
    let percentiles = parse_percentiles(&args.metric_percentiles)?;
    let seed = args.seed.unwrap_or(0);

    // Offline tokenizer: local Hugging Face tokenizer or built-in tiktoken.
    let tokenizer = load_tokenizer(&args.model, args.trust_remote_code, None)
        .await
        .context("failed to load tokenizer")?;

    // Frontend backends: model configs + multimodal processor metadata.
    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    let backends = load_model_backends(
        &args.model,
        LoadModelBackendsOptions {
            chat_template: args.chat_template.clone(),
            ..LoadModelBackendsOptions::default()
        },
        &registry,
    )
    .await
    .context("failed to load model backends")?;

    if backends.chat_backend.multimodal_model_info().is_none() {
        anyhow::bail!(
            "model `{}` has no multimodal processor registered",
            args.model
        );
    }

    // Connect to the engine over the same transport the serving frontend uses.
    let engine_count =
        args.engine.data_parallel_size_local.unwrap_or(args.engine.data_parallel_size);
    let client = EngineCoreClient::connect(EngineCoreClientConfig {
        transport_mode: TransportMode::HandshakeOwner {
            handshake_address: format!("tcp://{}:{}", args.engine.handshake_host, handshake_port),
            advertised_host: args.engine.handshake_host.clone(),
            engine_start_index: 0,
            engine_count,
            data_parallel_size: engine_count,
            ready_timeout: ENGINE_READY_TIMEOUT,
            local_input_address: None,
            local_output_address: None,
        },
        coordinator_mode: None,
        model_name: args.model.clone(),
        client_index: 0,
        engine_stats_enabled: true,
        assign_kv_event_addresses: false,
    })
    .await
    .context("failed to connect to engine core")?;

    if let Some(cache) = &mm_cache {
        let engine = client.ready_response();
        if engine.effective_data_parallel_size == 1 {
            cache.set_n_readers(engine.world_size as u32);
        } else {
            tracing::warn!("Sending multimodal inputs inline for coordinated data parallel ranks.");
        }
        cache.unlink_name();
    }

    let chat = ChatLlm::new(
        TextLlm::new(EngineCoreLlm::new(client), backends.text_backend),
        backends.chat_backend,
    )
    .with_mm_processor_cache(mm_cache);

    let semaphore = Arc::new(Semaphore::new(args.max_concurrency));

    // Warmup: generate a separate dataset, process it, then drain and discard
    // the collected timings so cold caches do not skew the results.
    if args.num_warmups > 0 {
        let warmup = generate_warmup_dataset(
            &tokenizer,
            &args,
            seed,
            range_ratio,
            &limit,
            &buckets,
            image_share,
        )?;
        eprintln!("Processing {} warmup requests...", warmup.len());
        run_batch(&chat, &warmup, &semaphore).await;
        let _ = timing.stat();
    }

    let samples = generate_dataset(
        &tokenizer,
        args.num_prompts,
        seed,
        &args,
        range_ratio,
        &limit,
        &buckets,
        image_share,
    )?;
    eprintln!("Processing {} requests...", samples.len());
    let start_time = Instant::now();
    let outcomes = run_batch(&chat, &samples, &semaphore).await;
    let total_time = start_time.elapsed();

    let completed = outcomes.iter().filter(|outcome| outcome.is_ok()).count();
    let failed = outcomes.len() - completed;
    let e2el_times: Vec<f64> = outcomes
        .iter()
        .filter_map(|outcome| outcome.as_ref().ok().map(|elapsed| elapsed.as_secs_f64()))
        .collect();

    let per_request = timing.stat();
    let stats = aggregate_stats(per_request, &percentiles);

    eprintln!(
        "Processed {} requests (+{} warmup) for model `{}`",
        samples.len(),
        args.num_warmups,
        args.model
    );
    print_report(&stats, &percentiles);
    print_e2el_summary(completed, failed, total_time, &e2el_times, &percentiles);

    if let Some(path) = &args.output_json {
        write_result_json(path, completed, failed, &e2el_times, &percentiles, stats)?;
        eprintln!("Wrote stats JSON to {path}");
    }

    chat.shutdown().await.context("failed to shut down chat facade")?;
    Ok(())
}

/// Submit every sample through the chat pipeline and drive each stream to
/// completion, returning per-request wall-clock latencies.
async fn run_batch(
    chat: &ChatLlm,
    samples: &[SampleRequest],
    semaphore: &Arc<Semaphore>,
) -> Vec<Result<Duration>> {
    let submissions = samples.iter().map(|sample| {
        let request = build_chat_request(sample);
        let semaphore = semaphore.clone();
        async move {
            let _permit = semaphore.acquire().await.context("semaphore closed")?;
            let request = request?;
            let start = Instant::now();
            chat.chat(request)
                .await
                .context("failed to submit request")?
                .collect_message()
                .await
                .context("request failed")?;
            Ok(start.elapsed())
        }
    });
    join_all(submissions).await
}

fn generate_warmup_dataset(
    tokenizer: &TokenizerKind,
    args: &MmProcessorArgs,
    seed: u64,
    range_ratio: RangeRatio,
    limit: &MmLimitPerPrompt,
    buckets: &[(MmBucketKey, f64)],
    image_share: RandomMmImageShare,
) -> Result<Vec<SampleRequest>> {
    if matches!(image_share, RandomMmImageShare::Unique) {
        return generate_dataset(
            tokenizer,
            args.num_warmups,
            seed.wrapping_add(1),
            args,
            range_ratio,
            limit,
            buckets,
            image_share,
        );
    }
    // Cycle deterministically across all active buckets with hit_rate = 1.0 so
    // warmup primes every bucket before the measured batch runs.
    let active: Vec<usize> = buckets
        .iter()
        .enumerate()
        .filter_map(|(i, (_, prob))| (*prob > 0.0).then_some(i))
        .collect();
    let warmup_share = image_share.with_hit_rate(1.0);
    if active.is_empty() {
        return generate_dataset(
            tokenizer,
            args.num_warmups,
            seed.wrapping_add(1),
            args,
            range_ratio,
            limit,
            buckets,
            warmup_share,
        );
    }
    let mut samples = Vec::with_capacity(args.num_warmups);
    for w in 0..args.num_warmups {
        let target = active[w % active.len()];
        let single_bucket: Vec<(MmBucketKey, f64)> = buckets
            .iter()
            .enumerate()
            .map(|(i, (key, _))| (*key, if i == target { 1.0 } else { 0.0 }))
            .collect();
        let mut batch = generate_dataset(
            tokenizer,
            1,
            seed.wrapping_add(1).wrapping_add(w as u64),
            args,
            range_ratio,
            limit,
            &single_bucket,
            warmup_share,
        )?;
        if let Some(mut sample) = batch.pop() {
            sample.request_id = Some(format!("{}warmup-{w}", args.request_id_prefix));
            samples.push(sample);
        }
    }
    Ok(samples)
}

#[allow(clippy::too_many_arguments)]
fn generate_dataset(
    tokenizer: &TokenizerKind,
    num_requests: usize,
    seed: u64,
    args: &MmProcessorArgs,
    range_ratio: RangeRatio,
    limit: &MmLimitPerPrompt,
    buckets: &[(MmBucketKey, f64)],
    image_share: RandomMmImageShare,
) -> Result<Vec<SampleRequest>> {
    generate_random_mm_dataset(
        tokenizer,
        num_requests,
        args.random_input_len,
        args.random_output_len,
        args.random_prefix_len,
        range_ratio,
        seed,
        &args.request_id_prefix,
        args.random_mm_base_items_per_request,
        args.random_mm_num_mm_items_range_ratio,
        limit,
        buckets,
        false,
        image_share,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Build a chat request from a sample (text prompt + `image_url` parts).
fn build_chat_request(sample: &SampleRequest) -> Result<ChatRequest> {
    let mut request = ChatRequest::for_test();
    request.request_id = sample.request_id.clone().unwrap_or_else(|| "mm-proc".to_string());
    request.sampling_params.temperature = Some(0.0);
    request.sampling_params.max_tokens = Some(u32::try_from(sample.expected_output_len)?);

    let mut parts = vec![ChatContentPart::text(sample.prompt.as_ref())];
    if let Some(mm_items) = &sample.multi_modal_content {
        for fragment in mm_items.iter() {
            let (image_url, uuid) = extract_image_part(fragment)?;
            parts.push(ChatContentPart::ImageUrl {
                image_url,
                detail: None,
                uuid,
            });
        }
    }
    request.messages = vec![ChatMessage::user(ChatContent::from(parts))];
    Ok(request)
}

/// Extract `image_url.url` and optional part-level `uuid` from a pre-serialized
/// content fragment (`{"type":"image_url","image_url":{"url":"..."},"uuid":"..."}`).
fn extract_image_part(fragment: &str) -> Result<(String, Option<String>)> {
    let value: serde_json::Value = serde_json::from_str(fragment)
        .with_context(|| format!("invalid multimodal fragment: {fragment}"))?;
    let url = value
        .get("image_url")
        .and_then(|v| v.get("url"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| BenchError::Config("fragment missing image_url.url".to_string()))?;
    let uuid = match value.get("uuid") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(BenchError::Config("fragment uuid must be a string".to_string()).into());
        }
    };
    Ok((url.to_string(), uuid))
}

fn parse_percentiles(raw: &str) -> Result<Vec<f64>> {
    let mut values = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let value: f64 = part.parse().with_context(|| format!("invalid percentile `{part}`"))?;
        if !(0.0..=100.0).contains(&value) {
            anyhow::bail!("percentile `{part}` out of range [0, 100]");
        }
        values.push(value);
    }
    Ok(values)
}

/// Aggregate per-request stage timings into `{stage_ms: {statistic: ms}}`,
/// matching the Python `mm_processor_stats` schema orientation.
fn aggregate_stats(
    per_request: HashMap<String, HashMap<String, f64>>,
    percentiles: &[f64],
) -> BTreeMap<String, BTreeMap<String, f64>> {
    let mut stage_values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for stage_map in per_request.into_values() {
        for (stage, seconds) in stage_map {
            stage_values.entry(stage).or_default().push(seconds);
        }
    }

    stage_values
        .iter()
        .map(|(stage, values)| {
            let sorted = sort_clone(values);
            let mut stat_map = BTreeMap::new();
            stat_map.insert("mean".to_string(), mean(values) * SEC_TO_MS);
            stat_map.insert("median".to_string(), median_sorted(&sorted) * SEC_TO_MS);
            stat_map.insert("std".to_string(), std_dev(values) * SEC_TO_MS);
            for p in percentiles {
                stat_map.insert(format!("p{p}"), percentile_sorted(&sorted, *p) * SEC_TO_MS);
            }
            (stage.replace("_secs", "_ms"), stat_map)
        })
        .collect()
}

/// Print a right-aligned plain-text table (pandas `to_string(index=False)` style).
fn print_table(rows: &[Vec<String>]) {
    let ncols = rows.first().map_or(0, Vec::len);
    let mut widths = vec![0usize; ncols];
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }
    for row in rows {
        let line = row
            .iter()
            .enumerate()
            .map(|(i, cell)| format!("{cell:>width$}", width = widths[i]))
            .collect::<Vec<_>>()
            .join(" ");
        println!("{line}");
    }
}

/// Print a plain-text table with one row per stage and one column per
/// statistic (mirrors the Python pandas report layout).
fn print_report(stats: &BTreeMap<String, BTreeMap<String, f64>>, percentiles: &[f64]) {
    // Column order: mean/median/std then the requested percentiles, like Python.
    let mut columns: Vec<(String, String)> =
        [("mean", "Mean"), ("median", "Median"), ("std", "Std")]
            .into_iter()
            .map(|(key, label)| (key.to_string(), label.to_string()))
            .collect();
    columns.extend(percentiles.iter().map(|p| (format!("p{p}"), format!("P{p:?}"))));
    for key in stats.values().flat_map(|map| map.keys()) {
        if !columns.iter().any(|(k, _)| k == key) {
            columns.push((key.clone(), key.clone()));
        }
    }

    let mut stages: Vec<&String> = stats.keys().collect();
    stages.sort_by_key(|stage| {
        STAGE_ORDER
            .iter()
            .position(|s| s == stage)
            .map(|i| (i as isize, (*stage).clone()))
            .unwrap_or((isize::MAX, (*stage).clone()))
    });

    let mut rows: Vec<Vec<String>> = vec![
        std::iter::once("Stage".to_string())
            .chain(columns.iter().map(|(_, label)| label.clone()))
            .collect(),
    ];
    for stage in &stages {
        let mut row = vec![(*stage).clone()];
        for (key, _) in &columns {
            row.push(
                stats[*stage]
                    .get(key)
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "-".to_string()),
            );
        }
        rows.push(row);
    }
    println!("MM Processor Metrics:");
    print_table(&rows);
}

/// Print the end-to-end latency summary (mirrors the Python report layout).
fn print_e2el_summary(
    completed: usize,
    failed: usize,
    total_time: Duration,
    e2el_times_secs: &[f64],
    percentiles: &[f64],
) {
    println!("Completed: {completed}, Failed: {failed}");
    if e2el_times_secs.is_empty() {
        println!("End-to-End Latency (ms): no completed requests");
        return;
    }

    let e2el_ms: Vec<f64> = e2el_times_secs.iter().map(|secs| secs * SEC_TO_MS).collect();
    let sorted = sort_clone(&e2el_ms);
    let mut rows = vec![
        vec!["Metric".to_string(), "Value (ms)".to_string()],
        vec!["Mean".to_string(), format!("{:.2}", mean(&e2el_ms))],
        vec![
            "Median".to_string(),
            format!("{:.2}", median_sorted(&sorted)),
        ],
        vec!["Std".to_string(), format!("{:.2}", std_dev(&e2el_ms))],
    ];
    for p in percentiles {
        rows.push(vec![
            format!("P{p:?}"),
            format!("{:.2}", percentile_sorted(&sorted, *p)),
        ]);
    }
    println!("End-to-End Latency (ms):");
    print_table(&rows);
    let throughput = completed as f64 / total_time.as_secs_f64();
    println!("Request throughput: {throughput:.3} req/s");
}

/// JSON result schema mirroring `vllm bench mm-processor`.
#[derive(Serialize)]
struct BenchmarkResultJson {
    completed: usize,
    failed: usize,
    mean_e2el_ms: f64,
    median_e2el_ms: f64,
    std_e2el_ms: f64,
    percentiles_e2el_ms: Vec<(f64, f64)>,
    /// `{stage_ms: {statistic: ms}}`, keyed by stage like the Python schema.
    mm_processor_stats: BTreeMap<String, BTreeMap<String, f64>>,
}

fn write_result_json(
    path: &str,
    completed: usize,
    failed: usize,
    e2el_times_secs: &[f64],
    percentiles: &[f64],
    mm_processor_stats: BTreeMap<String, BTreeMap<String, f64>>,
) -> Result<()> {
    let e2el_ms: Vec<f64> = e2el_times_secs.iter().map(|secs| secs * SEC_TO_MS).collect();
    let sorted = sort_clone(&e2el_ms);
    let result = BenchmarkResultJson {
        completed,
        failed,
        mean_e2el_ms: mean(&e2el_ms),
        median_e2el_ms: median_sorted(&sorted),
        std_e2el_ms: std_dev(&e2el_ms),
        percentiles_e2el_ms: percentiles
            .iter()
            .map(|p| (*p, percentile_sorted(&sorted, *p)))
            .collect(),
        mm_processor_stats,
    };
    let json = serde_json::to_string_pretty(&result).context("failed to serialize result")?;
    std::fs::write(path, format!("{json}\n")).with_context(|| format!("failed to write {path}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: MmProcessorArgs,
    }

    fn parse_args(extra: &[&str]) -> MmProcessorArgs {
        let mut argv = vec!["mm-processor", "--model", "Qwen/Qwen2.5-VL-7B-Instruct"];
        argv.extend_from_slice(extra);
        TestCli::parse_from(argv).args
    }

    #[test]
    fn mm_processor_args_defaults_and_shm_share_flags() {
        let defaults = parse_args(&[]);
        assert_eq!(defaults.mm_processor_cache_type, None);
        assert_eq!(defaults.mm_processor_cache_gb, 4.0);
        assert_eq!(defaults.mm_shm_cache_max_object_size_mb, 128);
        assert!(!defaults.random_mm_share_image);
        assert!(!defaults.random_mm_share_image_uuid);
        assert_eq!(defaults.random_mm_hit_rate, None);

        let configured = parse_args(&[
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "2.5",
            "--mm-shm-cache-max-object-size-mb",
            "64",
            "--random-mm-share-image",
            "--random-mm-share-image-uuid",
            "--random-mm-hit-rate",
            "0.5",
        ]);
        assert_eq!(
            configured.mm_processor_cache_type,
            Some(MmProcessorCacheType::Shm)
        );
        assert_eq!(configured.mm_processor_cache_gb, 2.5);
        assert_eq!(configured.mm_shm_cache_max_object_size_mb, 64);
        assert!(configured.random_mm_share_image);
        assert!(configured.random_mm_share_image_uuid);
        assert_eq!(configured.random_mm_hit_rate, Some(0.5));
    }

    #[test]
    fn generate_warmup_dataset_cycles_all_active_buckets() {
        let tok = crate::datasets::test_support::test_tokenizer();
        let mut args = parse_args(&[
            "--num-warmups",
            "2",
            "--random-input-len",
            "8",
            "--random-output-len",
            "4",
        ]);
        args.random_mm_base_items_per_request = 1;
        let buckets = vec![
            (
                MmBucketKey {
                    height: 32,
                    width: 32,
                    num_frames: 1,
                },
                0.5,
            ),
            (
                MmBucketKey {
                    height: 48,
                    width: 48,
                    num_frames: 1,
                },
                0.5,
            ),
        ];
        let limit = MmLimitPerPrompt { image: 1, video: 0 };
        let range_ratio = RangeRatio {
            input: 0.0,
            output: 0.0,
        };
        let share = RandomMmImageShare::SharedImageWithUuid { hit_rate: 0.5 };
        let warmup =
            generate_warmup_dataset(&tok, &args, 42, range_ratio, &limit, &buckets, share).unwrap();
        assert_eq!(warmup.len(), 2);
        let uuids: Vec<String> = warmup
            .iter()
            .map(|s| {
                let frag = s.multi_modal_content.as_ref().unwrap()[0].as_ref();
                extract_image_part(frag).unwrap().1.unwrap()
            })
            .collect();
        assert_eq!(uuids, vec!["mm-bench-bucket0", "mm-bench-bucket1"]);
        // Both warmup fragments must match the measured batch's shared fragments.
        let measured = generate_dataset(
            &tok,
            20,
            42,
            &args,
            range_ratio,
            &limit,
            &buckets,
            RandomMmImageShare::SharedImageWithUuid { hit_rate: 1.0 },
        )
        .unwrap();
        let warmup_frags: std::collections::HashSet<&str> = warmup
            .iter()
            .map(|s| s.multi_modal_content.as_ref().unwrap()[0].as_ref())
            .collect();
        for sample in &measured {
            let frag = sample.multi_modal_content.as_ref().unwrap()[0].as_ref();
            assert!(warmup_frags.contains(frag));
        }
    }

    #[test]
    fn resolve_mm_cache_config_validates_and_resolves() {
        // Default: disabled.
        assert!(resolve_mm_cache_config(&parse_args(&[])).unwrap().is_none());

        // Enabled with SHM.
        let args = parse_args(&[
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "0.5",
            "--mm-shm-cache-max-object-size-mb",
            "32",
        ]);
        let cfg = resolve_mm_cache_config(&args).unwrap().expect("shm config");
        assert!(cfg.shm_name.starts_with("vllm_mm_"));
        assert_eq!(cfg.data_buffer_size, 512 << 20);
        assert_eq!(cfg.max_object_size, 32 << 20);

        // Zero GiB disables cache.
        let zero = parse_args(&[
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "0",
        ]);
        assert!(resolve_mm_cache_config(&zero).unwrap().is_none());

        // Negative and NaN rejected.
        for bad in ["-1", "NaN", "inf"] {
            let args = parse_args(&[
                "--mm-processor-cache-type",
                "shm",
                "--mm-processor-cache-gb",
                bad,
            ]);
            assert!(
                resolve_mm_cache_config(&args).is_err(),
                "expected error for gb={bad}"
            );
        }

        // Non-default size options without `--mm-processor-cache-type shm` rejected.
        let gb_only = parse_args(&["--mm-processor-cache-gb", "2.0"]);
        assert!(
            resolve_mm_cache_config(&gb_only)
                .unwrap_err()
                .to_string()
                .contains("--mm-processor-cache-type shm")
        );
        let obj_only = parse_args(&["--mm-shm-cache-max-object-size-mb", "64"]);
        assert!(
            resolve_mm_cache_config(&obj_only)
                .unwrap_err()
                .to_string()
                .contains("--mm-processor-cache-type shm")
        );

        // Multi-rank DP returns None (falls back to inline).
        let dp = parse_args(&[
            "--mm-processor-cache-type",
            "shm",
            "--data-parallel-size",
            "2",
        ]);
        assert!(resolve_mm_cache_config(&dp).unwrap().is_none());

        // Overflowing max object size rejected.
        let mut overflow = parse_args(&["--mm-processor-cache-type", "shm"]);
        overflow.mm_shm_cache_max_object_size_mb = u64::MAX;
        assert!(resolve_mm_cache_config(&overflow).is_err());
    }

    #[test]
    fn append_mm_cache_python_args_forwards_shm_flags_and_buffer_name() {
        let args = parse_args(&[
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "2.5",
            "--mm-shm-cache-max-object-size-mb",
            "64",
        ]);
        let mut python_args = vec!["--trust-remote-code".to_string()];
        append_mm_cache_python_args(&mut python_args, &args, "vllm_mm_test_123");
        assert_eq!(
            python_args,
            vec![
                "--trust-remote-code",
                "--mm-processor-cache-type",
                "shm",
                "--mm-processor-cache-gb",
                "2.5",
                "--mm-shm-cache-max-object-size-mb",
                "64",
                "--mm-shm-cache-buffer-name",
                "vllm_mm_test_123",
            ]
        );
    }

    #[test]
    fn build_chat_request_preserves_image_uuid() {
        let sample = SampleRequest {
            prompt: Arc::from("describe"),
            expected_output_len: 16,
            request_id: Some("mm-proc-0".to_string()),
            multi_modal_content: Some(Arc::from(vec![
                Arc::from(
                    r#"{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAA"},"uuid":"mm-bench-bucket0"}"#,
                ),
                Arc::from(
                    r#"{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BBB"}}"#,
                ),
            ])),
            ..Default::default()
        };
        let req = build_chat_request(&sample).unwrap();
        let ChatMessage::User {
            content: ChatContent::Parts(parts),
        } = &req.messages[0]
        else {
            panic!("expected multipart user message");
        };
        assert_eq!(parts.len(), 3);
        assert!(matches!(
            &parts[1],
            ChatContentPart::ImageUrl { image_url, detail: None, uuid }
                if image_url == "data:image/jpeg;base64,AAA"
                    && uuid.as_deref() == Some("mm-bench-bucket0")
        ));
        assert!(matches!(
            &parts[2],
            ChatContentPart::ImageUrl { image_url, detail: None, uuid: None }
                if image_url == "data:image/jpeg;base64,BBB"
        ));

        let bad_uuid = SampleRequest {
            multi_modal_content: Some(Arc::from(vec![Arc::from(
                r#"{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAA"},"uuid":123}"#,
            )])),
            ..Default::default()
        };
        assert!(build_chat_request(&bad_uuid).is_err());
    }
}
