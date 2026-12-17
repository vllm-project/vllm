// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::protocol::dtype::ModelDtype;
use crate::protocol::request::BlockHash;

/// Decoded engine startup-handshake payload sent on the handshake socket.
///
/// Original Python payload construction:
/// <https://github.com/vllm-project/vllm/blob/c8d98f81f6/vllm/v1/engine/core.py#L1000-L1035>
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadyMessage {
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub local: Option<bool>,
    #[serde(default)]
    pub headless: Option<bool>,
    #[serde(default)]
    pub parallel_config_hash: Option<String>,
}

/// KV-event publisher configuration reported by EngineCore.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvEventsConfig {
    pub enable_kv_cache_events: bool,
    pub publisher: String,
    pub endpoint: String,
    pub replay_endpoint: Option<String>,
    pub buffer_steps: u32,
    pub hwm: u32,
    pub max_queue_size: u32,
    pub topic: String,
    /// The private events address this frontend asked the engine to bind, as
    /// bound.
    #[serde(default, rename = "_frontend_endpoint")]
    pub frontend_endpoint: Option<String>,
}

/// What the frontend needs to compute prompt block hashes itself, reported
/// only when the engine hashes request blocks.
///
/// Original Python definition (`PrefixHashConfig`):
/// <https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/__init__.py>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixHashConfig {
    /// The engine's `--prefix-caching-hash-algo`, e.g. `sha256`.
    pub hash_algo: String,
    /// Tokens per hashed block.
    pub hash_block_size: u64,
    /// Parent hash of the first block.
    pub none_hash: BlockHash,
    /// Tokens after each block that its hash also covers, so a block is
    /// hashed only once they exist.
    #[serde(default)]
    pub num_lookahead_tokens: u64,
}

/// Post-initialization configuration sent from each engine on the input socket
/// registration message, after the handshake completes.
///
/// Contains values that may differ from the original config (e.g.
/// `max_model_len` after KV cache auto-fitting, `num_gpu_blocks` after
/// profiling).
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/c9340e6f35/vllm/v1/engine/__init__.py#L68-L80>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineCoreReadyResponse {
    /// Engine-reported maximum model context length (auto-fitted after
    /// KV cache profiling and may differ from the original config value).
    pub max_model_len: u64,
    /// Number of GPU blocks available for KV cache on this engine.
    pub num_gpu_blocks: u64,
    /// KV cache block size (tokens per block).
    pub block_size: u64,
    /// DP coordinator stats publish address, if applicable.
    pub dp_stats_address: Option<String>,
    /// Effective model dtype after Python vLLM resolves `--dtype`.
    pub dtype: ModelDtype,
    /// Python vLLM version reported by the engine process.
    pub vllm_version: String,
    /// Per-DP-engine world size (TP * PP * PCP) from the parallel config.
    /// Deployment-wide world size also multiplies by `data_parallel_size`.
    pub world_size: u64,
    /// Data-parallel size from this EngineCore's effective parallel config.
    /// Dense independent-DP ranks are reconfigured to report `1`; the client
    /// transport owns the deployment-wide data-parallel size.
    #[serde(rename = "data_parallel_size")]
    pub effective_data_parallel_size: u64,
    // Required discovery metadata; EngineCore and client versions must match.
    /// Tensor-parallel size of this engine.
    pub tensor_parallel_size: u32,
    /// Pipeline-parallel size of this engine.
    pub pipeline_parallel_size: u32,
    /// Decode-context-parallel size of this engine.
    pub decode_context_parallel_size: u32,
    /// This engine's data-parallel rank.
    pub data_parallel_rank: u32,
    /// Scheduler cap on concurrently running sequences.
    pub max_num_seqs: u64,
    /// Scheduler cap on batched tokens per step.
    pub max_num_batched_tokens: u64,
    /// Unique identifier for this server instance.
    pub instance_id: String,
    /// Whether the engine was started with LoRA support enabled.
    pub supports_lora: bool,
    /// Maximum number of LoRA adapters the engine may keep active.
    pub max_loras: u32,
    /// Total KV cache capacity in tokens, if reported.
    pub kv_cache_size_tokens: Option<u64>,
    /// Maximum achievable request concurrency given the KV cache, if reported.
    pub kv_cache_max_concurrency: Option<f64>,
    /// KV-event publisher configuration, if configured.
    #[serde(default)]
    pub kv_events_config: Option<KvEventsConfig>,
    /// Configured RL weight-transfer backend, if weight transfer is enabled.
    #[serde(default)]
    pub weight_transfer_backend: Option<String>,
    /// Whether the engine was started with sleep mode enabled.
    #[serde(default)]
    pub enable_sleep_mode: bool,
    /// Whether the engine has a speculative draft model that can be updated.
    #[serde(default)]
    pub supports_draft_weight_updates: bool,
    /// Full-attention block size in tokens after initialization, or unavailable.
    #[serde(default)]
    pub effective_attention_block_size: Option<u64>,
    /// JSON-mode dump of this engine's `VllmConfig`, reported only when the
    /// engine runs with `VLLM_SERVER_DEV_MODE` (for `/server_info`).
    #[serde(default)]
    pub vllm_config: Option<serde_json::Value>,
    /// Set when the engine hashes request blocks and accepts prompt block
    /// hashes from the frontend.
    #[serde(default)]
    pub prefix_hash_config: Option<PrefixHashConfig>,
    /// `CacheConfig.metrics_info()` after initialization: the labels of
    /// `vllm:cache_config_info`.
    #[serde(default)]
    pub cache_config_info: Option<BTreeMap<String, String>>,
    /// `hash_config()` of the engine's initialized `VllmConfig`, the last part
    /// of `system_fingerprint`; `None` if hashing failed.
    #[serde(default)]
    pub config_hash: Option<String>,
    /// Whether expert parallelism is enabled.
    #[serde(default)]
    pub enable_expert_parallel: bool,
    /// Whether the engine computes prompt logprobs. `false` under
    /// `--kv-sharing-fast-prefill`, which skips prompt tokens in some layers.
    #[serde(default = "supports_prompt_logprobs_default")]
    pub supports_prompt_logprobs: bool,
    /// Whether the engine accepts placeholder metadata without embedding tensors.
    #[serde(default)]
    pub allow_missing_mm_embeddings: bool,
    /// Whether the engine receives KV cache transferred from another instance
    /// (`kv_role` is `kv_consumer` or `kv_both`).
    #[serde(default)]
    pub is_kv_consumer: bool,
    /// Whether the engine writes each request's auxiliary outputs to an object
    /// store and lists them in [`EngineCoreOutput::aux_objects`].
    ///
    /// [`EngineCoreOutput::aux_objects`]: crate::protocol::output::EngineCoreOutput::aux_objects
    #[serde(default)]
    pub writes_aux_objects: bool,
    /// Encoder cache tokens a request's distinct multimodal items may need in
    /// total. Set without chunked prefill, when they are all encoded in one
    /// step, so a request needing more could never be scheduled.
    #[serde(default)]
    pub max_mm_embeds_per_request: Option<u64>,
    /// `DeviceConfig.device_type` of this engine, e.g. `cuda` or `cpu`;
    /// `None` from engines that predate the field.
    #[serde(default)]
    pub device_type: Option<String>,
    /// The configured KV connectors (`KVTransferConfig.connector_names()`), a
    /// `MultiConnector`'s children in its place.
    #[serde(default)]
    pub kv_connectors: Vec<String>,
    /// Whether `--kv-cache-metrics` enables the sampled KV-cache residency
    /// metrics.
    #[serde(default)]
    pub kv_cache_metrics: bool,
    /// The scheduler-side KV connectors, a `MultiConnector`'s children in its
    /// place.
    #[serde(default)]
    pub kv_connector_info: Vec<KvConnectorInfo>,
    /// Control endpoints on which the KV connectors accept requests from a
    /// KV-aware router.
    #[serde(default)]
    pub kv_hint_sources: Vec<KvHintSource>,
}

/// A KV connector as the engine reports it.
///
/// Original Python definition (`KVConnectorInfo`):
/// <https://github.com/vllm-project/vllm/blob/main/vllm/config/kv_transfer.py>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvConnectorInfo {
    /// The connector class name, e.g. `OffloadingConnector`.
    pub name: String,
    /// The connector's `self_describing_kv_events` setting while KV cache
    /// events are enabled; `None` when it has no such setting or publishes no
    /// events.
    #[serde(default)]
    pub self_describing_kv_events: Option<bool>,
}

/// A control endpoint on which a KV connector accepts requests from a KV-aware
/// router.
///
/// Original Python definition (`KVHintSource`):
/// <https://github.com/vllm-project/vllm/blob/main/vllm/config/kv_transfer.py>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvHintSource {
    /// `tcp://host:port` that peers and routers use to reach this source.
    pub source_control_endpoint: String,
    /// Requests the endpoint accepts, e.g. `router_hint`.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Tokens the source's tier can hold, or `None` when unknown.
    #[serde(default)]
    pub capacity_tokens: Option<u64>,
    /// Whether the blocks the source serves die with the engine process, or
    /// `None` when unknown.
    #[serde(default)]
    pub process_local_inventory: Option<bool>,
}

impl EngineCoreReadyResponse {
    /// The device name the stat log lines print before `KV cache usage`, as
    /// Python's `LoggingStatLogger` derives it from the device type: `GPU` for
    /// CUDA (and for engines that do not report a device), otherwise the device
    /// type in upper case.
    pub fn kv_cache_device(&self) -> String {
        match self.device_type.as_deref() {
            None | Some("cuda") => "GPU".to_string(),
            Some(device_type) => device_type.to_uppercase(),
        }
    }
}

fn supports_prompt_logprobs_default() -> bool {
    true
}

/// Frontend-owned ZMQ addresses that are sent to the engine during startup
/// handshake initialization.
///
/// Original Python definition (`EngineZmqAddresses`):
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/utils.py#L53-L67>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeAddresses {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub coordinator_input: Option<String>,
    pub coordinator_output: Option<String>,
    pub frontend_stats_publish_address: Option<String>,
    /// Private address for the engine's KV event publisher to bind.
    pub kv_events: Option<String>,
}

/// Startup handshake payload sent from the frontend to initialize an engine
/// after receiving `HELLO`.
///
/// Original Python definition (`EngineHandshakeMetadata`):
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/utils.py#L69-L77>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandshakeInitMessage {
    pub addresses: HandshakeAddresses,
    pub parallel_config: HandshakeParallelConfig,
}

/// `ParallelConfig` fields that the engine overwrites from INIT, encoded as a
/// map.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HandshakeParallelConfig {
    /// Sent for coordinated (MoE) DP only; otherwise the map is empty.
    #[serde(flatten)]
    pub data_parallel_rendezvous: Option<DataParallelRendezvous>,
}

/// Where all DP ranks rendezvous to form their cross-rank torch process
/// groups.
///
/// `_coord_store_port` is not sent: no coordination store runs, so engines
/// take the listed ports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataParallelRendezvous {
    pub data_parallel_master_ip: String,
    pub data_parallel_master_port: u16,
    /// Free ports that the engine takes one per process group before falling
    /// back to incrementing `data_parallel_master_port`.
    #[serde(rename = "_data_parallel_master_port_list")]
    pub data_parallel_master_port_list: Vec<u16>,
    pub data_parallel_size: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{decode_value, encode_msgpack};

    #[test]
    fn handshake_parallel_config_encodes_rendezvous_fields_or_empty_map() {
        let encode = |parallel_config: HandshakeParallelConfig| {
            decode_value(&encode_msgpack(&parallel_config).unwrap()).unwrap().to_string()
        };

        let rendezvous = DataParallelRendezvous {
            data_parallel_master_ip: "10.0.0.1".to_string(),
            data_parallel_master_port: 29500,
            data_parallel_master_port_list: vec![29501, 29502, 29503, 29504],
            data_parallel_size: 4,
        };

        expect_test::expect!["{}"].assert_eq(&encode(HandshakeParallelConfig::default()));
        expect_test::expect![[r#"{"data_parallel_master_ip": "10.0.0.1", "data_parallel_master_port": 29500, "_data_parallel_master_port_list": [29501, 29502, 29503, 29504], "data_parallel_size": 4}"#]]
            .assert_eq(&encode(HandshakeParallelConfig {
                data_parallel_rendezvous: Some(rendezvous),
            }));
    }
}
