// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The shm multi-modal processor cache, which the frontend shares with the
//! workers of the engine that it launches.

use std::str::FromStr;

use clap::Args;
use serde::Deserialize;
use vllm_managed_engine::data_parallel::DataParallelTopology;
use vllm_mm_cache::MmCacheConfig;

/// Type of cache to use for the multi-modal preprocessor/mapper.
///
/// Python vLLM accepts `lru` (mirrored LRU cache) and `shm` (shared memory
/// FIFO cache); only `shm` is implemented in the Rust frontend.
///
/// Original Python definition (`MMCacheType`):
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/config/multimodal.py>
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde_with::DeserializeFromStr)]
pub enum MmProcessorCacheType {
    /// Shared memory FIFO cache: the frontend writes processed items into a
    /// POSIX shm ring buffer and sends only the address to the engine.
    Shm,
}

impl FromStr for MmProcessorCacheType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "shm" => Ok(Self::Shm),
            _ => Err(format!(
                "unsupported multi-modal processor cache type `{value}`: \
                 only `shm` is implemented in the Rust frontend"
            )),
        }
    }
}

/// Arguments of the multi-modal processor cache.
#[derive(Clone, Debug, Args, PartialEq, Deserialize)]
pub struct MmProcessorCacheArgs {
    /// Type of cache to use for the multi-modal preprocessor/mapper. Only
    /// `shm` (shared memory FIFO cache) is implemented in the Rust frontend.
    #[arg(long, value_name = "TYPE")]
    #[serde(default)]
    pub mm_processor_cache_type: Option<MmProcessorCacheType>,

    /// The size (in GiB) of the multi-modal processor cache.
    ///
    /// With `--mm-processor-cache-type shm` this is the exact size of the
    /// POSIX shared-memory ring buffer shared with the engine workers. Set to
    /// `0` to disable the cache completely (not recommended).
    #[arg(long, default_value_t = 4.0)]
    #[serde(default = "default_mm_processor_cache_gb")]
    pub mm_processor_cache_gb: f64,

    /// Size limit (in MiB) for each object stored in the multi-modal
    /// processor shared memory cache. Only effective when
    /// `--mm-processor-cache-type` is `shm`.
    #[arg(long, default_value_t = 128)]
    #[serde(default = "default_mm_shm_cache_max_object_size_mb")]
    pub mm_shm_cache_max_object_size_mb: u64,
}

impl MmProcessorCacheArgs {
    /// Check that the options are consistent.
    pub fn validate(&self) -> Result<(), String> {
        if !self.mm_processor_cache_gb.is_finite() || self.mm_processor_cache_gb < 0.0 {
            return Err(format!(
                "`--mm-processor-cache-gb` must be non-negative and finite, got {}",
                self.mm_processor_cache_gb
            ));
        }
        if self.mm_processor_cache_type == Some(MmProcessorCacheType::Shm) {
            return Ok(());
        }
        if self.mm_processor_cache_gb != 0.0
            && self.mm_processor_cache_gb != default_mm_processor_cache_gb()
        {
            return Err(
                "`--mm-processor-cache-gb` requires `--mm-processor-cache-type shm`".to_string(),
            );
        }
        if self.mm_shm_cache_max_object_size_mb != default_mm_shm_cache_max_object_size_mb() {
            return Err(
                "`--mm-shm-cache-max-object-size-mb` requires `--mm-processor-cache-type shm`"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Whether the shm multi-modal processor cache is enabled.
    ///
    /// Mirrors the disable check in Python's `_get_cache_type`
    /// (vllm/multimodal/cache/factories.py): zero `mm_processor_cache_gb`
    /// disables the cache entirely; negative values are rejected during validation.
    pub fn enabled(&self) -> bool {
        self.mm_processor_cache_type == Some(MmProcessorCacheType::Shm)
            && self.mm_processor_cache_gb > 0.0
    }

    /// The shm segment that the frontend and the managed workers share, or
    /// `None` when media is sent inline.
    pub fn config(&self, topology: &DataParallelTopology) -> Option<MmCacheConfig> {
        let MmProcessorCacheType::Shm = self.mm_processor_cache_type?;
        let colocated = topology.frontend_engine_count() == 1 && topology.frontend_local_only();
        if !colocated && self.mm_processor_cache_gb != 0.0 {
            tracing::warn!(
                "The SHM multimodal cache requires one colocated engine. Sending media inline."
            );
        }
        if !colocated || self.mm_processor_cache_gb == 0.0 {
            return None;
        }
        Some(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: gib_to_bytes(self.mm_processor_cache_gb),
            max_object_size: (self.mm_shm_cache_max_object_size_mb as usize) << 20,
        })
    }
}

/// Python default: `mm_processor_cache_gb: float = Field(default=4, ge=0)`.
fn default_mm_processor_cache_gb() -> f64 {
    4.0
}

/// Python default: `mm_shm_cache_max_object_size_mb: int = Field(default=128,
/// ge=0)`.
fn default_mm_shm_cache_max_object_size_mb() -> u64 {
    128
}

fn gib_to_bytes(gib: f64) -> usize {
    (gib * (1u64 << 30) as f64) as usize
}
