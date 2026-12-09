// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Selection of the multimodal processor provider, shared by the frontend and
//! the render server.

use clap::Args;
use serde::Deserialize;
use serde_json::Value;
use vllm_chat::multimodal::providers::ProviderSelection;

use super::parse_json;

/// Which multimodal processor a model uses.
#[derive(Clone, Debug, Default, Args, PartialEq, Eq, Deserialize)]
pub struct MmProcessorProviderArgs {
    /// Multimodal processor provider: `smg`, the built-in processors (the
    /// default), or a provider this build registers. A provider that cannot
    /// serve the model fails startup.
    #[arg(long, env = "VLLM_MM_PROCESSOR_PROVIDER", value_name = "NAME")]
    #[serde(default)]
    pub mm_processor_provider: Option<String>,

    /// Options for the selected provider, as JSON.
    #[arg(
        long,
        env = "VLLM_MM_PROCESSOR_CONFIG",
        value_parser = parse_json::<Value>,
        value_name = "JSON"
    )]
    #[serde(default)]
    pub mm_processor_provider_config: Option<Value>,
}

impl MmProcessorProviderArgs {
    pub fn selection(&self) -> ProviderSelection {
        ProviderSelection {
            name: (self.mm_processor_provider.clone())
                .unwrap_or_else(|| ProviderSelection::SMG.to_owned()),
            options: self.mm_processor_provider_config.clone().unwrap_or_default(),
        }
    }
}
