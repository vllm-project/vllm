// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal processor providers: the extension point that lets a model use
//! a processor other than the built-in SMG one. A provider is Rust code linked
//! into the binary and registered in the [`MultimodalRegistry`] before any
//! model loads; `--mm-processor-provider` selects one by name.
//!
//! [`MultimodalRegistry`]: super::MultimodalRegistry

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures::future::BoxFuture;
pub use llm_multimodal::{FrameSampling, TransparencyPolicy};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmModality};
use vllm_text::tokenizer::DynTokenizer;

pub use super::decoded_media::{
    DecodedAudio, DecodedMedia, DecodedMediaItem, DecodedVideo, DecodedVideoFrame,
};
use super::{MediaAccess, MmLimitPerPrompt, MultimodalConfigFiles};
use crate::error::Result;

/// What a loaded provider serves.
#[derive(Clone, Debug, Default)]
pub struct ProviderMetadata {
    /// Modalities this provider processes. Missing means unsupported; `None`
    /// means the provider imposes no per-prompt count of its own.
    pub capabilities: HashMap<MmModality, Option<usize>>,
    /// The rendered placeholder per modality.
    pub placeholders: HashMap<MmModality, String>,
}

/// How the shared loader decodes media for a [`MediaBoundary::Decoded`]
/// provider.
#[derive(Clone, Copy, Debug)]
pub struct MediaLoadingPolicy {
    pub image_transparency: TransparencyPolicy,
    /// Frame sampling and the default sample rate; `None` keeps the loader's
    /// defaults.
    pub video_sampling: Option<(FrameSampling, Option<f64>)>,
}

impl Default for MediaLoadingPolicy {
    fn default() -> Self {
        Self {
            image_transparency: TransparencyPolicy::CompositeOverWhite,
            video_sampling: None,
        }
    }
}

/// Where the frontend hands media to the provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MediaBoundary {
    /// The shared loader fetches and decodes under `media_policy`.
    #[default]
    Decoded,
    /// The provider fetches and decodes, enforcing
    /// [`ProviderLoadContext::fetch`].
    Source,
}

/// The frontend's media fetch policy, which a [`MediaBoundary::Source`]
/// provider must enforce itself.
#[derive(Clone, Debug)]
pub struct MediaFetchPolicy {
    /// Hosts media URLs may name, every redirect hop included; `None` is any
    /// public host.
    pub allowed_domains: Option<Vec<String>>,
    /// Loopback, link-local and private addresses.
    pub allow_private_hosts: bool,
    /// Directory whose files `file:` URLs may name; `None` refuses them.
    pub allowed_local_media_path: Option<PathBuf>,
    pub fetch_timeout: Duration,
    pub video_fetch_timeout: Duration,
}

impl MediaFetchPolicy {
    /// The policy the shared loader applies for `access`.
    pub(super) fn new(access: &MediaAccess) -> Self {
        // Hosts the operator listed may be private or loopback, as in Python.
        let allowed_domains =
            llm_multimodal::effective_allowed_domains(access.allowed_domains.as_deref());
        let config = llm_multimodal::MediaConnectorConfig::default();
        Self {
            allow_private_hosts: allowed_domains.is_some(),
            allowed_domains,
            allowed_local_media_path: access.allowed_local_media_path.clone(),
            fetch_timeout: config.fetch_timeout,
            video_fetch_timeout: config.video_fetch_timeout,
        }
    }

    /// The shared loader's size cap, in bytes, for one fetched or inline
    /// input of `modality`.
    pub fn max_input_bytes(&self, modality: MmModality) -> u64 {
        use llm_multimodal::media::{
            audio_max_input_bytes, image_max_input_bytes, video_max_input_bytes,
        };
        (match modality {
            MmModality::Image => image_max_input_bytes(),
            MmModality::Video => video_max_input_bytes(),
            MmModality::Audio => audio_max_input_bytes(),
        }) as u64
    }
}

/// One media item as the request gave it, for a [`MediaBoundary::Source`]
/// provider.
#[derive(Clone, Debug)]
pub struct MediaSourceItem {
    pub modality: MmModality,
    /// Index within this modality, independent of interleaved request order.
    pub item_index: usize,
    /// The client's UUID; a video's is already scoped by its `fps`.
    pub uuid: Option<String>,
    pub source: MediaSource,
    /// The video's requested sample rate.
    pub fps: Option<f64>,
    pub max_long_side_pixel: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum MediaSource {
    /// An `http(s):`, `data:` or `file:` URL, not yet fetched or checked.
    Url(String),
    Bytes {
        data: Vec<u8>,
        mime_type: Option<String>,
    },
}

/// The request's media in the form the provider's [`MediaBoundary`] asks for.
#[derive(Debug)]
pub enum ProviderMedia<'a> {
    /// Decoded by the shared loader and borrowed for the call.
    Decoded(Vec<DecodedMediaItem<'a>>),
    Sources(Vec<MediaSourceItem>),
}

/// One request's processor input.
pub struct ProviderRequest<'a> {
    /// The prompt with one unexpanded placeholder per media item.
    pub prompt_token_ids: Vec<u32>,
    pub media: ProviderMedia<'a>,
    pub dtype: ModelDtype,
    pub max_model_len: Option<usize>,
}

/// Engine-ready results for every media item of a request, one feature per
/// item.
// TODO: return per-item kwargs and placeholders and let the frontend stamp
// cache identities, as the RFC's contract describes.
pub struct ProviderOutput {
    pub prompt_token_ids: Vec<u32>,
    pub features: MmFeatures,
}

/// A loaded multimodal processor for one model.
pub trait MultimodalProcessorProvider: Send + Sync {
    fn metadata(&self) -> &ProviderMetadata;

    fn media_boundary(&self) -> MediaBoundary {
        MediaBoundary::Decoded
    }

    fn media_policy(&self) -> MediaLoadingPolicy {
        MediaLoadingPolicy::default()
    }

    /// Process one request. CPU-heavy work belongs on a blocking worker;
    /// dropping the future cancels the request.
    fn prepare<'a>(&'a self, request: ProviderRequest<'a>)
    -> BoxFuture<'a, Result<ProviderOutput>>;
}

/// What a factory may read while loading a provider for one model.
pub struct ProviderLoadContext<'a> {
    pub model_id: &'a str,
    pub model_type: Option<&'a str>,
    pub model_config: &'a Value,
    pub files: MultimodalConfigFiles<'a>,
    pub tokenizer: DynTokenizer,
    pub limits: &'a MmLimitPerPrompt,
    pub mm_processor_kwargs: &'a HashMap<String, Value>,
    pub fetch: MediaFetchPolicy,
    /// `--mm-processor-provider-config`.
    pub options: &'a Value,
}

/// Creates a provider when a model loads.
pub trait MultimodalProviderFactory: Send + Sync {
    /// The provider for this model, or `None` when it cannot serve it.
    fn load(
        &self,
        context: ProviderLoadContext<'_>,
    ) -> Result<Option<Arc<dyn MultimodalProcessorProvider>>>;
}

/// The multimodal processor a model uses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderSelection {
    pub name: String,
    pub options: Value,
}

impl ProviderSelection {
    /// The built-in SMG processors.
    pub const SMG: &'static str = "smg";

    pub fn is_smg(&self) -> bool {
        self.name == Self::SMG
    }
}

impl Default for ProviderSelection {
    fn default() -> Self {
        Self {
            name: Self::SMG.to_owned(),
            options: Value::Null,
        }
    }
}
