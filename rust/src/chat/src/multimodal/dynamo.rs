// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Built-in "dynamo" provider: `dynamo-multimodal` fetches and decodes the
//! request's media and runs vLLM's Python processor; this module is the glue.

use dynamo_multimodal::{
    MmError,
    audio::decode as audio,
    content_hash_bytes,
    fetch::{FetchPolicy, MediaFetcher},
    image::decode::{DecodeLimits, decode_rgb_over_background},
    processor::DecodedMedia as CrateMedia,
    vllm_python::{
        AudioWaveformInput, EncodedVideoInput, MediaInput, RgbImageInput, VllmPreparedItem,
        VllmProcessorRequest, VllmPythonProcessor,
    },
};
use futures::{FutureExt, future::BoxFuture, future::try_join_all};
use std::{collections::HashMap, sync::Arc};
use vllm_engine_core_client::protocol::{
    dtype::ModelDtype,
    multimodal::{MmFeatureSpec, MmFeatures, MmKwargsItem, MmModality, PlaceholderRange},
    tensor::WireTensor,
};

use super::providers::*;
use crate::error::{Error, Result, invalid_multimodal_input, multimodal};

/// vLLM's `ImageMediaIO` default `rgba_background_color`.
const IMAGE_BACKGROUND: [u8; 3] = [255; 3];

#[derive(Clone)]
struct PythonProvider {
    processor: VllmPythonProcessor,
    metadata: ProviderMetadata,
    fetch: MediaFetchPolicy,
    fetchers: HashMap<MmModality, Arc<MediaFetcher>>,
}

pub(super) struct DynamoFactory;

impl MultimodalProviderFactory for DynamoFactory {
    fn load(
        &self,
        context: ProviderLoadContext<'_>,
    ) -> Result<Option<Arc<dyn MultimodalProcessorProvider>>> {
        // TODO: pass these to the Python processor's `mm_processor_kwargs`.
        if !context.mm_processor_kwargs.is_empty() {
            return Err(multimodal!(
                "the dynamo provider does not take --mm-processor-kwargs yet"
            ));
        }
        let fetchers = fetchers(&context.fetch)?;
        let processor = VllmPythonProcessor::load(context.model_id, &context.options.to_string())
            .map_err(|e| multimodal!("{e}"))?;
        let meta = processor.metadata();
        // Only advertise converters implemented by the wrapper.
        let mut capabilities = HashMap::new();
        let mut placeholders = HashMap::new();
        for (name, limit) in &meta.capabilities {
            let modality = engine_modality(name)?;
            let marker = meta
                .placeholders
                .get(name)
                .ok_or_else(|| multimodal!("Missing render placeholder for {name}"))?;
            capabilities.insert(modality, *limit);
            placeholders.insert(modality, marker.clone());
        }
        if capabilities.is_empty() {
            return Err(multimodal!(
                "No implemented input modality supported by this wrapper"
            ));
        }
        let metadata = ProviderMetadata {
            capabilities,
            placeholders,
        };
        Ok(Some(Arc::new(PythonProvider {
            processor,
            metadata,
            fetch: context.fetch,
            fetchers,
        })))
    }
}

/// The frontend's fetch policy on one crate fetcher per modality, each with
/// that modality's size cap and timeout.
fn fetchers(policy: &MediaFetchPolicy) -> Result<HashMap<MmModality, Arc<MediaFetcher>>> {
    // TODO: serve `file:` URLs under `allowed_local_media_path`.
    if policy.allowed_local_media_path.is_some() {
        return Err(multimodal!(
            "dynamo provider does not serve local media files"
        ));
    }
    [MmModality::Image, MmModality::Video, MmModality::Audio]
        .into_iter()
        .map(|modality| {
            let fetcher = MediaFetcher::new(fetch_policy(policy, modality))
                .map_err(|e| multimodal!("{e}"))?;
            Ok((modality, Arc::new(fetcher)))
        })
        .collect()
}

/// vLLM's rules: any public host, IP literal or port; non-public addresses
/// only if allowed; the policy's allow-list, already normalized.
fn fetch_policy(policy: &MediaFetchPolicy, modality: MmModality) -> FetchPolicy {
    let mut fetch = FetchPolicy::with_internal_access(policy.allow_private_hosts);
    fetch.allow_direct_ip = true;
    fetch.allow_direct_port = true;
    fetch.allowed_media_domains =
        (policy.allowed_domains.clone()).map(|domains| domains.into_iter().collect());
    let timeout = match modality {
        MmModality::Video => policy.video_fetch_timeout,
        _ => policy.fetch_timeout,
    };
    fetch.timeout = Some(timeout).filter(|t| !t.is_zero());
    let max_bytes = policy.max_input_bytes(modality);
    fetch.max_bytes = max_bytes;
    fetch.max_data_url_bytes = usize::try_from(max_bytes).unwrap_or(usize::MAX);
    fetch
}

impl MultimodalProcessorProvider for PythonProvider {
    fn metadata(&self) -> &ProviderMetadata {
        &self.metadata
    }
    fn media_boundary(&self) -> MediaBoundary {
        MediaBoundary::Source
    }
    fn prepare<'a>(
        &'a self,
        request: ProviderRequest<'a>,
    ) -> BoxFuture<'a, Result<ProviderOutput>> {
        async move { self.prepare_sources(request).await }.boxed()
    }
}

impl PythonProvider {
    async fn prepare_sources(&self, request: ProviderRequest<'_>) -> Result<ProviderOutput> {
        let meta = self.processor.metadata();
        if request.dtype != ModelDtype::BFloat16 || meta.dtype != "torch.bfloat16" {
            return Err(multimodal!(
                "dynamo provider POC requires matching bfloat16 settings"
            ));
        }
        if request.max_model_len.is_some_and(|n| n != meta.max_model_len) {
            return Err(multimodal!("Provider/frontend context limits differ"));
        }
        let ProviderMedia::Sources(sources) = request.media else {
            return Err(multimodal!("dynamo provider expects media sources"));
        };
        // Fetch concurrently; decode and process on one blocking worker.
        let fetched = try_join_all(sources.into_iter().map(|item| self.fetch(item))).await?;
        let processor = self.processor.clone();
        let prompt = request.prompt_token_ids;
        tokio::task::spawn_blocking(move || -> Result<_> {
            let mut identities = HashMap::new();
            let mut media = Vec::with_capacity(fetched.len());
            for (item, bytes) in fetched {
                let identity = match &item.uuid {
                    Some(uuid) => format!("uuid:{uuid}"),
                    None => scoped(
                        format!("content:{:016x}", content_hash_bytes(&bytes)),
                        &item,
                    ),
                };
                identities.insert((item.modality, item.item_index), identity);
                media.push(OwnedMedia::decode(&item, bytes)?);
            }
            let inputs = media.iter().map(OwnedMedia::view).collect::<Vec<_>>();
            let output = processor
                .prepare(VllmProcessorRequest::new(&prompt, &inputs))
                .map_err(|e| classify("Python processor", e))?;
            Ok(ProviderOutput {
                prompt_token_ids: output.prompt_token_ids,
                features: build_features(output.items, identities)?,
            })
        })
        .await
        .map_err(|e| multimodal!("dynamo provider worker: {e}"))?
    }

    async fn fetch(&self, item: MediaSourceItem) -> Result<(MediaSourceItem, Vec<u8>)> {
        if item.max_long_side_pixel.is_some() {
            return Err(Error::UnsupportedMultimodalContent(
                "max_long_side_pixel for the Python processor",
            ));
        }
        let bytes = match &item.source {
            MediaSource::Bytes { data, .. } => {
                let max_bytes = self.fetch.max_input_bytes(item.modality);
                if data.len() as u64 > max_bytes {
                    return Err(invalid_multimodal_input!(
                        "{} input exceeds {max_bytes} bytes",
                        item.modality.as_str()
                    ));
                }
                data.clone()
            }
            MediaSource::Url(url) => self.fetchers[&item.modality]
                .fetch(url.clone())
                .await
                .map_err(|e| classify(&format!("{} fetch", item.modality.as_str()), e))?,
        };
        Ok((item, bytes))
    }
}

/// The crate's request faults (bad input, unsupported, over a limit) are the
/// client's; `Internal` (timeouts, DNS, decoder or Python faults) is ours.
fn classify(context: &str, error: MmError) -> Error {
    match error {
        MmError::Internal { .. } => multimodal!("{context}: {error}"),
        _ => invalid_multimodal_input!("{context}: {error}"),
    }
}

/// Content identity, scoped by every request option that changes the output.
fn scoped(identity: String, item: &MediaSourceItem) -> String {
    match item.fps {
        Some(fps) => format!("{identity}@fps={fps}"),
        None => identity,
    }
}

enum OwnedMedia {
    Image {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    Video {
        bytes: Vec<u8>,
        fps: Option<f64>,
    },
    Audio {
        samples: Vec<f32>,
        sample_rate: u32,
    },
}

impl OwnedMedia {
    /// vLLM Python's loaders: images EXIF-transposed and composited over the
    /// background; audio at its own rate, downmixed like `librosa.load`;
    /// video left encoded for the model's loader.
    fn decode(item: &MediaSourceItem, bytes: Vec<u8>) -> Result<Self> {
        let context = format!("{} decode", item.modality.as_str());
        let error = |e| classify(&context, e);
        Ok(match item.modality {
            MmModality::Image => {
                let (pixels, height, width) =
                    decode_rgb_over_background(&bytes, &DecodeLimits::default(), IMAGE_BACKGROUND)
                        .map_err(error)?;
                Self::Image {
                    width: u32::try_from(width).map_err(|_| multimodal!("image width"))?,
                    height: u32::try_from(height).map_err(|_| multimodal!("image height"))?,
                    pixels,
                }
            }
            MmModality::Video => Self::Video {
                bytes,
                fps: item.fps,
            },
            MmModality::Audio => {
                let CrateMedia::Audio {
                    samples,
                    sample_rate,
                    channels,
                } = audio::decode(&bytes, &audio::DecodeLimits::default()).map_err(error)?
                else {
                    return Err(multimodal!("audio decode returned non-audio media"));
                };
                Self::Audio {
                    samples: downmix(samples, channels),
                    sample_rate,
                }
            }
        })
    }

    fn view(&self) -> MediaInput<'_> {
        match self {
            Self::Image {
                width,
                height,
                pixels,
            } => MediaInput::Image(RgbImageInput {
                width: *width,
                height: *height,
                pixels,
            }),
            Self::Video { bytes, fps } => MediaInput::Video(EncodedVideoInput { bytes, fps: *fps }),
            Self::Audio {
                samples,
                sample_rate,
            } => MediaInput::Audio(AudioWaveformInput {
                samples,
                sample_rate: *sample_rate,
                channels: 1,
            }),
        }
    }
}

/// `librosa.to_mono`: the mean over channels of each frame.
fn downmix(samples: Vec<f32>, channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return samples;
    }
    samples
        .chunks_exact(channels as usize)
        .map(|frame| frame.iter().sum::<f32>() / f32::from(channels))
        .collect()
}

/// Result conversion preserves the Python processor's field layouts for each modality.
/// Identity association uses (modality, index), never output iteration order.
fn engine_modality(modality: &str) -> Result<MmModality> {
    match modality {
        "image" => Ok(MmModality::Image),
        "video" => Ok(MmModality::Video),
        "audio" => Ok(MmModality::Audio),
        _ => Err(multimodal!(
            "Unsupported engine output modality: {modality}"
        )),
    }
}

fn build_features(
    items: Vec<VllmPreparedItem>,
    mut identities: HashMap<(MmModality, usize), String>,
) -> Result<MmFeatures> {
    let mut features = Vec::with_capacity(items.len());
    for item in items {
        let modality = engine_modality(&item.modality)?;
        let identifier = identities.remove(&(modality, item.item_index)).ok_or_else(|| {
            multimodal!("Missing or duplicate source identity for processor output")
        })?;
        let data: MmKwargsItem = rmp_serde::from_slice(&item.kwargs_msgpack)
            .map_err(|e| multimodal!("Python kwargs conversion: {e}"))?;
        let is_embed = item
            .is_embed
            .map(|v| WireTensor::from_bool(vec![v.len()], v))
            .transpose()
            .map_err(|e| multimodal!("Embedding mask: {e}"))?;
        features.push(MmFeatureSpec {
            data: Some(data),
            modality,
            identifier: identifier.clone(),
            mm_hash: Some(identifier),
            mm_position: PlaceholderRange {
                offset: item.offset,
                length: item.length,
                is_embed,
            },
            is_metadata_only: false,
        });
    }
    if !identities.is_empty() {
        return Err(multimodal!("Processor omitted source identities"));
    }
    Ok(features)
}

#[cfg(test)]
#[path = "dynamo_tests.rs"]
mod tests;
