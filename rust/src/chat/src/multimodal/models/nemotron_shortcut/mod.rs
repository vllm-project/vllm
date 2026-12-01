// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Nemotron Shortcut image/video transforms and ragged engine payloads.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use image::DynamicImage;
use itertools::izip;
use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::{
    ImageFrame, Modality, ModelMetadata, ModelProcessorSpec, PreprocessedEncoderInputs,
    PromptReplacement, TokenId, VideoClip,
};
use rayon::prelude::*;
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::Instrument;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmKwargValue, MmKwargsItem,
};

use crate::error::{Result, bail_multimodal, multimodal};
use crate::multimodal::{MultimodalModelContext, PreparedItem};

mod resize;
#[cfg(test)]
mod tests;

/// Share a CPU budget across clips instead of multiplying workers per request.
fn video_resize_pool() -> Result<&'static rayon::ThreadPool> {
    static POOL: OnceLock<std::result::Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>> =
        OnceLock::new();
    POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("shortcut-video-{i}"))
            .build()
    })
    .as_ref()
    .map_err(|error| multimodal!("could not create video resize workers: {error}"))
}

fn video_requests() -> &'static Arc<AtomicUsize> {
    static REQUESTS: OnceLock<Arc<AtomicUsize>> = OnceLock::new();
    REQUESTS.get_or_init(|| Arc::new(AtomicUsize::new(0)))
}

/// Scheduling hint held across preprocessing and GPU serving, including sampling children.
#[derive(Clone)]
pub(crate) struct VideoRequestWork {
    _lease: Arc<VideoRequestLease>,
}

struct VideoRequestLease {
    requests: Arc<AtomicUsize>,
}

impl VideoRequestWork {
    fn enter(requests: Arc<AtomicUsize>) -> Self {
        requests.fetch_add(1, Ordering::Relaxed);
        Self {
            _lease: Arc::new(VideoRequestLease { requests }),
        }
    }

    pub(crate) fn hold_stream(
        &self,
        stream: impl futures::Stream<Item = Result<crate::ChatEvent>> + Send + 'static,
    ) -> futures::stream::BoxStream<'static, Result<crate::ChatEvent>> {
        use futures::StreamExt as _;
        futures::stream::unfold(
            (Box::pin(stream), Some(self.clone())),
            |(mut stream, mut work)| async move {
                let event = stream.next().await?;
                if matches!(&event, Ok(crate::ChatEvent::Done { .. }) | Err(_)) {
                    work.take();
                }
                Some((event, (stream, work)))
            },
        )
        .boxed()
    }
}

impl Drop for VideoRequestLease {
    fn drop(&mut self) {
        self.requests.fetch_sub(1, Ordering::Relaxed);
    }
}

pub(in crate::multimodal) fn track_video_request(
    messages: &[crate::ChatMessage],
) -> Option<VideoRequestWork> {
    let has_video = messages.iter().any(|message| {
        let content = match message {
            crate::ChatMessage::System { content }
            | crate::ChatMessage::Developer { content, .. }
            | crate::ChatMessage::User { content }
            | crate::ChatMessage::ToolResponse { content, .. }
            | crate::ChatMessage::Custom { content, .. } => content,
            crate::ChatMessage::Assistant { .. } => return false,
        };
        matches!(content, crate::ChatContent::Parts(parts)
            if parts.iter().any(|part| matches!(part, crate::ChatContentPart::VideoUrl { .. })))
    });
    has_video.then(|| VideoRequestWork::enter(Arc::clone(video_requests())))
}

struct VideoWorkBudget {
    permits: Arc<Semaphore>,
    capacity: usize,
    parallelism: usize,
}

impl VideoWorkBudget {
    fn new(capacity: usize, parallelism: usize) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(capacity)),
            capacity,
            parallelism,
        }
    }

    async fn acquire(self: &Arc<Self>) -> Result<VideoWorkPermit> {
        let permit = Arc::clone(&self.permits)
            .acquire_owned()
            .await
            .map_err(|error| multimodal!("video preprocessing budget closed: {error}"))?;
        Ok(VideoWorkPermit {
            budget: Arc::clone(self),
            _permit: Arc::new(permit),
        })
    }
}

/// One admitted video, including decoded buffers and uncancellable blocking work.
#[derive(Clone)]
pub(in crate::multimodal) struct VideoWorkPermit {
    budget: Arc<VideoWorkBudget>,
    _permit: Arc<OwnedSemaphorePermit>,
}

impl VideoWorkPermit {
    pub(in crate::multimodal) async fn acquire() -> Result<Self> {
        static BUDGET: OnceLock<Arc<VideoWorkBudget>> = OnceLock::new();
        let workers = video_resize_pool()?.current_num_threads();
        let capacity = workers.min(4);
        BUDGET
            .get_or_init(|| Arc::new(VideoWorkBudget::new(capacity, workers)))
            .acquire()
            .await
    }

    pub(in crate::multimodal) fn parallel_frames(&self, temporal_patch_size: usize) -> usize {
        let active_cpu = self.budget.capacity - self.budget.permits.available_permits();
        let active = active_cpu.max(video_requests().load(Ordering::Relaxed));
        // Temporal merging halves GPU work at T=2 while every source frame
        // still needs CPU processing. Share the fixed pool across live videos.
        (self.budget.parallelism * temporal_patch_size / active.max(1)).max(1)
    }

    /// Keep the admission until native/blocking work ends even if its caller cancels.
    pub(in crate::multimodal) async fn run<T: Send + 'static>(
        &self,
        work: impl Future<Output = Result<T>> + Send + 'static,
    ) -> Result<T> {
        let permit = self.clone();
        tokio::spawn(
            // If the caller cancelled, discard decoded buffers before releasing
            // admission when Tokio drops the detached task's result.
            async move { (work.await, permit) }.instrument(tracing::Span::current()),
        )
        .await
        .map_err(|error| multimodal!("video preprocessing task failed: {error}"))?
        .0
    }
}

pub(in crate::multimodal) static SPEC: Spec = Spec;

pub(in crate::multimodal) fn validate_video_count(count: usize) -> Result<()> {
    if count > 1 {
        return Err(crate::error::Error::MmLimitExceeded {
            modality: "video".to_owned(),
            limit: 1,
        });
    }
    if count == 0 {
        bail_multimodal!("Nemotron4 requires one video");
    }
    Ok(())
}
pub(in crate::multimodal) struct Spec;

/// Where the resolved media-token spellings live in the model config the spec reads.
const MEDIA_TOKENS_KEY: &str = "__vllm_rs_nemotron4_media_tokens";

/// Default media token spellings for checkpoints that do not name them.
const LEGACY_IMAGE_TOKENS: [(&str, &str); 3] = [
    ("image_token", "<img>"),
    ("image_break_token", "<image_break>"),
    ("image_end_token", "</img>"),
];
const VIDEO_TOKENS: [&str; 2] = ["<nemo:video>", "<video>"];

/// Resolve media token spellings and record them in `config` for the spec: each named by
/// `processor_config.json`, else `tokenizer_config.json`; an unnamed image token is the token with
/// config.json's `image_token_id`, unnamed break and end tokens keep their old names, and an
/// video marker uses a dedicated video token when available, else an image-break
/// sentinel that is replaced before the prompt reaches the engine.
pub(in crate::multimodal) fn resolve_media_tokens(
    config: &mut Value,
    processor_config: Option<&std::path::Path>,
    tokenizer_config: Option<&std::path::Path>,
    tokenizer: &dyn vllm_text::tokenizer::Tokenizer,
) -> Result<()> {
    let read = |path: Option<&std::path::Path>| -> Value {
        path.and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| vllm_tokenizer::parse_checkpoint_json(&t).ok())
            .unwrap_or(Value::Null)
    };
    let sources = [read(processor_config), read(tokenizer_config)];
    let named = |key: &str| -> Option<String> {
        sources.iter().find_map(|c| {
            let v = c.get(key)?;
            v.as_str()
                .or_else(|| v.get("content").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
    };
    let mut tokens = serde_json::Map::new();
    let mut missing = Vec::new();
    for (key, legacy) in LEGACY_IMAGE_TOKENS {
        let spelling = match named(key) {
            Some(name) => name,
            None if key == "image_token" => config
                .get("image_token_id")
                .and_then(Value::as_u64)
                .and_then(|id| tokenizer.id_to_token(id as u32))
                .unwrap_or_else(|| legacy.to_owned()),
            None => legacy.to_owned(),
        };
        if tokenizer.token_to_id(&spelling).is_none() {
            missing.push(format!("{key}={spelling:?}"));
        }
        tokens.insert(key.to_owned(), Value::String(spelling));
    }
    if !missing.is_empty() {
        bail_multimodal!(
            "Nemotron4: the tokenizer has no {}. Name the tokenizer's image tokens in \
             processor_config.json.",
            missing.join(", ")
        );
    }
    // Legacy `<video>` is ordinary text in some tokenizers. Use a special marker
    // already present in the vocabulary so adjacent chat text cannot merge it away.
    let video = VIDEO_TOKENS
        .iter()
        .find(|token| tokenizer.token_to_id(token).is_some())
        .copied()
        .map(str::to_owned)
        .unwrap_or_else(|| tokens["image_break_token"].as_str().unwrap().to_owned());
    tokens.insert("video_token".to_owned(), Value::String(video));
    if let Value::Object(c) = config {
        c.insert(MEDIA_TOKENS_KEY.to_owned(), Value::Object(tokens));
    }
    Ok(())
}

/// A resolved media token's spelling (the legacy one when the config was not resolved).
fn media_token(metadata: &ModelMetadata, key: &str) -> String {
    metadata
        .config
        .get(MEDIA_TOKENS_KEY)
        .and_then(|t| t.get(key))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            match key {
                "image_token" => "<img>",
                "image_break_token" => "<image_break>",
                "image_end_token" => "</img>",
                _ => "<video>",
            }
            .to_owned()
        })
}

impl ModelProcessorSpec for Spec {
    fn name(&self) -> &'static str {
        "nemotron4"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata.config_model_type() == Some("nemotron4")
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(media_token(metadata, "image_token"))
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.token_id(&media_token(metadata, "image_token"))
    }

    fn placeholder_token_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Image => self.placeholder_token(metadata),
            Modality::Video => Ok(media_token(metadata, "video_token")),
            _ => Err(ModelRegistryError::UnsupportedModality {
                spec: self.name(),
                modality,
            }),
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        self.placeholder_token_for(metadata, modality)?;
        self.placeholder_token_id(metadata)
    }

    fn rendered_marker_for(&self, modality: Modality) -> Option<&'static str> {
        match modality {
            Modality::Image => Some("<image>"),
            Modality::Video => Some("<video>"),
            _ => None,
        }
    }

    fn video_frame_sampling(&self) -> llm_multimodal::FrameSampling {
        llm_multimodal::FrameSampling::UpTo { max_frames: 32 }
    }

    fn modality_limits(&self, _: &ModelMetadata) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([
            (Modality::Image, usize::MAX),
            (Modality::Video, 1),
        ]))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let patch = metadata.config_u32(&["vision_config", "patch_size"]).unwrap_or(14);
        let merge = metadata.config_u32(&["spatial_merge_size"]).unwrap_or(2);
        let multiple = patch.checked_mul(merge).filter(|&value| value > 0).ok_or_else(|| {
            ModelRegistryError::MissingConfigField {
                field: "positive vision patch_size * spatial_merge_size".to_owned(),
            }
        })?;
        let tokens = ImageTokens::new(metadata)?;
        Ok(preprocessed
            .item_sizes
            .iter()
            .map(|&(height, width)| {
                replacement(
                    Modality::Image,
                    &tokens.marker,
                    tokens.for_image(height as usize, width as usize, multiple as usize),
                )
            })
            .collect())
    }
}

struct ImageTokens {
    /// The image placeholder's spelling.
    marker: String,
    image: TokenId,
    row_end: TokenId,
    end: TokenId,
}

impl ImageTokens {
    fn new(metadata: &ModelMetadata) -> RegistryResult<Self> {
        let marker = media_token(metadata, "image_token");
        Ok(Self {
            image: metadata.token_id(&marker)?,
            row_end: metadata.token_id(&media_token(metadata, "image_break_token"))?,
            end: metadata.token_id(&media_token(metadata, "image_end_token"))?,
            marker,
        })
    }

    fn for_image(&self, height: usize, width: usize, multiple: usize) -> Vec<TokenId> {
        let rows = height / multiple;
        let cols = width / multiple;
        let mut result = Vec::with_capacity(rows * (cols + 1));
        for row in 0..rows {
            result.extend(std::iter::repeat_n(self.image, cols));
            result.push(if row + 1 == rows {
                self.end
            } else {
                self.row_end
            });
        }
        result
    }
}

fn replacement(modality: Modality, marker: &str, tokens: Vec<TokenId>) -> PromptReplacement {
    PromptReplacement::sequence(modality, marker, tokens)
}

#[derive(Clone)]
pub(in crate::multimodal) struct Processor {
    multiple: usize,
    longest_edge: usize,
    patch: usize,
    merge: usize,
    temporal_patch_size: usize,
    video_target_patches: usize,
    video_keep_aspect: bool,
    mean: [f32; 3],
    std: [f32; 3],
    rescale_divisor: f32,
    do_resize: bool,
    do_normalize: bool,
    do_rescale: bool,
}

struct Pixels {
    values: Vec<f32>,
    height: usize,
    width: usize,
}

impl Pixels {
    fn into_wire(self, dtype: ModelDtype) -> Result<MmKwargValue> {
        use vllm_engine_core_client::protocol::tensor::WireTensor;
        let shape = vec![3, self.height, self.width];
        let tensor = match dtype {
            ModelDtype::Float32 => WireTensor::from_f32(shape, self.values),
            ModelDtype::Float16 => WireTensor::from_f16(
                shape,
                self.values.into_iter().map(half::f16::from_f32).collect(),
            ),
            ModelDtype::BFloat16 => WireTensor::from_bf16(
                shape,
                self.values.into_iter().map(half::bf16::from_f32).collect(),
            ),
        }
        .map_err(crate::error::Error::Multimodal)?;
        Ok(MmKwargValue::Tensor(tensor))
    }
}

impl Processor {
    pub(in crate::multimodal) fn new(
        config: &Value,
        preprocessor: &llm_multimodal::PreProcessorConfig,
    ) -> Result<Self> {
        let patch = config
            .pointer("/vision_config/patch_size")
            .and_then(Value::as_u64)
            .unwrap_or(14) as usize;
        let merge = config.get("spatial_merge_size").and_then(Value::as_u64).unwrap_or(2) as usize;
        let multiple = patch.checked_mul(merge).filter(|&n| n > 0).ok_or_else(|| {
            multimodal!("vision patch_size and spatial_merge_size must be positive")
        })?;
        let longest_edge = preprocessor
            .size
            .as_ref()
            .and_then(|s| s.get("longest_edge"))
            .copied()
            .unwrap_or(1036) as usize;
        if longest_edge == 0 {
            bail_multimodal!("size.longest_edge must be positive");
        }
        let temporal_patch_size =
            match config.get("video_temporal_patch_size").filter(|v| !v.is_null()) {
                None => 1,
                Some(value) => value
                    .as_u64()
                    .filter(|&n| n == 1 || n == 2)
                    .ok_or_else(|| multimodal!("video_temporal_patch_size must be 1 or 2"))?
                    as usize,
            };
        if temporal_patch_size > 1
            && config.get("separate_video_embedder").is_some_and(|v| !v.is_null() && v != true)
        {
            bail_multimodal!("T=2 video requires separate_video_embedder=true");
        }
        let target = match config.get("video_target_num_patches").filter(|v| !v.is_null()) {
            None => 1024,
            Some(value) => value
                .as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| multimodal!("video_target_num_patches must be positive"))?
                as usize,
        };
        let keep_aspect = match config.get("video_maintain_aspect_ratio").filter(|v| !v.is_null()) {
            None => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| multimodal!("video_maintain_aspect_ratio must be boolean"))?,
        };
        if !keep_aspect && target.isqrt().pow(2) != target {
            bail_multimodal!("video_target_num_patches must be square");
        }
        let stats = |value: &Option<Vec<f64>>, default: [f32; 3]| -> Result<[f32; 3]> {
            match value {
                None => Ok(default),
                Some(v) if v.len() == 3 && v.iter().all(|n| n.is_finite()) => {
                    Ok([v[0] as f32, v[1] as f32, v[2] as f32])
                }
                _ => Err(multimodal!(
                    "image_mean and image_std must contain three finite values"
                )),
            }
        };
        let mean = stats(
            &preprocessor.image_mean,
            [0.48145466, 0.4578275, 0.40821073],
        )?;
        let std = stats(&preprocessor.image_std, [0.26862954, 0.2613026, 0.2757771])?;
        if std.contains(&0.0) {
            bail_multimodal!("image_std must be nonzero");
        }
        Ok(Self {
            multiple,
            longest_edge,
            patch,
            merge,
            temporal_patch_size,
            video_target_patches: target,
            video_keep_aspect: keep_aspect,
            mean,
            std,
            rescale_divisor: (1.0 / preprocessor.rescale_factor.unwrap_or(1.0 / 255.0)) as f32,
            do_resize: preprocessor.do_resize.unwrap_or(true),
            do_normalize: preprocessor.do_normalize.unwrap_or(true),
            do_rescale: preprocessor.do_rescale.unwrap_or(true),
        })
    }

    /// Match Nemotron4ImageProcessor: FP32 rescaling precedes OpenCV area resizing.
    fn preprocess(&self, image: &DynamicImage, video: bool) -> Result<Pixels> {
        if let Some(image) = image.as_rgb8() {
            return self.preprocess_rgb(
                image.as_raw(),
                image.height() as usize,
                image.width() as usize,
                video,
            );
        }
        let rgba = image.to_rgba8();
        let rgb: Vec<_> = rgba
            .pixels()
            .flat_map(|pixel| {
                let alpha = u32::from(pixel[3]);
                pixel.0[..3].iter().map(move |&channel| {
                    ((u32::from(channel) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
                })
            })
            .collect();
        self.preprocess_rgb(&rgb, image.height() as usize, image.width() as usize, video)
    }

    fn preprocess_rgb(
        &self,
        rgb: &[u8],
        source_height: usize,
        source_width: usize,
        video: bool,
    ) -> Result<Pixels> {
        if source_width == 0 || source_height == 0 {
            bail_multimodal!("Nemotron4 cannot preprocess an empty image");
        }
        if source_width
            .checked_mul(source_height)
            .and_then(|n| n.checked_mul(3))
            .is_none_or(|len| len > rgb.len())
        {
            bail_multimodal!("Nemotron4 RGB frame buffer is too small for its dimensions");
        }
        let (height, width) = if video {
            self.video_size(source_height, source_width)?
        } else if self.do_resize {
            resize::output_size(
                source_height,
                source_width,
                self.longest_edge,
                self.multiple,
            )
        } else {
            (source_height, source_width)
        };
        if height == 0 || width == 0 {
            bail_multimodal!("Nemotron4 resized image has an empty dimension");
        }
        if height % self.multiple != 0 || width % self.multiple != 0 {
            bail_multimodal!(
                "Nemotron4 resized image dimensions must be divisible by vision patch_size * spatial_merge_size"
            );
        }
        let pixels = resize::area_rgb(
            rgb,
            source_height,
            source_width,
            height,
            width,
            (video || self.do_rescale).then_some(self.rescale_divisor),
        );
        let size = height * width;
        let mut values = vec![0.0; 3 * size];
        let (red, rest) = values.split_at_mut(size);
        let (green, blue) = rest.split_at_mut(size);
        if video || self.do_normalize {
            for (r, g, b, pixel) in izip!(red, green, blue, pixels.chunks_exact(3)) {
                *r = (pixel[0] - self.mean[0]) / self.std[0];
                *g = (pixel[1] - self.mean[1]) / self.std[1];
                *b = (pixel[2] - self.mean[2]) / self.std[2];
            }
        } else {
            for (r, g, b, pixel) in izip!(red, green, blue, pixels.chunks_exact(3)) {
                *r = pixel[0];
                *g = pixel[1];
                *b = pixel[2];
            }
        }
        Ok(Pixels {
            values,
            height,
            width,
        })
    }

    pub(in crate::multimodal) async fn prepare_images(
        &self,
        frames: Vec<Arc<ImageFrame>>,
        mm_hashes: Vec<String>,
        context: &MultimodalModelContext,
        dtype: ModelDtype,
    ) -> Result<(Vec<PromptReplacement>, Vec<PreparedItem>)> {
        if frames.len() != mm_hashes.len() {
            bail_multimodal!("Nemotron4 image hash count does not match the image count");
        }
        let processor = self.clone();
        let processed = tokio::task::spawn_blocking(move || {
            frames
                .into_iter()
                .map(|frame| {
                    let pixels = processor.preprocess(frame.image()?, false)?;
                    Ok((
                        (pixels.height, pixels.width),
                        pixels.into_wire(dtype)?,
                        frame.hash.clone(),
                    ))
                })
                .collect::<Result<Vec<_>>>()
        })
        .await
        .map_err(|error| multimodal!("Nemotron4 image preprocessing task failed: {error}"))??;
        let tokens = ImageTokens::new(&context.metadata())?;
        let mut replacements = Vec::with_capacity(processed.len());
        let mut items = Vec::with_capacity(processed.len());
        for (((height, width), pixels, _hash), mm_hash) in izip!(processed, mm_hashes) {
            replacements.push(replacement(
                Modality::Image,
                &tokens.marker,
                tokens.for_image(height, width, self.multiple),
            ));
            items.push(item("pixel_values", pixels, mm_hash));
        }
        Ok((replacements, items))
    }

    pub(in crate::multimodal) async fn prepare_video(
        &self,
        clip: Arc<VideoClip>,
        mm_hash: String,
        context: &MultimodalModelContext,
        dtype: ModelDtype,
        work: Option<VideoWorkPermit>,
    ) -> Result<(PromptReplacement, PreparedItem)> {
        let processor = self.clone();
        let processed = tokio::task::spawn_blocking(move || {
            // Tuple fields drop in order: free decoded buffers before releasing
            // admission, including when the HTTP waiter has already cancelled.
            let video_work = (clip, work);
            let clip = &video_work.0;
            let parallel_frames = video_work.1.as_ref().map_or(usize::MAX, |work| {
                work.parallel_frames(processor.temporal_patch_size)
            });
            let rgb_frames = clip
                .rgb_video()
                .map(|video| video.frame_refs())
                .transpose()
                .map_err(|error| multimodal!("{error}"))?;
            let frame_count = rgb_frames.as_ref().map_or_else(|| clip.frames().len(), Vec::len);
            if frame_count == 0 {
                bail_multimodal!("Nemotron Shortcut requires at least one video frame");
            }
            let t = processor.temporal_patch_size;
            let count = (frame_count.min(16) / t * t).max(frame_count.min(t));
            let mut indices: Vec<_> = (0..count)
                .map(|i| {
                    if count == 1 {
                        0
                    } else {
                        i * (frame_count - 1) / (count - 1)
                    }
                })
                .collect();
            while !indices.len().is_multiple_of(t) {
                indices.push(*indices.last().unwrap());
            }
            let process_frame = |i: usize| {
                let time = clip
                    .sampling
                    .as_ref()
                    .and_then(|s| s.frame_indices.get(i).map(|&n| n as f64 / s.source_fps))
                    .unwrap_or(i as f64);
                let pixels = if let Some(frames) = &rgb_frames {
                    let frame = &frames[i];
                    processor.preprocess_rgb(
                        frame.data,
                        frame.height as usize,
                        frame.width as usize,
                        true,
                    )?
                } else {
                    processor.preprocess(&clip.frames()[i], true)?
                };
                Ok((
                    (pixels.height, pixels.width),
                    pixels.into_wire(dtype)?,
                    time,
                ))
            };
            if indices.len() == 1 {
                indices.into_iter().map(process_frame).collect::<Result<Vec<_>>>()
            } else {
                let pool = video_resize_pool()?;
                let jobs = parallel_frames.min(pool.current_num_threads()).min(indices.len());
                // At load, keep each clip on one worker instead of interleaving its frames
                // with other clips. Indexed groups retain temporal order and padding.
                let groups = pool.install(|| {
                    (0..jobs)
                        .into_par_iter()
                        .map(|job| {
                            indices[job * indices.len() / jobs..(job + 1) * indices.len() / jobs]
                                .iter()
                                .copied()
                                .map(process_frame)
                                .collect::<Result<Vec<_>>>()
                        })
                        .collect::<Result<Vec<_>>>()
                })?;
                Ok(groups.into_iter().flatten().collect())
            }
        })
        .await
        .map_err(|error| multimodal!("video preprocessing task failed: {error}"))??;
        let tokens = ImageTokens::new(&context.metadata())?;
        let t = self.temporal_patch_size;
        let times: Vec<_> = processed.iter().map(|(_, _, time)| *time).collect();
        let mut prompt = Vec::new();
        for (i, group) in processed.chunks(t).enumerate() {
            let labels = group
                .iter()
                .enumerate()
                .map(|(offset, (_, _, time))| {
                    let label = if offset == 0 { "Frame" } else { "frame" };
                    format!(
                        "{label} {} sampled at {time:.2} seconds",
                        i * t + offset + 1
                    )
                })
                .collect::<Vec<_>>()
                .join(" and ");
            let prefix = format!(
                "{}{labels}: ",
                if i == 0 { "This is a video:\n" } else { "\n" }
            );
            prompt.extend(
                context.tokenizer().encode(&prefix, false)?.into_iter().map(|n| n as TokenId),
            );
            let (height, width) = group[0].0;
            if group.iter().any(|(size, _, _)| *size != (height, width)) {
                bail_multimodal!("all frames of a tubelet must have one shape");
            }
            prompt.extend(tokens.for_image(height, width, self.multiple));
        }
        prompt.extend(context.tokenizer().encode("\n", false)?.into_iter().map(|n| n as TokenId));
        let pixels = processed.into_iter().map(|(_, pixels, _)| pixels).collect();
        let mut item = item("pixel_values_videos", MmKwargValue::List(pixels), mm_hash);
        let timestamps = vllm_engine_core_client::protocol::tensor::WireTensor::from_raw(
            vllm_engine_core_client::protocol::dtype::TensorDtype::F64,
            vec![times.len()],
            times.into_iter().flat_map(f64::to_ne_bytes).collect(),
        );
        item.data.insert(
            "video_timestamps".to_owned(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(timestamps)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        );
        Ok((
            replacement(
                Modality::Video,
                &media_token(&context.metadata(), "video_token"),
                prompt,
            ),
            item,
        ))
    }

    fn video_size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let side = (self.video_target_patches.isqrt() / self.merge * self.merge).max(self.merge);
        let (h, w) = if self.video_keep_aspect {
            let aspect = width as f64 / height.max(1) as f64;
            let h = ((self.video_target_patches as f64 / aspect).sqrt().round_ties_even() as usize)
                .max(1);
            let w = ((self.video_target_patches as f64 * aspect).sqrt().round_ties_even() as usize)
                .max(1);
            let up_h = h.div_ceil(self.merge) * self.merge;
            let up_w = w.div_ceil(self.merge) * self.merge;
            if up_h * up_w <= self.video_target_patches {
                (up_h, up_w)
            } else {
                (
                    (h / self.merge * self.merge).max(self.merge),
                    (w / self.merge * self.merge).max(self.merge),
                )
            }
        } else {
            (side, side)
        };
        let profile_side = if self.video_keep_aspect {
            let rounded = (self.video_target_patches as f64).sqrt().round_ties_even() as usize;
            let up = rounded.div_ceil(self.merge) * self.merge;
            if up * up <= self.video_target_patches {
                up
            } else {
                (rounded / self.merge * self.merge).max(self.merge)
            }
        } else {
            side
        };
        if h * w > profile_side * profile_side {
            bail_multimodal!("Video aspect ratio exceeds the profiled frame patch budget");
        }
        Ok((h * self.patch, w * self.patch))
    }
}

fn item(key: &str, value: MmKwargValue, mm_hash: String) -> PreparedItem {
    let data = MmKwargsItem::from([(
        key.to_owned(),
        MmFieldElem {
            data: Some(value),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        },
    )]);
    PreparedItem { data, mm_hash }
}
