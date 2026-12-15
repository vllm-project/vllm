// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal parity snapshots: for each multimodal family the Rust frontend
//! serves, the prompt token IDs and the engine tensors that chat preparation
//! builds from the checkpoint's own files on the Hub.
//!
//! Each snapshot pins the exact engine input: every kwarg's field layout,
//! dtype, shape and a digest of its bytes. A change to media decoding,
//! preprocessing or placeholder expansion shows up as a snapshot diff.

use std::fmt::Write as _;
use std::io::Cursor;
use std::num::NonZeroU32;
use std::sync::Arc;

use anyhow::Result;
use base64::Engine as _;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ImageEncoder as _, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use serial_test::file_serial;
use sha2::{Digest as _, Sha256};
use vllm_chat::multimodal::MmProcessorCache;
use vllm_chat::{
    ChatContentPart, ChatMessage, ChatRequest, ChatRequestProcessor, InputAudioFormat,
    LoadModelBackendsOptions, ModelRegistry, RendererSelection, load_model_backends,
    register_builtin_models,
};
use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, MmField, MmKwargValue};
use vllm_engine_core_client::protocol::tensor::{WireArrayData, WireTensor};
use vllm_mm_cache::MmCacheConfig;
use vllm_text::{Prompt, TextRequestProcessor};

/// One media mix sent in a single user message.
#[derive(Clone, Copy)]
enum Media {
    /// Two opaque images of different sizes.
    Images,
    /// One image with a transparent region.
    Alpha,
    /// One 160x96 JPEG whose EXIF Orientation is 6, shown as 96x160.
    Exif,
    /// One wide and one tall image, large enough for processors that crop
    /// big images into patches.
    Wide,
    /// One second of mono 16 kHz audio.
    Audio,
    /// A one-second VP8 WebM clip.
    Video,
}

impl Media {
    fn name(self) -> &'static str {
        match self {
            Self::Images => "images",
            Self::Alpha => "alpha",
            Self::Exif => "exif",
            Self::Wide => "wide",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    fn parts(self) -> Vec<ChatContentPart> {
        let mut parts = match self {
            Self::Images => vec![
                ChatContentPart::image_url(png_data_url(&rgb_image(640, 480))),
                ChatContentPart::image_url(png_data_url(&rgb_image(333, 251))),
            ],
            Self::Alpha => vec![ChatContentPart::image_url(png_data_url(&rgba_image(
                96, 80,
            )))],
            Self::Exif => vec![ChatContentPart::image_url(exif_jpeg_data_url(&rgb_image(
                160, 96,
            )))],
            Self::Wide => vec![
                ChatContentPart::image_url(png_data_url(&rgb_image(1600, 500))),
                ChatContentPart::image_url(png_data_url(&rgb_image(500, 1600))),
            ],
            Self::Audio => vec![ChatContentPart::InputAudio {
                data: base64::engine::general_purpose::STANDARD.encode(wav_clip()),
                format: Some(InputAudioFormat::Wav),
                uuid: None,
            }],
            Self::Video => vec![ChatContentPart::video_url(format!(
                "data:video/webm;base64,{VP8_WEBM_BASE64}"
            ))],
        };
        parts.push(ChatContentPart::text("Describe the media."));
        parts
    }
}

const VP8_WEBM_BASE64: &str = "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAQtEU2bdLpNu4tTq4QVSalmU6yBoU27i1OrhBZUrmtTrIHWTbuMU6uEElTDZ1OsggEqTbuMU6uEHFO7a1OsggQX7AEAAAAAAABZAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsCrXsYMPQkBNgIxMYXZmNjMuMS4xMDJXQYxMYXZmNjMuMS4xMDJEiYhAj0AAAAAAABZUrmvPrgEAAAAAAABG14EBc8WIVER+beLZQMycgQAitZyDdW5kiIEAhoVWX1ZQOIOBASPjg4QF9eEA4IiwggEAuoIBAFXugQDsAQAAAAAAAAIAABJUw2fXc3OfY8CAZ8iZRaOHRU5DT0RFUkSHjExhdmY2My4xLjEwMnNzsmPAi2PFiFREfm3i2UDMZ8ihRaOIRFVSQVRJT05Eh5MwMDowMDowMS4wMDAwMDAwMDAAH0O2dUKL54EAo0CrgQAAgHAQAJ0BKgABAAEARwiFhYiFhIgCAgJ1qgP4AgaGhPcGgWSfa9ubJzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7JzhkAP7rZF/9nd+nd+nd/gY//esr71lfesr/vSEAo+eBAGQAcQkAARAQABgAGG/n9AAD+EhVVqqtVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqoA/sDP/6En4JPwSfun/1ZT3Vz3ZUgAo8WBAMgAMQUAARAQABgAGG/n9Bf6BgYAA/hIlKlUqlSqVSpVKpUqlUqVSqVKpVKlUmD+wM//oSfgk/BJ+6f/VlPdXPdlSACjrYEBLABxAgABEBAAGAcwCBr08s1NPLNQAPzk/sDP/6nBg58/KI/9x/+s2X+vwKOmgQGQANEBAAEQEAAYABhv9AwAAPzk/t7WHlDkWOQE//TRRhTH20CjqoEB9AARAgABEBAAGAAYb+f0AAP4T2jQ/sDP/6EdFDQ90/+rKe6ue7KkAKOpgQJYABECAAEQEAAYABhv9AwAA/JAsAD+34A/9GC4Dge+l5ExI9JIQACjo4ECvADRAQABEBAAGAAYb/QMAAD85P7ESGF/5Z2KzsVn/CAAo6aBAyAA0QEAARAQABgAGG/0DAAA/OSb/9COihoe6f/9b/6ggP0gAKOtgQOEABECAAEQEAAYABhv5/QAA/hPaND+7c7f/v9V4v4H/uN/84ia4ia4l8wAHFO7a5G7j7OBALeK94EB8YIBhvCBAw==";

/// A deterministic RGB image with structure in every channel.
fn rgb_image(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            ((x * 7 + y * 13) % 256) as u8,
            ((x * 3) ^ (y * 5)) as u8,
            ((x * y) % 251) as u8,
        ])
    }))
}

/// A deterministic RGBA image whose alpha ramps from opaque to transparent.
fn rgba_image(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgba8(RgbaImage::from_fn(width, height, |x, y| {
        Rgba([
            ((x * 11 + y * 3) % 256) as u8,
            ((x * 5) ^ (y * 7)) as u8,
            ((x + y) % 256) as u8,
            (255 - x * 255 / width) as u8,
        ])
    }))
}

fn png_data_url(image: &DynamicImage) -> String {
    let mut bytes = Cursor::new(Vec::new());
    image.write_to(&mut bytes, ImageFormat::Png).expect("encode PNG");
    let data = base64::engine::general_purpose::STANDARD.encode(bytes.into_inner());
    format!("data:image/png;base64,{data}")
}

/// `image` as a JPEG whose EXIF Orientation is 6.
fn exif_jpeg_data_url(image: &DynamicImage) -> String {
    let mut jpeg = Vec::new();
    let mut encoder = JpegEncoder::new(&mut jpeg);
    let tiff = vec![
        b'M', b'M', 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08, // big-endian TIFF, IFD0 at 8
        0x00, 0x01, // one entry
        0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, // Orientation, SHORT, count 1
        0x00, 0x06, 0x00, 0x00, // value 6
        0x00, 0x00, 0x00, 0x00, // no next IFD
    ];
    encoder.set_exif_metadata(tiff).expect("JPEG takes EXIF");
    image.write_with_encoder(encoder).expect("encode JPEG");
    let data = base64::engine::general_purpose::STANDARD.encode(jpeg);
    format!("data:image/jpeg;base64,{data}")
}

/// One second of a 440 Hz tone as 16-bit mono PCM WAV at 16 kHz.
fn wav_clip() -> Vec<u8> {
    const RATE: u32 = 16_000;
    let data_len = RATE * 2;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&RATE.to_le_bytes());
    wav.extend_from_slice(&(RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for n in 0..RATE {
        let phase = 2.0 * std::f64::consts::PI * 440.0 * f64::from(n) / f64::from(RATE);
        let sample = (phase.sin() * 0.25 * f64::from(i16::MAX)) as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// Prepare each media mix through the production loader and chat request
/// processor, and describe the engine input it builds, or the launch error of
/// a model the frontend cannot serve.
async fn snapshot(model_id: &str, dtype: ModelDtype, media: &[Media]) -> Result<String> {
    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    let loaded = load_model_backends(
        model_id,
        LoadModelBackendsOptions {
            renderer: RendererSelection::Auto,
            ..Default::default()
        },
        &registry,
    )
    .await;
    let backends = match loaded {
        Ok(backends) => backends,
        Err(error) => {
            return Ok(format!(
                "model: {model_id}
launch error: {error}
"
            ));
        }
    };
    let processor = ChatRequestProcessor::new(backends.chat_backend, Some(dtype));

    let mut out = format!("model: {model_id}\ndtype: {}\n", dtype.as_str());
    for &media in media {
        let request = ChatRequest {
            messages: vec![ChatMessage::user(media.parts())],
            ..ChatRequest::for_test()
        };
        writeln!(out, "\n## {}", media.name())?;
        match processor.prepare_for_tokenization(request).await {
            Ok(prepared) => describe(&mut out, &prepared.prompt, prepared.mm_features.as_deref()),
            Err(error) => writeln!(out, "error ({:?}): {error}", error.kind())?,
        }
    }
    Ok(out)
}

fn describe(out: &mut String, prompt: &Prompt, features: Option<&[MmFeatureSpec]>) {
    let Prompt::TokenIds(ids) = prompt else {
        writeln!(out, "prompt: text").unwrap();
        return;
    };
    writeln!(out, "prompt ({} tokens): {}", ids.len(), run_length(ids)).unwrap();
    for (index, feature) in features.unwrap_or_default().iter().enumerate() {
        let position = &feature.mm_position;
        let embeds = match &position.is_embed {
            Some(mask) => {
                let bits: Vec<u32> =
                    tensor_bytes(mask).iter().map(|&byte| u32::from(byte)).collect();
                let count = bits.iter().filter(|&&bit| bit != 0).count();
                format!("{count} embeds: {}", run_length(&bits))
            }
            None => format!("{} embeds", position.length),
        };
        writeln!(
            out,
            "feature {index}: {} at {}+{} ({embeds})",
            feature.modality.as_str(),
            position.offset,
            position.length,
        )
        .unwrap();
        for (key, elem) in feature.data.iter().flatten() {
            let field = match &elem.field {
                MmField::Batched(field) => format!("batched cpu={}", field.keep_on_cpu),
                MmField::Flat(field) => format!(
                    "flat dim={} slices={:?} cpu={}",
                    field.dim, field.slices, field.keep_on_cpu
                ),
                MmField::Shared(field) => {
                    format!(
                        "shared batch={} cpu={}",
                        field.batch_size, field.keep_on_cpu
                    )
                }
            };
            writeln!(out, "  {key}: {field} {}", value(elem.data.as_ref())).unwrap();
        }
    }
}

fn value(value: Option<&MmKwargValue>) -> String {
    let Some(value) = value else {
        return "none".to_string();
    };
    let MmKwargValue::Tensor(tensor) = value else {
        return format!("{value:?}");
    };
    let bytes = tensor_bytes(tensor);
    let digest: String =
        Sha256::digest(bytes)[..12].iter().map(|byte| format!("{byte:02x}")).collect();
    let mut text = format!("{:?} {:?} sha256:{digest}", tensor.dtype, tensor.shape);
    if let Some(values) = small_ints(tensor.dtype, bytes) {
        write!(text, " = {values:?}").unwrap();
    }
    text
}

fn tensor_bytes(tensor: &WireTensor) -> &[u8] {
    match &tensor.data {
        WireArrayData::RawView(bytes) => bytes,
        WireArrayData::AuxIndex(index) => panic!("tensor in auxiliary frame {index}"),
    }
}

/// The values of a short integer tensor, which are layout facts worth reading.
fn small_ints(dtype: TensorDtype, bytes: &[u8]) -> Option<Vec<i64>> {
    let values: Vec<i64> = match dtype {
        TensorDtype::I64 => (bytes.chunks_exact(8))
            .map(|chunk| i64::from_ne_bytes(chunk.try_into().unwrap()))
            .collect(),
        TensorDtype::I32 => (bytes.chunks_exact(4))
            .map(|chunk| i64::from(i32::from_ne_bytes(chunk.try_into().unwrap())))
            .collect(),
        TensorDtype::U32 => (bytes.chunks_exact(4))
            .map(|chunk| i64::from(u32::from_ne_bytes(chunk.try_into().unwrap())))
            .collect(),
        TensorDtype::Bool | TensorDtype::U8 => bytes.iter().map(|&byte| i64::from(byte)).collect(),
        _ => return None,
    };
    (values.len() <= 32).then_some(values)
}

/// Values with each run of three or more equal values written as
/// `value*count`.
fn run_length(values: &[u32]) -> String {
    let mut out = Vec::new();
    for run in values.chunk_by(|a, b| a == b) {
        match run.len() {
            1 | 2 => out.extend(run.iter().map(u32::to_string)),
            len => out.push(format!("{}*{len}", run[0])),
        }
    }
    out.join(" ")
}

macro_rules! mm_parity_tests {
    ($($(#[$attr:meta])* $case:ident => $model_id:literal [$($media:ident),+] $(as $dtype:ident)?),+ $(,)?) => {
        paste::paste! {
            $(
                $(#[$attr])*
                #[tokio::test]
                #[file_serial([<hf_ $case>])]
                async fn [<mm_parity_ $case>]() -> Result<()> {
                    let dtype = [ModelDtype::Float32, $(ModelDtype::$dtype)?].into_iter().last().unwrap();
                    let snapshot = snapshot($model_id, dtype, &[$(Media::$media),+]).await?;
                    expect_test::expect_file![concat!("mm_parity/", stringify!($case), ".txt")]
                        .assert_eq(&snapshot);
                    Ok(())
                }
            )+
        }
    };
}

mm_parity_tests! {
    qwen2_vl => "Qwen/Qwen2-VL-2B-Instruct" [Images, Alpha, Exif],
    qwen2_5_vl => "Qwen/Qwen2.5-VL-7B-Instruct" [Images, Exif],
    qwen3_vl => "Qwen/Qwen3-VL-2B-Instruct" [Images, Alpha, Exif],
    qwen3_5 => "Qwen/Qwen3.5-0.8B" [Images, Exif],
    deepseek_v41 => "deepseek-ai/DeepSeek-V4.1-Flash" [Images, Alpha, Exif] as BFloat16,
    gemma4 => "google/gemma-4-E4B-it" [Images, Alpha, Exif, Audio],
    glm53_flash => "zai-org/GLM-5.3-Flash" [Images, Alpha, Exif, Video],
    inkling => "thinkingmachines/Inkling-Small" [Images, Exif, Audio],
    inkling2 => "thinkingmachines/Inkling-2-Mini" [Images, Alpha, Exif],
    kimi_k25 => "moonshotai/Kimi-K2.5" [Images, Alpha, Exif],
    kimi_k3 => "moonshotai/Kimi-K3" [Images, Alpha, Exif],
    #[ignore = "gated on the Hub: needs HF_TOKEN"]
    llama4 => "meta-llama/Llama-4-Scout-17B-16E-Instruct" [Images, Alpha, Exif] as BFloat16,
    llava => "llava-hf/llava-1.5-7b-hf" [Images, Alpha, Exif],
    llava_next => "llava-hf/llava-v1.6-mistral-7b-hf" [Images, Alpha, Exif],
    minimax_m3 => "MiniMaxAI/MiniMax-M3" [Images],
    #[ignore = "gated on the Hub: needs HF_TOKEN"]
    muse_spark => "meta-models/Muse-Spark-Open-816B-A42B-NVFP4" [Images, Exif, Audio, Video],
    nemotron_nano_omni => "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16" [Images, Alpha, Wide, Exif],
    nemotron_super_vl => "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16" [Images, Alpha, Wide, Exif],
    phi3_v => "microsoft/Phi-3.5-vision-instruct" [Images, Alpha, Exif],
    step3_vl => "stepfun-ai/Step3-VL-10B" [Images, Exif, Wide],
    step3p7 => "stepfun-ai/Step-3.7-Flash" [Images, Exif, Wide],
    hy_v4_vl => "tencent/Hy4" [Images, Alpha, Exif, Video],
}

/// Nano Omni sizes the uncached images of a request under one budget, so the
/// same image twice through the shm processor cache gives two items of 480
/// tokens at `--max-model-len 1024`, as in Python, not one of 800.
#[tokio::test]
#[file_serial(hf_nemotron_nano_omni)]
async fn nemotron_nano_omni_sizes_a_repeated_image_by_the_request() -> Result<()> {
    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    let backends = load_model_backends(
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        LoadModelBackendsOptions {
            renderer: RendererSelection::Auto,
            max_model_len: Some(1024),
            ..Default::default()
        },
        &registry,
    )
    .await?;
    let text = TextRequestProcessor::new(backends.text_backend, 1024);
    let processor = ChatRequestProcessor::new(backends.chat_backend, Some(ModelDtype::Float32));
    let cache = MmProcessorCache::create(MmCacheConfig {
        shm_name: MmCacheConfig::unique_shm_name(),
        data_buffer_size: 64 << 20,
        max_object_size: 64 << 20,
    })?;
    cache.set_n_readers(1);
    let pins = Arc::new(cache).pins();

    let image = || ChatContentPart::image_url(png_data_url(&rgb_image(1600, 500)));
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![
            image(),
            image(),
            ChatContentPart::text("Describe the media."),
        ])],
        ..ChatRequest::for_test()
    };
    let mut prepared = (processor.prepare(request, NonZeroU32::MIN, &text, Some(&pins))).await?;
    let features = prepared.text_request.mm_features.as_mut().expect("media features");
    // The cache sends shm handles in place of the kwargs.
    features.iter_mut().for_each(|feature| feature.data = None);
    let mut out = String::new();
    describe(&mut out, &prepared.text_request.prompt, Some(features));
    expect_test::expect![[r#"
        prompt (996 tokens): 10 25708 1010 11 1010 10 3263 1010 1060 5497 1032 1049 1062 19 18*480 20 1534 5497 1032 1050 1062 19 18*480 20 1010 5847 13089 1278 7165 1046 11 1010 10 1503 19464 1010 12 1010
        feature 0: image at 13+482 (480 embeds: 0 1*480 0)
        feature 1: image at 500+482 (480 embeds: 0 1*480 0)
    "#]].assert_eq(&out);
    Ok(())
}
