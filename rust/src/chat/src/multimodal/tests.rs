// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt::Write as _;
use std::io::{BufRead as _, BufReader, Write as _};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use base64::Engine as _;
use expect_test::expect;
use serde_json::json;
use thiserror_ext::AsReport as _;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::*;
use crate::ChatRequestProcessor;
use crate::backend::{ChatBackend, NewChatOutputProcessorOptions};
use crate::output::DynChatOutputProcessor;
use crate::renderer::{ChatRenderer, DynChatRenderer};
use crate::request::ChatMessage;

pub(super) const QWEN3_IMAGE_PAD_ID: u32 = 151655;
const QWEN3_VIDEO_PAD_ID: u32 = 151656;

/// A 4-frame VP8 WebM clip.
const TEST_VP8_WEBM_BASE64: &str = "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAQtEU2bdLpNu4tTq4QVSalmU6yBoU27i1OrhBZUrmtTrIHWTbuMU6uEElTDZ1OsggEqTbuMU6uEHFO7a1OsggQX7AEAAAAAAABZAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsCrXsYMPQkBNgIxMYXZmNjMuMS4xMDJXQYxMYXZmNjMuMS4xMDJEiYhAj0AAAAAAABZUrmvPrgEAAAAAAABG14EBc8WIVER+beLZQMycgQAitZyDdW5kiIEAhoVWX1ZQOIOBASPjg4QF9eEA4IiwggEAuoIBAFXugQDsAQAAAAAAAAIAABJUw2fXc3OfY8CAZ8iZRaOHRU5DT0RFUkSHjExhdmY2My4xLjEwMnNzsmPAi2PFiFREfm3i2UDMZ8ihRaOIRFVSQVRJT05Eh5MwMDowMDowMS4wMDAwMDAwMDAAH0O2dUKL54EAo0CrgQAAgHAQAJ0BKgABAAEARwiFhYiFhIgCAgJ1qgP4AgaGhPcGgWSfa9ubJzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7Jzh7JzhkAP7rZF/9nd+nd+nd/gY//esr71lfesr/vSEAo+eBAGQAcQkAARAQABgAGG/n9AAD+EhVVqqtVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqrVVaqoA/sDP/6En4JPwSfun/1ZT3Vz3ZUgAo8WBAMgAMQUAARAQABgAGG/n9Bf6BgYAA/hIlKlUqlSqVSpVKpUqlUqVSqVKpVKlUmD+wM//oSfgk/BJ+6f/VlPdXPdlSACjrYEBLABxAgABEBAAGAcwCBr08s1NPLNQAPzk/sDP/6nBg58/KI/9x/+s2X+vwKOmgQGQANEBAAEQEAAYABhv9AwAAPzk/t7WHlDkWOQE//TRRhTH20CjqoEB9AARAgABEBAAGAAYb+f0AAP4T2jQ/sDP/6EdFDQ90/+rKe6ue7KkAKOpgQJYABECAAEQEAAYABhv9AwAA/JAsAD+34A/9GC4Dge+l5ExI9JIQACjo4ECvADRAQABEBAAGAAYb/QMAAD85P7ESGF/5Z2KzsVn/CAAo6aBAyAA0QEAARAQABgAGG/0DAAA/OSb/9COihoe6f/9b/6ggP0gAKOtgQOEABECAAEQEAAYABhv5/QAA/hPaND+7c7f/v9V4v4H/uN/84ia4ia4l8wAHFO7a5G7j7OBALeK94EB8YIBhvCBAw==";

/// A 64x64 opaque PNG.
const TEST_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfNaEYzmiH8OITBAtxm7fN1wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYBHsYBafyS08sAAAAASUVORK5CYII=";

fn qwen3_vl_config() -> Value {
    json!({
        "model_type": "qwen3_vl",
        "image_token_id": QWEN3_IMAGE_PAD_ID,
        "video_token_id": QWEN3_VIDEO_PAD_ID,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "vision_config": {"patch_size": 16}
    })
}

/// Qwen3-VL-2B-Instruct's image and video processor configs.
fn qwen3_vl_files() -> Vec<(&'static str, Value)> {
    let processor = |longest_edge: u32, shortest_edge: u32, class: (&str, &str)| {
        json!({
            "size": {"longest_edge": longest_edge, "shortest_edge": shortest_edge},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "processor_class": "Qwen3VLProcessor",
            class.0: class.1,
        })
    };
    vec![
        (
            "preprocessor_config.json",
            processor(
                16777216,
                65536,
                ("image_processor_type", "Qwen2VLImageProcessorFast"),
            ),
        ),
        (
            "video_preprocessor_config.json",
            processor(
                25165824,
                4096,
                ("video_processor_type", "Qwen3VLVideoProcessor"),
            ),
        ),
    ]
}

/// Resolve multimodal support from a temporary checkpoint holding
/// `config.json` and `files`, as model loading does.
fn load(
    config: Value,
    files: &[(&str, Value)],
    limits: MmLimitPerPrompt,
    mm_processor_kwargs: &HashMap<String, Value>,
    media_access: &MediaAccess,
) -> Result<Option<MultimodalModelInfo>> {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, value: &Value| {
        let path = dir.path().join(name);
        fs::write(&path, value.to_string()).unwrap();
        path
    };
    let config_path = write("config.json", &config);
    let paths = (files.iter())
        .map(|(name, value)| (*name, write(name, value)))
        .collect::<HashMap<_, _>>();
    let path = |name: &str| paths.get(name).map(PathBuf::as_path);
    let files = MultimodalConfigFiles {
        config: Some(&config_path),
        preprocessor_config: path("preprocessor_config.json"),
        video_preprocessor_config: path("video_preprocessor_config.json"),
        processor_config: path("processor_config.json"),
        ..MultimodalConfigFiles::default()
    };
    resolve(&config, files, limits, mm_processor_kwargs, media_access)
}

/// Resolve multimodal support from the checkpoint `files`.
fn resolve(
    config: &Value,
    files: MultimodalConfigFiles<'_>,
    limits: MmLimitPerPrompt,
    mm_processor_kwargs: &HashMap<String, Value>,
    media_access: &MediaAccess,
) -> Result<Option<MultimodalModelInfo>> {
    let mut registry = MultimodalRegistry::default();
    register_builtin(&mut registry);
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<|image_pad|>", QWEN3_IMAGE_PAD_ID)
        .with_regular_token("<|video_pad|>", QWEN3_VIDEO_PAD_ID);
    MultimodalModelInfo::from_paths(
        "test-model".to_owned(),
        config["model_type"].as_str().map(str::to_owned),
        files,
        Arc::new(tokenizer),
        limits,
        mm_processor_kwargs,
        media_access,
        None,
        &registry,
    )
}

fn qwen3_vl_info_with(limits: MmLimitPerPrompt, media_access: &MediaAccess) -> MultimodalModelInfo {
    load(
        qwen3_vl_config(),
        &qwen3_vl_files(),
        limits,
        &HashMap::new(),
        media_access,
    )
    .unwrap()
    .expect("qwen3_vl should resolve")
}

fn qwen3_vl_info_with_limits(limits: MmLimitPerPrompt) -> MultimodalModelInfo {
    qwen3_vl_info_with(limits, &MediaAccess::default())
}

pub(crate) fn qwen3_vl_info() -> MultimodalModelInfo {
    qwen3_vl_info_with_limits(HashMap::new())
}

fn png_part(url: impl Into<String>, uuid: Option<&str>) -> MediaContentPart {
    MediaContentPart::ImageUrl {
        url: Arc::new(url.into()),
        detail: None,
        uuid: uuid.map(str::to_owned),
        max_long_side_pixel: None,
    }
}

fn test_png() -> MediaContentPart {
    png_part(format!("data:image/png;base64,{TEST_PNG_BASE64}"), None)
}

fn test_shm_cache(max_object_size: usize) -> Arc<MmProcessorCache> {
    let cache = MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
        shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
        data_buffer_size: 16 * 1024 * 1024,
        max_object_size,
    })
    .unwrap();
    cache.set_n_readers(1);
    Arc::new(cache)
}

fn is_address_item(item: &MmKwargsItem) -> bool {
    item.contains_key("address") && item.contains_key("monotonic_id")
}

/// Prepare `parts` for a prompt with one `<|image_pad|>` per part.
async fn prepare(
    info: &MultimodalModelInfo,
    parts: Vec<MediaContentPart>,
    cache: Option<&Arc<MmProcessorCache>>,
) -> Result<(Vec<u32>, MmFeatures)> {
    let mut tokens = vec![1];
    tokens.extend(parts.iter().flat_map(|_| [QWEN3_IMAGE_PAD_ID, 2]));
    let pins = cache.map(|cache| cache.pins());
    let features =
        (info.prepare_multimodal(parts, &mut tokens, ModelDtype::Float32, pins.as_ref())).await?;
    Ok((tokens, features))
}

#[tokio::test]
async fn image_placeholders_expand_into_features_keyed_by_content() {
    let (tokens, features) = prepare(&qwen3_vl_info(), vec![test_png()], None).await.unwrap();
    let feature = &features[0];
    let keys = feature.data.as_ref().unwrap().keys().collect::<Vec<_>>();
    let position = &feature.mm_position;
    let mask = position.is_embed.as_ref().unwrap().data.as_raw_view().unwrap();
    expect![[r#"
        (
            66,
            1,
            64,
            [
                64,
            ],
            64,
            "content",
            [
                "image_grid_thw",
                "patches_per_image",
                "pixel_values",
            ],
        )
    "#]]
    .assert_debug_eq(&(
        tokens.len(),
        position.offset,
        position.length,
        &position.is_embed.as_ref().unwrap().shape,
        mask.iter().filter(|&&embed| embed == 1).count(),
        feature.mm_hash.as_deref().unwrap().split_once(':').unwrap().0,
        keys,
    ));
}

/// A placeholder run without the template ids that vLLM matches around it
/// is refused; a full placeholder expands, and its span takes the ids in.
#[tokio::test]
#[serial_test::file_serial(hf_hy_v4_vl, hf_inkling2)]
async fn a_placeholder_without_its_template_ids_is_refused() {
    let cases: [(&str, &[&[u32]]); 2] = [
        (
            "tencent/Hy4",
            &[
                &[1, 120118, 120120, 120119, 2],
                &[1, 120118, 120120, 2],
                &[1, 120120, 120119, 2],
                &[1, 120120, 2],
            ],
        ),
        (
            "thinkingmachines/Inkling-2-Mini",
            &[&[1, 200005, 2], &[1, 200005, 200054, 2], &[1, 200054, 2]],
        ),
    ];
    let mut out = String::new();
    for (model_id, prompts) in cases {
        let backends = crate::load_model_backends(
            model_id,
            crate::LoadModelBackendsOptions::default(),
            &crate::registry::builtin(),
        )
        .await
        .unwrap();
        let info = backends.chat_backend.multimodal_model_info().unwrap();
        for prompt in prompts {
            let mut tokens = prompt.to_vec();
            let prepared =
                (info.prepare_multimodal(vec![test_png()], &mut tokens, ModelDtype::Float32, None))
                    .await;
            match prepared {
                Ok(features) => {
                    let PlaceholderRange { offset, length, .. } = features[0].mm_position;
                    let (first, last) = (tokens[offset], tokens[offset + length - 1]);
                    writeln!(
                        out,
                        "{prompt:?} -> {offset}+{length} from {first} to {last}"
                    )
                }
                Err(error) => writeln!(out, "{prompt:?} -> {:?}: {error}", error.kind()),
            }
            .unwrap();
        }
    }
    expect![[r#"
        [1, 120118, 120120, 120119, 2] -> 1+8 from 120118 to 120119
        [1, 120118, 120120, 2] -> InvalidRequest { param: None }: the tokenized prompt has no placeholder for 1 `image` item(s)
        [1, 120120, 120119, 2] -> InvalidRequest { param: None }: the tokenized prompt has no placeholder for 1 `image` item(s)
        [1, 120120, 2] -> InvalidRequest { param: None }: the tokenized prompt has no placeholder for 1 `image` item(s)
        [1, 200005, 2] -> 1+5 from 200005 to 200054
        [1, 200005, 200054, 2] -> 1+5 from 200005 to 200054
        [1, 200054, 2] -> InvalidRequest { param: None }: the tokenized prompt has no placeholder for 1 `image` item(s)
    "#]].assert_eq(&out);
}

/// Qwen3-VL serves video at a request's `fps` in the loader's range, and one
/// outside it is refused before any fetch.
#[tokio::test]
async fn qwen3_vl_serves_video_at_a_request_fps_in_range() {
    let info = qwen3_vl_info();
    assert_eq!(
        info.placeholder_token(MmModality::Image),
        Some("<|image_pad|>")
    );
    let clip = |fps| MediaContentPart::VideoUrl {
        url: Arc::new(format!("data:video/webm;base64,{TEST_VP8_WEBM_BASE64}")),
        uuid: None,
        fps: Some(fps),
        num_frames: None,
        max_long_side_pixel: None,
    };
    let mut tokens = vec![1, QWEN3_VIDEO_PAD_ID, 2];
    let features =
        (info.prepare_multimodal(vec![clip(5.0)], &mut tokens, ModelDtype::Float32, None))
            .await
            .unwrap();
    let position = &features[0].mm_position;
    let shapes = (features[0].data.as_ref().unwrap().iter())
        .map(|(key, elem)| match &elem.data {
            Some(vllm_engine_core_client::protocol::multimodal::MmKwargValue::Tensor(tensor)) => {
                format!("{key}: {:?}", tensor.shape)
            }
            _ => key.clone(),
        })
        .collect::<Vec<_>>();
    expect![[r#"
        (
            239,
            1,
            237,
            [
                "patches_per_video: []",
                "pixel_values_videos: [768, 1536]",
                "video_grid_thw: [3]",
            ],
        )
    "#]]
    .assert_debug_eq(&(tokens.len(), position.offset, position.length, shapes));

    let error = prepare(&info, vec![clip(6.0)], None).await.unwrap_err();
    expect!["fps must be between 0.2 and 5, got 6"].assert_eq(&error.to_report_string());
}

/// A modality the config declares but the family does not serve is warned
/// about at launch and named as the Rust frontend's gap per request.
#[tokio::test]
async fn a_declared_modality_the_family_lacks_names_the_rust_frontend() {
    let image_only = &qwen3_vl_files()[..1];
    let info = load(
        qwen3_vl_config(),
        image_only,
        HashMap::new(),
        &HashMap::new(),
        &MediaAccess::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(info.placeholder_token(MmModality::Video), None);
    let error = prepare(&info, vec![video_url_part()], None).await.unwrap_err();
    expect![[r#"`video` input is not supported by the Rust frontend for this model; set VLLM_USE_RUST_FRONTEND=0 to serve it with the Python frontend, or pass --limit-mm-per-prompt '{"video": 0}' to disable it"#]].assert_eq(&error.to_report_string());
}

/// A modality declared in a config directly inside config.json, as some
/// checkpoints nest their token ids under the language model's config, is
/// declared too.
#[tokio::test]
async fn a_modality_declared_in_a_nested_config_names_the_rust_frontend() {
    let config = json!({
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "audio_token_id": 151675,
            "image_token_id": QWEN3_IMAGE_PAD_ID,
            "video_token_id": QWEN3_VIDEO_PAD_ID,
            "vision_config": {"patch_size": 16, "spatial_merge_size": 2}
        }
    });
    let preprocessor = json!({
        "feature_extractor_type": "WhisperFeatureExtractor",
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "Qwen2VLImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_pixels": 12845056,
        "merge_size": 2,
        "min_pixels": 3136,
        "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "sampling_rate": 16000,
        "temporal_patch_size": 2
    });
    let info = load(
        config,
        &[("preprocessor_config.json", preprocessor)],
        HashMap::new(),
        &HashMap::new(),
        &MediaAccess::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        info.placeholder_token(MmModality::Image),
        Some("<|image_pad|>")
    );
    let error = prepare(&info, vec![video_url_part()], None).await.unwrap_err();
    expect![[r#"`video` input is not supported by the Rust frontend for this model; set VLLM_USE_RUST_FRONTEND=0 to serve it with the Python frontend, or pass --limit-mm-per-prompt '{"video": 0}' to disable it"#]].assert_eq(&error.to_report_string());
}

/// The chat path refuses a declared modality the family lacks as the raw path
/// does, before the template renders the request.
#[tokio::test]
async fn a_declared_modality_the_family_lacks_names_the_rust_frontend_on_the_chat_path() {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, value: Value| {
        fs::write(dir.path().join(name), value.to_string()).unwrap();
    };
    write("config.json", qwen3_vl_config());
    write(
        "preprocessor_config.json",
        qwen3_vl_files().swap_remove(0).1,
    );
    write("tokenizer.json", json!({}));
    write(
        "tokenizer_config.json",
        json!({"chat_template": "{{ messages[0].content }}"}),
    );
    let files = vllm_text::backend::hf::ResolvedModelFiles::new(dir.path().to_str().unwrap(), None)
        .await
        .unwrap();
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<|image_pad|>", QWEN3_IMAGE_PAD_ID)
        .with_regular_token("<|video_pad|>", QWEN3_VIDEO_PAD_ID);
    let backend = crate::HfChatBackend::from_resolved_model_files(
        files,
        "test-model".to_owned(),
        crate::LoadModelBackendsOptions::default(),
        Arc::new(tokenizer),
        &crate::registry::builtin(),
    )
    .unwrap();
    let processor = crate::ChatRequestProcessor::new(Arc::new(backend), Some(ModelDtype::Float32));
    let request = ChatRequest {
        messages: vec![ChatMessage::user(vec![ChatContentPart::video_url(
            "https://example.com/a.mp4",
        )])],
        ..ChatRequest::for_test()
    };
    let error = processor.prepare_for_tokenization(request).await.unwrap_err();
    expect![[r#"`video` input is not supported by the Rust frontend for this model; set VLLM_USE_RUST_FRONTEND=0 to serve it with the Python frontend, or pass --limit-mm-per-prompt '{"video": 0}' to disable it"#]].assert_eq(&error.to_report_string());
}

/// The checkpoint files are read in place when one directory holds them under
/// their own names. Split files are linked into a directory only its owner may
/// enter, and only for a checkpoint that names media.
#[test]
fn checkpoint_files_are_linked_only_when_split_for_a_media_checkpoint() {
    let (model, elsewhere) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let config = model.path().join("config.json");
    let tokenizer = model.path().join("tokenizer.json");
    let moved = elsewhere.path().join("config.json");
    for path in [&config, &tokenizer, &moved] {
        fs::write(path, "{}").unwrap();
    }
    let files = |config| MultimodalConfigFiles {
        config: Some(config),
        tokenizer: Some(&tokenizer),
        ..MultimodalConfigFiles::default()
    };
    let in_place = checkpoint_dir(&files(&config), true).unwrap();
    assert!(matches!(in_place, Some(Either::Left(dir)) if dir == model.path()));
    assert!(checkpoint_dir(&files(&moved), false).unwrap().is_none());
    let Some(Either::Right(links)) = checkpoint_dir(&files(&moved), true).unwrap() else {
        panic!("expected a link directory");
    };
    let mode = links.path().metadata().unwrap().permissions().mode() & 0o777;
    assert_eq!(format!("{mode:o}"), "700");
    assert_eq!(
        fs::read_link(links.path().join("config.json")).unwrap(),
        moved.canonicalize().unwrap()
    );
    let unresolved = model.path().join("processor_config.json");
    std::os::unix::fs::symlink(&unresolved, &unresolved).unwrap();
    let split = checkpoint_dir(&files(&config), true).unwrap();
    assert!(matches!(split, Some(Either::Right(_))));
}

/// `--hf-config-path` and `--hf-overrides` place config.json outside the
/// model directory.
#[test]
fn a_config_outside_the_model_dir_resolves_the_family() {
    let (model, elsewhere) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let config_path = elsewhere.path().join("config.json");
    fs::write(&config_path, qwen3_vl_config().to_string()).unwrap();
    let [image, video] = ["preprocessor_config.json", "video_preprocessor_config.json"]
        .map(|name| model.path().join(name));
    for ((_, value), path) in qwen3_vl_files().iter().zip([&image, &video]) {
        fs::write(path, value.to_string()).unwrap();
    }
    let files = MultimodalConfigFiles {
        config: Some(&config_path),
        preprocessor_config: Some(&image),
        video_preprocessor_config: Some(&video),
        ..MultimodalConfigFiles::default()
    };
    let info = resolve(
        &qwen3_vl_config(),
        files,
        HashMap::new(),
        &HashMap::new(),
        &MediaAccess::default(),
    )
    .unwrap()
    .expect("qwen3_vl should resolve");
    assert_eq!(
        info.placeholder_token(MmModality::Video),
        Some("<|video_pad|>")
    );
}

/// A processor config that model-file resolution did not select, beside the
/// config and tokenizer of `--hf-config-path` and `--tokenizer`, does not
/// reach dynamo-multimodal.
#[test]
fn an_unselected_processor_config_beside_the_config_is_not_read() {
    let overrides = tempfile::tempdir().unwrap();
    let [config, tokenizer, unselected] =
        ["config.json", "tokenizer.json", "preprocessor_config.json"]
            .map(|name| overrides.path().join(name));
    fs::write(&config, qwen3_vl_config().to_string()).unwrap();
    fs::write(&tokenizer, "{}").unwrap();
    fs::write(&unselected, qwen3_vl_files()[0].1.to_string()).unwrap();
    let files = MultimodalConfigFiles {
        config: Some(&config),
        tokenizer: Some(&tokenizer),
        ..MultimodalConfigFiles::default()
    };
    let dir = checkpoint_dir(&files, true).unwrap().unwrap();
    let dir = dir.as_ref().either(|dir| *dir, tempfile::TempDir::path);
    let spec = dynamo_multimodal::registry::spec_from_model_dir(dir);
    expect![[r#"
        Err(
            "no image processor object in preprocessor_config.json or processor_config.json",
        )
    "#]]
    .assert_debug_eq(&spec.map(|_| ()).map_err(|error| error.to_report_string()));
}

#[tokio::test]
async fn request_video_fps_scopes_the_uuid() {
    let part = |fps| MediaContentPart::VideoUrl {
        url: Arc::new(String::new()),
        uuid: Some("clip".to_owned()),
        fps,
        num_frames: None,
        max_long_side_pixel: None,
    };
    let items = (qwen3_vl_info().fetcher)
        .fetch_all(vec![part(None), part(Some(1.0))], |_| true)
        .await
        .unwrap();
    let keys = items.iter().map(|item| &item.key).collect::<Vec<_>>();
    expect![[r#"
        [
            "uuid:clip",
            "uuid:clip@fps=1",
        ]
    "#]]
    .assert_debug_eq(&keys);
}

#[tokio::test]
async fn transparent_pixels_reach_the_encoder_as_white() {
    let rgba = image::RgbaImage::from_fn(4, 2, |x, _| {
        image::Rgba([10, 20, 30, if x < 2 { 0 } else { 255 }])
    });
    let mut png = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(rgba)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let info = qwen3_vl_info();
    let DecodedMedia::Image { rgb, .. } = decode(
        info.processor.as_ref(),
        MmModality::Image,
        png.get_ref(),
        None,
        false,
    )
    .unwrap() else {
        panic!("expected an RGB image");
    };
    assert_eq!(
        rgb[..12],
        [255, 255, 255, 255, 255, 255, 10, 20, 30, 10, 20, 30]
    );
}

/// A PNG whose header declares `width` x `height` pixels of `bit_depth` and
/// `color_type` (2 is RGB, 6 is RGBA), with no pixel data.
fn png_header(width: u32, height: u32, bit_depth: u8, color_type: u8) -> Vec<u8> {
    let crc = |bytes: &[u8]| {
        !bytes.iter().fold(!0u32, |crc, &byte| {
            (0..8).fold(crc ^ u32::from(byte), |crc, _| {
                (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg())
            })
        })
    };
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let ihdr = [
        &width.to_be_bytes()[..],
        &height.to_be_bytes(),
        &[bit_depth, color_type, 0, 0, 0],
    ]
    .concat();
    for (kind, data) in [
        (&b"IHDR"[..], &ihdr[..]),
        (b"IDAT", &[0; 4]),
        (b"IEND", &[]),
    ] {
        png.extend((data.len() as u32).to_be_bytes());
        let chunk = [kind, data].concat();
        png.extend(&chunk);
        png.extend(crc(&chunk).to_be_bytes());
    }
    png
}

#[test]
fn images_over_the_pixel_cap_are_refused_before_decoding() {
    let info = qwen3_vl_info();
    let errors = [2, 6].map(|color_type| {
        let png = png_header(20_000, 10_000, 8, color_type);
        let Err(error) = decode(
            info.processor.as_ref(),
            MmModality::Image,
            &png,
            None,
            false,
        ) else {
            panic!("expected a refusal");
        };
        (error.kind(), error.to_report_string())
    });
    expect![[r#"
        [
            (
                InvalidRequest {
                    param: None,
                },
                "image 20000x10000 exceeds decode limits DecodeLimits { max_width: None, max_height: None, max_pixels: Some(178956970) }",
            ),
            (
                InvalidRequest {
                    param: None,
                },
                "image 20000x10000 exceeds decode limits DecodeLimits { max_width: None, max_height: None, max_pixels: Some(178956970) }",
            ),
        ]
    "#]].assert_debug_eq(&errors);
}

/// An image under the pixel cap whose decoded pixels exceed the allocation
/// limit, such as 16-bit RGBA, is refused before they are allocated.
#[test]
fn images_over_the_decoded_byte_cap_are_refused_before_decoding() {
    let info = qwen3_vl_info();
    let png = png_header(10_000, 10_000, 16, 6);
    let Err(error) = decode(
        info.processor.as_ref(),
        MmModality::Image,
        &png,
        None,
        false,
    ) else {
        panic!("expected a refusal");
    };
    expect![[r#"
        (
            InvalidRequest {
                param: None,
            },
            "image decode failed: Memory limit exceeded",
        )
    "#]]
    .assert_debug_eq(&(error.kind(), error.to_report_string()));
}

#[tokio::test]
async fn repeated_images_preprocess_once_and_match_uncached_features() {
    let mut info = qwen3_vl_info();
    let calls = Arc::new(AtomicUsize::new(0));
    let (kwargs, counter) = (Arc::clone(&info.kwargs), Arc::clone(&calls));
    info.kwargs = Arc::new(move |batch: &mut Batch, index| {
        counter.fetch_add(1, Ordering::Relaxed);
        kwargs(batch, index)
    });
    let parts = vec![test_png(), test_png()];
    // Too small to hold an item, so the cache sends both inline.
    let tiny = test_shm_cache(1);
    let uncached = prepare(&info, parts.clone(), None).await.unwrap();
    calls.store(0, Ordering::Relaxed);
    assert_eq!(prepare(&info, parts, Some(&tiny)).await.unwrap(), uncached);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(uncached.1[0].mm_hash, uncached.1[1].mm_hash);
}

#[tokio::test]
async fn image_stage_timings_are_attributed_to_the_request() {
    use tracing_subscriber::layer::SubscriberExt as _;
    use vllm_tracing::timing::RequestTimingStats;

    // Installed globally, like `vllm-bench mm-processor` does: callsite
    // interest is cached process-wide, so a scoped subscriber misses the
    // stages whose callsites a concurrent test registers first without it.
    static TIMINGS: LazyLock<RequestTimingStats> = LazyLock::new(|| {
        let (layer, timings) = mm_timing_layer();
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer))
            .expect("install global subscriber");
        timings
    });
    // Multimodal requests of other tests also reach the global layer.
    const REQUEST_ID: &str = "image-stage-timings";

    let info = qwen3_vl_info();
    LazyLock::force(&TIMINGS);
    prepare(&info, vec![test_png()], None)
        .instrument(mm_request_span(REQUEST_ID))
        .await
        .unwrap();

    let mut stages = (TIMINGS.stat().remove(REQUEST_ID))
        .expect("request timings")
        .into_keys()
        .collect::<Vec<_>>();
    stages.sort();
    expect![[r#"
        [
            "media_fetch_secs",
            "preprocess_image_secs",
            "preprocessor_total_secs",
            "prompt_expansion_secs",
        ]
    "#]]
    .assert_debug_eq(&stages);
}

/// A uuid names the item in the cache: a later request may send the uuid
/// alone, and the cached item is reused without fetching.
#[tokio::test]
async fn uuid_cache_hit_skips_the_fetch_and_reuses_the_address() {
    let info = qwen3_vl_info();
    let cache = test_shm_cache(4 * 1024 * 1024);
    let with_data = png_part(
        format!("data:image/png;base64,{TEST_PNG_BASE64}"),
        Some("img"),
    );
    let first = prepare(&info, vec![with_data], Some(&cache)).await.unwrap();
    let feature = &first.1[0];
    assert!(is_address_item(feature.data.as_ref().unwrap()));
    assert_eq!(feature.mm_hash.as_deref(), Some("uuid:img"));
    assert!(cache.is_cached("uuid:img"));

    let uuid_only = prepare(&info, vec![png_part("", Some("img"))], Some(&cache)).await.unwrap();
    assert_eq!(uuid_only, first);
}

#[tokio::test]
async fn uuid_without_data_or_cache_entry_is_invalid() {
    let cache = test_shm_cache(4 * 1024 * 1024);
    let error = prepare(
        &qwen3_vl_info(),
        vec![png_part("", Some("img"))],
        Some(&cache),
    )
    .await
    .unwrap_err();
    assert!(error.kind().is_invalid_request());
    expect!["Cache miss for image at index 0 but data is not provided."]
        .assert_eq(&error.to_report_string());
}

#[tokio::test]
async fn file_urls_read_only_under_the_allowed_local_media_path() {
    let dir = tempfile::tempdir().unwrap();
    let allowed = dir.path().join("allowed");
    fs::create_dir(&allowed).unwrap();
    let png = base64::engine::general_purpose::STANDARD.decode(TEST_PNG_BASE64).unwrap();
    for name in ["allowed/image.png", "outside.png"] {
        fs::write(dir.path().join(name), &png).unwrap();
    }
    let url = |name: &str| format!("file://{}", dir.path().join(name).display());
    let access = MediaAccess {
        allowed_local_media_path: Some(allowed),
        ..MediaAccess::default()
    };
    let info = qwen3_vl_info_with(HashMap::new(), &access);
    assert!(
        prepare(&info, vec![png_part(url("allowed/image.png"), None)], None)
            .await
            .is_ok()
    );

    let refused = |info: &MultimodalModelInfo, url: String| {
        let info = info.clone();
        async move { prepare(&info, vec![png_part(url, None)], None).await.unwrap_err() }
    };
    let errors = [
        refused(&info, url("outside.png")).await,
        refused(&info, url("allowed/missing.png")).await,
        refused(&info, "file://example.com/image.png".to_owned()).await,
        refused(&qwen3_vl_info(), url("allowed/image.png")).await,
    ]
    .map(|error| {
        let message = error.to_report_string();
        (
            error.kind(),
            message.replace(&dir.path().display().to_string(), "<dir>"),
        )
    });
    expect![[r#"
        [
            (
                InvalidRequest {
                    param: None,
                },
                "The file path <dir>/outside.png must be a subpath of `--allowed-local-media-path <dir>/allowed`.",
            ),
            (
                Unprocessable,
                "failed to fetch media: cannot read media file: No such file or directory (os error 2)",
            ),
            (
                InvalidRequest {
                    param: None,
                },
                "local media path is not allowed: file://example.com/image.png",
            ),
            (
                InvalidRequest {
                    param: None,
                },
                "Cannot load local files without `--allowed-local-media-path`.",
            ),
        ]
    "#]].assert_debug_eq(&errors);
}

/// Some media hosts (e.g. Wikimedia Commons) reject requests without a
/// `User-Agent`; Python sends `vLLM/<version>`.
#[tokio::test]
async fn media_fetch_sends_vllm_user_agent() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/image.png", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut user_agent = None;
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() > "\r\n".len() {
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("user-agent")
            {
                user_agent = Some(value.trim().to_owned());
            }
            line.clear();
        }
        stream
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok")
            .unwrap();
        user_agent
    });

    let access = MediaAccess {
        allowed_domains: Some(vec!["127.0.0.1".to_owned()]),
        ..MediaAccess::default()
    };
    let info = qwen3_vl_info_with(HashMap::new(), &access);
    info.fetcher.http.fetch(url).await.unwrap();

    let expected = format!("vLLM/{}", vllm_build_info::VERSION);
    assert_eq!(server.join().unwrap().as_deref(), Some(expected.as_str()));
}

/// Allowed domains are trimmed and lowercased, a host must match one exactly,
/// trailing dot included, and a list of only empty names allows any public
/// host, as in Python.
#[test]
fn allowed_domains_are_normalized() {
    let allows = |domains: &[&str], url: &str| {
        let access = MediaAccess {
            allowed_domains: Some(domains.iter().map(|domain| domain.to_string()).collect()),
            ..MediaAccess::default()
        };
        Fetcher::new(&access).unwrap().check_url(url).is_ok()
    };
    let checks = [
        allows(&[" EXAMPLE.com "], "https://example.com/a.png"),
        allows(&[" EXAMPLE.com "], "https://other.com/a.png"),
        allows(&["media.example."], "https://media.example/a.png"),
        allows(&["media.example"], "https://media.example./a.png"),
        allows(&["media.example."], "https://MEDIA.example./a.png"),
        allows(&["", " "], "https://other.com/a.png"),
        allows(&["", " "], "http://127.0.0.1/a.png"),
    ];
    assert_eq!(checks, [true, false, false, false, true, true, false]);
}

/// Inline media over the byte cap is refused, as a fetch over the cap is.
#[tokio::test]
async fn inline_media_over_the_byte_cap_is_refused() {
    let fetcher = Fetcher::new(&MediaAccess::default()).unwrap();
    let over = (256 << 20) + 1;
    let base64 = format!("{}=", "A".repeat(usize::div_ceil(over, 3) * 4 - 1));
    let parts = [
        MediaContentPart::VideoData {
            data: vec![0; over],
            mime_type: None,
            uuid: None,
        },
        MediaContentPart::ImageBase64 {
            media_type: "image/png".to_owned(),
            data: Arc::new(base64),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        },
    ];
    let mut errors = Vec::new();
    for part in parts {
        let Err(error) = fetcher.fetch_all(vec![part], |_| false).await else {
            panic!("expected a refusal");
        };
        errors.push((error.kind(), error.to_report_string()));
    }
    expect![[r#"
        [
            (
                Unprocessable,
                "failed to fetch media: media is larger than 268435456 bytes",
            ),
            (
                Unprocessable,
                "failed to fetch media: media is larger than 268435456 bytes",
            ),
        ]
    "#]]
    .assert_debug_eq(&errors);
}

/// The same bytes sent as an image and as a video get a cache key each.
#[tokio::test]
async fn the_same_bytes_get_a_cache_key_per_modality() {
    let fetcher = Fetcher::new(&MediaAccess::default()).unwrap();
    let url = Arc::new(format!("data:image/png;base64,{TEST_PNG_BASE64}"));
    let video = MediaContentPart::VideoUrl {
        url: url.clone(),
        uuid: None,
        fps: None,
        num_frames: None,
        max_long_side_pixel: None,
    };
    let items = (fetcher.fetch_all(vec![png_part(url.as_str(), None), video], |_| false))
        .await
        .unwrap();
    assert_ne!(items[0].key, items[1].key);
}

#[test]
fn media_config_without_a_served_family_fails_launch_unless_media_is_disabled() {
    let config = json!({"model_type": "unknown_vl"});
    let files = [("preprocessor_config.json", json!({"patch_size": 14}))];
    let load = |limits| {
        load(
            config.clone(),
            &files,
            limits,
            &HashMap::new(),
            &MediaAccess::default(),
        )
    };
    expect![[r#"the Rust frontend cannot serve multimodal input for model `test-model` (model_type `unknown_vl`); pass --language-model-only to serve it as a text-only model, or set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend: no native processor for model_type "unknown_vl""#]].assert_eq(&load(HashMap::new()).err().unwrap().to_report_string());

    let disabled = MODALITIES.map(|modality| (modality, MmLimitSpec::Count(0)));
    assert!(load(HashMap::from(disabled)).unwrap().is_none());
}

#[test]
fn processor_config_without_media_sections_is_text_only() {
    let files = [(
        "processor_config.json",
        json!({"processor_class": "AutoProcessor"}),
    )];
    let config = json!({"model_type": "text_model"});
    assert!(
        load(
            config,
            &files,
            HashMap::new(),
            &HashMap::new(),
            &MediaAccess::default()
        )
        .unwrap()
        .is_none()
    );
}

/// A dmm family runs `mm_processor_kwargs` as patches on the processor
/// config of each modality.
#[tokio::test]
async fn processor_kwargs_patch_the_processor_configs_of_dmm_families() {
    let load_with = |files: &[(&str, Value)], kwargs: Value| {
        let kwargs = serde_json::from_value(kwargs).unwrap();
        load(
            qwen3_vl_config(),
            files,
            HashMap::new(),
            &kwargs,
            &MediaAccess::default(),
        )
    };
    let image_tokens = async |kwargs| {
        let info = load_with(&qwen3_vl_files(), kwargs).unwrap().unwrap();
        let (_, features) = prepare(&info, vec![test_png()], None).await.unwrap();
        features[0].mm_position.length
    };
    let size = json!({"size": {"longest_edge": 1024, "shortest_edge": 1024}});
    let capped = json!({"images_kwargs": size});
    expect![[r#"
        (
            64,
            1,
        )
    "#]]
    .assert_debug_eq(&(image_tokens(json!({})).await, image_tokens(capped).await));

    let image_config_only = (qwen3_vl_files().into_iter())
        .filter(|(name, _)| *name != "video_preprocessor_config.json")
        .collect::<Vec<_>>();
    let scoped = json!({"videos_kwargs": size});
    let error = load_with(&image_config_only, scoped).err().unwrap();
    expect!["multimodal preprocessing error: mm_processor_kwargs.videos_kwargs differs from images_kwargs, but this model reads its video and image processor configs from one file"].assert_eq(&error.to_report_string());

    let refused = [
        json!({"max_pixels": 1003520}),
        json!({"audio_kwargs": {"sampling_rate": 8000}}),
    ]
    .map(|kwargs| load_with(&qwen3_vl_files(), kwargs).err().unwrap().to_report_string());
    expect![[r#"
        [
            "the Rust frontend cannot serve multimodal input for model `test-model` (model_type `qwen3_vl`); pass --language-model-only to serve it as a text-only model, or set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend: the spec takes no video",
            "multimodal preprocessing error: mm_processor_kwargs.audio_kwargs is not supported",
        ]
    "#]].assert_debug_eq(&refused);
}

#[test]
fn processor_kwargs_merge_into_the_checkpoint_keys_by_scope() {
    let checkpoint = json!({"resample": 2, "size": {"shortest_edge": 1, "longest_edge": 2}});
    let kwargs = serde_json::from_value::<HashMap<String, Value>>(json!({
        "resample": 3,
        "images_kwargs": {"size": {"longest_edge": 5}},
        "videos_kwargs": {"fps": 1},
    }))
    .unwrap();
    let merged = resolve_processor_config_overrides(
        checkpoint.as_object().unwrap().clone(),
        &kwargs,
        "images_kwargs",
    )
    .unwrap();
    assert_eq!(
        merged,
        json!({"resample": 3, "size": {"shortest_edge": 1, "longest_edge": 5}})
    );

    let text = HashMap::from([("text_kwargs".to_owned(), json!({"padding": true}))]);
    let error = resolve_processor_config_overrides(Default::default(), &text, "images_kwargs");
    assert_eq!(
        error.unwrap_err().to_report_string(),
        "multimodal preprocessing error: mm_processor_kwargs.text_kwargs is not supported"
    );
}

#[test]
fn processor_sections_take_precedence_over_legacy_files() {
    let dir = tempfile::tempdir().unwrap();
    let legacy = dir.path().join("preprocessor_config.json");
    let combined = dir.path().join("processor_config.json");
    fs::write(&legacy, r#"{"patch_size": 14}"#).unwrap();
    fs::write(
        &combined,
        r#"{"image_processor": {"patch_size": 16}, "video_processor": null}"#,
    )
    .unwrap();
    let load = |section| {
        load_preprocessor_config(
            Some(&legacy),
            "preprocessor_config.json",
            Some(&combined),
            section,
        )
        .unwrap()
        .map(Value::Object)
    };
    assert_eq!(load("image_processor"), Some(json!({"patch_size": 16})));
    assert_eq!(load("video_processor"), Some(json!({"patch_size": 14})));
}

#[test]
fn processor_configs_accept_python_json_non_finite_literals() {
    let dir = tempfile::tempdir().unwrap();
    let legacy = dir.path().join("preprocessor_config.json");
    let combined = dir.path().join("processor_config.json");
    fs::write(&legacy, r#"{"sampling_rate":8000,"max_value":Infinity}"#).unwrap();
    fs::write(
        &combined,
        r#"{"image_processor":{"sampling_rate":24000,"min_value":-Infinity},"eps":NaN}"#,
    )
    .unwrap();
    let load = |combined: Option<&Path>| {
        load_preprocessor_config(
            Some(&legacy),
            "preprocessor_config.json",
            combined,
            "image_processor",
        )
        .unwrap()
        .unwrap()
    };
    assert_eq!(load(Some(&combined))["sampling_rate"], 24000);
    assert_eq!(load(None)["sampling_rate"], 8000);
}

#[test]
fn input_audio_uses_connector_data_urls() {
    assert_eq!(
        input_audio_data_url("AAAA", Some(InputAudioFormat::Wav)),
        "data:audio/wav;base64,AAAA"
    );
    assert_eq!(
        input_audio_data_url("BBBB", Some(InputAudioFormat::Mp3)),
        "data:audio/mpeg;base64,BBBB"
    );
    assert_eq!(
        input_audio_data_url("CCCC", None),
        "data:application/octet-stream;base64,CCCC"
    );
}

#[test]
fn extract_media_parts_uses_request_order_or_explicit_selection() {
    let request = ChatRequest {
        messages: vec![
            ChatMessage::user(vec![
                ChatContentPart::text("before image"),
                ChatContentPart::ImageUrl {
                    image_url: "data:image/png;base64,image-b".to_string(),
                    detail: None,
                    uuid: Some("image-b".to_string()),
                },
            ]),
            ChatMessage::user(vec![ChatContentPart::ImageUrl {
                image_url: "data:image/png;base64,image-a".to_string(),
                detail: None,
                uuid: Some("image-a".to_string()),
            }]),
            ChatMessage::assistant_text("answer"),
            ChatMessage::user("follow-up"),
        ],
        ..ChatRequest::for_test()
    };
    let media_order = [
        MediaPartSource {
            message_index: 1,
            content_part_index: 0,
        },
        MediaPartSource {
            message_index: 0,
            content_part_index: 1,
        },
    ];

    let selections = [None, Some(&media_order[..]), Some(&[][..])];
    let uuids = selections.map(|order| {
        extract_media_parts(&request, order)
            .unwrap()
            .into_iter()
            .map(|part| match part {
                MediaContentPart::ImageUrl { uuid, .. } => uuid,
                _ => panic!("expected image URL"),
            })
            .collect::<Vec<_>>()
    });

    expect_test::expect![[r#"
        [
            [
                Some(
                    "image-b",
                ),
                Some(
                    "image-a",
                ),
            ],
            [
                Some(
                    "image-a",
                ),
                Some(
                    "image-b",
                ),
            ],
            [],
        ]
    "#]]
    .assert_debug_eq(&uuids);
}

fn image_url_part() -> MediaContentPart {
    MediaContentPart::ImageUrl {
        url: "https://example.com/image.png".to_string().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    }
}

#[test]
fn validate_mm_limits_ignores_text_parts() {
    let info = qwen3_vl_info();
    let parts = vec![
        MediaContentPart::Text {
            text: "hello".to_string(),
        },
        MediaContentPart::Text {
            text: "world".to_string(),
        },
    ];
    assert!(info.validate_mm_limits(&parts).is_ok());
}

#[test]
fn validate_mm_limits_enforces_default_limit_for_unconfigured_modalities() {
    let info = qwen3_vl_info();

    let at_limit: Vec<_> = std::iter::repeat_with(image_url_part).take(999).collect();
    assert!(info.validate_mm_limits(&at_limit).is_ok());

    let over_limit: Vec<_> = std::iter::repeat_with(image_url_part).take(1_000).collect();
    let error = info.validate_mm_limits(&over_limit).unwrap_err();
    assert_eq!(
        error.to_report_string(),
        "At most 999 image(s) may be provided in one prompt."
    );
}

#[test]
fn validate_mm_limits_explicit_limit_overrides_default() {
    let info = qwen3_vl_info_with_limits(HashMap::from([(
        MmModality::Image,
        MmLimitSpec::Count(2000),
    )]));
    let parts: Vec<_> = std::iter::repeat_with(image_url_part).take(2000).collect();
    assert!(info.validate_mm_limits(&parts).is_ok());

    let over: Vec<_> = std::iter::repeat_with(image_url_part).take(2001).collect();
    let error = info.validate_mm_limits(&over).unwrap_err();
    assert_eq!(
        error.to_report_string(),
        "At most 2000 image(s) may be provided in one prompt."
    );
}

#[test]
fn validate_mm_limits_enforces_configured_limit_at_the_boundary() {
    let info =
        qwen3_vl_info_with_limits(HashMap::from([(MmModality::Image, MmLimitSpec::Count(1))]));
    assert!(info.validate_mm_limits(&[image_url_part()]).is_ok());

    let error = info.validate_mm_limits(&[image_url_part(), image_url_part()]).unwrap_err();
    assert_eq!(
        error.to_report_string(),
        "At most 1 image(s) may be provided in one prompt."
    );
    // Confirms the HTTP-mapping bug found during implementation stays fixed:
    // this must map to 400, not 500.
    assert!(error.kind().is_invalid_request());
}

#[test]
fn validate_mm_limits_counts_image_embeds_against_the_image_limit() {
    let info =
        qwen3_vl_info_with_limits(HashMap::from([(MmModality::Image, MmLimitSpec::Count(1))]));
    let image_embeds_part = MediaContentPart::ImageEmbeds {
        payload: serde_json::Value::String("AAAA".to_string()),
        uuid: None,
    };

    let error = info.validate_mm_limits(&[image_url_part(), image_embeds_part]).unwrap_err();
    assert_eq!(
        error.to_report_string(),
        "At most 1 image(s) may be provided in one prompt."
    );
}

/// An options object without a `count` falls back to the default limit
/// (999), so small counts still pass.
#[test]
fn validate_mm_limits_count_less_options_object_uses_default_limit() {
    let info = qwen3_vl_info_with_limits(HashMap::from([(
        MmModality::Image,
        MmLimitSpec::Options {
            count: None,
            extra: BTreeMap::from([("width".to_string(), serde_json::json!(512))]),
        },
    )]));

    assert!(info.validate_mm_limits(&[image_url_part(), image_url_part()]).is_ok());

    let over_default: Vec<_> = std::iter::repeat_with(image_url_part).take(1_000).collect();
    let error = info.validate_mm_limits(&over_default).unwrap_err();
    assert_eq!(
        error.to_report_string(),
        "At most 999 image(s) may be provided in one prompt."
    );
}

fn video_url_part() -> MediaContentPart {
    MediaContentPart::VideoUrl {
        url: "https://example.com/clip.mp4".to_string().into(),
        uuid: None,
        fps: None,
        num_frames: None,
        max_long_side_pixel: None,
    }
}

/// A model's default item cap applies to a modality that
/// `--limit-mm-per-prompt` gives no count, as in Python.
#[test]
fn validate_mm_limits_applies_the_model_default_without_a_configured_count() {
    let videos = |count| std::iter::repeat_with(video_url_part).take(count).collect::<Vec<_>>();
    let count_less_options = MmLimitSpec::Options {
        count: None,
        extra: BTreeMap::from([("num_frames".to_string(), serde_json::json!(4))]),
    };

    for info in [
        qwen3_vl_info(),
        qwen3_vl_info_with_limits(HashMap::from([(MmModality::Video, count_less_options)])),
    ] {
        assert!(info.validate_mm_limits(&videos(32)).is_ok());
        let error = info.validate_mm_limits(&videos(33)).unwrap_err();
        assert_eq!(
            error.to_report_string(),
            "At most 32 video(s) may be provided in one prompt."
        );
    }

    let configured =
        qwen3_vl_info_with_limits(HashMap::from([(MmModality::Video, MmLimitSpec::Count(64))]));
    assert!(configured.validate_mm_limits(&videos(64)).is_ok());

    // The default follows the checkpoint's architecture.
    let mut config = qwen3_vl_config();
    config["model_type"] = "qwen2_5_vl".into();
    let qwen2_5_vl = load(
        config,
        &qwen3_vl_files(),
        HashMap::new(),
        &HashMap::new(),
        &MediaAccess::default(),
    )
    .unwrap()
    .unwrap();
    assert!(qwen2_5_vl.validate_mm_limits(&videos(999)).is_ok());
}

fn parse_limits(json: &str) -> MmLimitPerPrompt {
    serde_json::from_str(json).expect("limit map should parse")
}

#[test]
fn limit_map_parses_both_shapes_python_accepts() {
    let limits = parse_limits(r#"{"image": 16, "video": {"count": 1, "num_frames": 32}}"#);

    assert_eq!(limits[&MmModality::Image].count(), Some(16));
    assert_eq!(limits[&MmModality::Video].count(), Some(1));
    assert_eq!(limits.get(&MmModality::Audio), None);
}

#[test]
fn limit_map_rejects_keys_python_does_not_accept() {
    assert!(serde_json::from_str::<MmLimitPerPrompt>(r#"{"image_embeds": 1}"#).is_err());
}

/// Managed mode forwards this map back to Python as JSON, where
/// `BaseDummyOptions.count` is a non-optional `int` under `extra="forbid"`.
/// Emitting `"count": null` would make the engine subprocess fail to start.
#[test]
fn limit_map_round_trips_without_emitting_a_null_count() {
    let source = r#"{"video":{"num_frames":32}}"#;
    let encoded = serde_json::to_string(&parse_limits(source)).expect("map should serialize");

    assert_eq!(encoded, source);
}

/// Renderer producing one `<|image_pad|>` placeholder for the request's
/// single image part.
struct PadRenderer;

impl ChatRenderer for PadRenderer {
    fn render(&self, _request: &ChatRequest) -> Result<RenderedPrompt> {
        Ok(RenderedPrompt {
            prompt: Prompt::Text("a<|image_pad|>b".to_string()),
            media_order: None,
            effective_template_kwargs: HashMap::new(),
        })
    }
}

struct MmTestBackend {
    info: MultimodalModelInfo,
}

impl ChatBackend for MmTestBackend {
    fn chat_renderer(&self) -> DynChatRenderer {
        Arc::new(PadRenderer)
    }

    fn multimodal_model_info(&self) -> Option<&MultimodalModelInfo> {
        Some(&self.info)
    }

    fn new_chat_output_processor(
        &self,
        _request: &mut ChatRequest,
        _options: NewChatOutputProcessorOptions,
    ) -> Result<DynChatOutputProcessor> {
        Err(Error::ChatTemplate(
            "test backend has no output processor".to_string(),
        ))
    }
}

fn image_request() -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage::user(vec![
            ChatContentPart::text("describe"),
            ChatContentPart::ImageUrl {
                image_url: format!("data:image/png;base64,{TEST_PNG_BASE64}"),
                detail: None,
                uuid: None,
            },
        ])],
        ..ChatRequest::for_test()
    }
}

#[tokio::test]
async fn prepare_for_tokenization_bypasses_mm_processor_cache() {
    let cache = test_shm_cache(4 * 1024 * 1024);
    let processor = ChatRequestProcessor {
        mm_processor_cache: Some(Arc::clone(&cache)),
        ..ChatRequestProcessor::new(
            Arc::new(MmTestBackend {
                info: qwen3_vl_info(),
            }),
            Some(ModelDtype::Float32),
        )
    };

    let text_request = processor
        .prepare_for_tokenization(image_request())
        .await
        .expect("tokenize preparation should succeed");
    let Prompt::TokenIds(token_ids) = &text_request.prompt else {
        panic!("multimodal prompts are tokenized in chat");
    };
    assert_eq!(token_ids[0], u32::from(b'a'));
    assert!(
        token_ids.len() > 3,
        "the image placeholder should be expanded"
    );
    let features = text_request.mm_features.as_ref().expect("mm features");
    assert_eq!(features.len(), 1);
    assert!(
        !is_address_item(features[0].data.as_ref().expect("feature data")),
        "tokenize must send inline feature data"
    );
    assert_eq!(
        cache.cached_len(),
        0,
        "tokenize must not put into the shm cache"
    );
}

/// Media preparation waits for a free media permit, so a burst of media
/// requests holds at most that many requests' media at once.
#[tokio::test]
async fn media_preparation_waits_for_a_media_permit() {
    let processor = ChatRequestProcessor::new(
        Arc::new(MmTestBackend {
            info: qwen3_vl_info(),
        }),
        Some(ModelDtype::Float32),
    )
    .with_media_concurrency(std::num::NonZeroUsize::MIN);

    let held = processor.media_permits.acquire().await.unwrap();
    let mut prepare = std::pin::pin!(processor.prepare_for_tokenization(image_request()));
    // No completion signal exists while waiting, so a bounded wait stands
    // in: preparing this 64x64 image takes milliseconds once it may start.
    let wait = tokio::time::timeout(std::time::Duration::from_millis(200), &mut prepare);
    assert!(wait.await.is_err(), "media prepared without a permit");
    drop(held);
    let text_request = prepare.await.expect("media preparation should succeed");
    assert_eq!(
        text_request.mm_features.map(|features| features.len()),
        Some(1)
    );
}
