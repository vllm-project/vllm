// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Muse Spark through the frontend's multimodal preparation.

use std::collections::HashMap;
use std::fs;
use std::sync::Arc;

use llm_multimodal::{AudioClip, Modality, VideoClip};
use vllm_chat::multimodal::{MultimodalConfigFiles, MultimodalModelInfo, test_util as mm};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_tokenizer::test_utils::TestTokenizer;

use crate::registry;
use crate::test_utils::mm_test_info as test_info;

// Token IDs from the Muse Spark Open checkpoint's `tokenizer_config.json`.
fn muse_spark_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<|audio|>", 200038)
        .with_regular_token("<|image_start|>", 200080)
        .with_regular_token("<|image_end|>", 200081)
        .with_regular_token("<|vid_start|>", 200082)
        .with_regular_token("<|vid_end|>", 200083)
        .with_regular_token("<|vid_frame_separator|>", 200087)
        .with_regular_token("<|image|>", 200090)
        .with_regular_token("<|video|>", 200091)
        .with_regular_token("<|patch|>", 200092)
        .with_regular_token("<|soft_audio_start|>", 201463)
        .with_regular_token("<|soft_audio_end|>", 201464)
}

fn muse_spark_info() -> MultimodalModelInfo {
    let config = serde_json::json!({
        "model_type": "muse_spark",
        "audio_config": {"patch_sizes": [16, 6, 5, 4]},
    });
    test_info("muse_spark", config, muse_spark_tokenizer())
}

#[tokio::test]
async fn muse_spark_combined_processor_config_controls_media_features() {
    use llm_multimodal::audio::DecodedAudio;
    use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};
    use llm_multimodal::{AudioSource, VideoSource};

    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.json");
    let processor = dir.path().join("processor_config.json");
    fs::write(
        &config,
        r#"{"model_type":"muse_spark","audio_config":{"patch_sizes":[16,6,5,4]}}"#,
    )
    .unwrap();
    fs::write(
        &processor,
        r#"{
        "image_processor": {"patch_size":14,"merge_size":2},
        "video_processor": {"patch_size":14,"merge_size":2,"temporal_patch_size":2},
        "feature_extractor": {"sampling_rate":8000,"samples_per_token":80}
    }"#,
    )
    .unwrap();
    let info = MultimodalModelInfo::from_paths(
        "generic-checkpoint".to_owned(),
        Some("muse_spark".to_owned()),
        MultimodalConfigFiles {
            config: Some(&config),
            processor_config: Some(&processor),
            preprocessor_config: None,
            video_preprocessor_config: None,
        },
        Arc::new(muse_spark_tokenizer()),
        HashMap::new(),
        &std::collections::HashMap::new(),
        &Default::default(),
        &registry().multimodal,
    )
    .unwrap()
    .unwrap();
    let audio = Arc::new(AudioClip::new(
        bytes::Bytes::new(),
        DecodedAudio {
            samples: vec![0.25; 160],
            sample_rate: 16000,
        },
        AudioSource::InlineBytes,
        "audio".to_owned(),
    ));
    let prepared = mm::prepare_audios(&info, vec![audio]).await.unwrap();
    assert_eq!(prepared.replacements[0].tokens, [201463, 200038, 201464]);

    let frame_len = 3 * 28 * 28;
    let video = DecodedRgbVideo::new(
        bytes::Bytes::from(vec![128; frame_len * 2]),
        (0..2)
            .map(|index| DecodedRgbFrame {
                width: 28,
                height: 28,
                offset: index * frame_len,
                len: frame_len,
            })
            .collect(),
    );
    let clip = Arc::new(VideoClip::new_rgb_with_sample_fps(
        video,
        bytes::Bytes::new(),
        VideoSource::InlineBytes,
        "video".to_owned(),
        2.0,
    ));
    let prepared = mm::prepare_videos(&info, vec![clip], ModelDtype::Float32).await.unwrap();
    let token_ids = prepared.replacements[0].tokens.iter().map(|&id| id as u32).collect::<Vec<_>>();
    // Two frames uniformly sampled at 2 fps with temporal_patch_size=2
    // form one clip whose first frame is stamped at 0/2.0 = 0.00s.
    assert_eq!(
        mm::tokenizer(&info).decode(&token_ids, false).unwrap(),
        "<|vid_start|>Time: 0.00s<|video|><|vid_end|>"
    );
}

#[test]
fn muse_spark_resolves_all_modalities_with_model_kwarg_names() {
    let info = muse_spark_info();

    assert_eq!(info.placeholder_token(Modality::Image), Some("<|patch|>"));
    assert_eq!(info.placeholder_token(Modality::Video), Some("<|video|>"));
    assert_eq!(info.placeholder_token(Modality::Audio), Some("<|audio|>"));
    let image = mm::modality_support(&info, Modality::Image).unwrap();
    assert_eq!(image.marker_token_ids, vec![200092]);
    assert_eq!(image.embed_token_id, 200092); // <|patch|>
    let video = mm::modality_support(&info, Modality::Video).unwrap();
    assert_eq!(video.embed_token_id, 200091); // <|video|>
    let audio = mm::modality_support(&info, Modality::Audio).unwrap();
    assert_eq!(audio.embed_token_id, 200038); // <|audio|>

    // The MuseSpark engine reads its forward kwargs under model-specific
    // names rather than the per-modality defaults.
    assert_eq!(image.primary_key, "images");
    assert_eq!(video.primary_key, "videos");
    assert_eq!(audio.primary_key, "input_features");
}

#[test]
fn muse_spark_without_audio_encoder_disables_audio_lane_only() {
    let config = serde_json::json!({
        "model_type": "muse_spark",
        "audio_config": null,
    });
    let info = test_info("muse_spark", config, muse_spark_tokenizer());

    assert_eq!(info.placeholder_token(Modality::Image), Some("<|patch|>"));
    assert_eq!(info.placeholder_token(Modality::Video), Some("<|video|>"));
    assert!(mm::modality_support(&info, Modality::Audio).is_none());
}
