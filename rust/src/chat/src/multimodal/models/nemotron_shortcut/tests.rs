// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use image::{DynamicImage, Rgb, RgbImage};
use llm_multimodal::{PreProcessorConfig, VideoSamplingInfo, VideoSource};
use serde_json::json;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::*;
use crate::multimodal::MultimodalModelInfo;

fn model(t: usize, size: usize, spellings: &[&str]) -> MultimodalModelInfo {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.json");
    let processor = dir.path().join("processor_config.json");
    for (path, value) in [
        (
            &config,
            json!({"model_type":"nemotron4", "image_token_id":1000,
            "vision_config":{"patch_size":14}, "spatial_merge_size":2,
            "video_temporal_patch_size":t}),
        ),
        (
            &processor,
            json!({"image_processor":{"size":{"longest_edge":size}},
            "image_token":spellings[0], "image_break_token":spellings[1],
            "image_end_token":spellings[2]}),
        ),
    ] {
        std::fs::write(path, value.to_string()).unwrap();
    }
    let tokenizer = spellings
        .iter()
        .enumerate()
        .fold(TestTokenizer::new(), |tokenizer, (i, token)| {
            tokenizer.with_regular_token(*token, 1000 + i as u32)
        });
    MultimodalModelInfo::from_paths(
        "shortcut".into(),
        Some("nemotron4".into()),
        crate::multimodal::MultimodalConfigFiles {
            config: Some(&config),
            processor_config: Some(&processor),
            ..Default::default()
        },
        Arc::new(tokenizer),
        HashMap::new(),
        &HashMap::new(),
        &Default::default(),
        &crate::multimodal::models::test_helpers::builtin(),
    )
    .unwrap()
    .unwrap()
}

fn info(t: usize, size: usize) -> MultimodalModelInfo {
    model(t, size, &["<img>", "<image_break>", "</img>", "<video>"])
}

async fn prepare_video(
    info: &MultimodalModelInfo,
    clip: Arc<VideoClip>,
    dtype: ModelDtype,
    cache: Option<&crate::multimodal::MmProcessorCache>,
) -> crate::error::Result<crate::multimodal::PreparedMedia> {
    let support = info.video.as_ref().unwrap();
    let hash = format!("content:{}", clip.hash);
    info.prepare_media(
        Modality::Video,
        &support.placeholder,
        vec![(clip, hash)],
        cache,
        async |misses| {
            let mut results = Vec::new();
            for (clip, hash) in misses {
                results.push(info.preprocess_video_item(support, clip, hash, dtype).await?);
            }
            Ok(results.into_iter().unzip())
        },
    )
    .await
}

fn tensor(value: &MmKwargValue) -> &vllm_engine_core_client::protocol::tensor::WireTensor {
    let MmKwargValue::Tensor(tensor) = value else {
        panic!("expected tensor")
    };
    tensor
}

fn video_pixels(prepared: &crate::multimodal::PreparedMedia) -> &[MmKwargValue] {
    let MmKwargValue::List(frames) =
        prepared.items[0].data["pixel_values_videos"].data.as_ref().unwrap()
    else {
        panic!("expected frame list")
    };
    frames
}

fn clip(count: usize) -> Arc<VideoClip> {
    use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};
    let (width, height) = (84, 56);
    let len = width * height * 3;
    Arc::new(
        VideoClip::new_rgb_with_sample_fps(
            DecodedRgbVideo::new(
                (0..count * len)
                    .map(|i| ((i * 37 + i / len * 23) % 256) as u8)
                    .collect::<Vec<_>>()
                    .into(),
                (0..count)
                    .map(|i| DecodedRgbFrame {
                        width: width as u32,
                        height: height as u32,
                        offset: i * len,
                        len,
                    })
                    .collect(),
            ),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "video".into(),
            2.0,
        )
        .with_sampling(Some(VideoSamplingInfo {
            source_fps: 2.0,
            frame_indices: (0..count).collect(),
        })),
    )
}

/// The engine receives frame lists, F64 times, and exactly one grid per tubelet.
#[tokio::test]
async fn video_prompt_and_features_match_python_for_both_temporal_sizes() {
    for t in [1, 2] {
        let info = info(t, 56);
        let prepared = prepare_video(&info, clip(2), ModelDtype::Float32, None).await.unwrap();
        let ids: Vec<u32> = prepared.replacements[0].tokens.iter().map(|&n| n as u32).collect();
        let text = info.context.tokenizer().decode(&ids, false).unwrap();
        let row = "<img>".repeat(16);
        let visual = format!("{}{row}</img>", format!("{row}<image_break>").repeat(15));
        let expected = if t == 1 {
            format!(
                "This is a video:\nFrame 1 sampled at 0.00 seconds: {visual}\nFrame 2 sampled at 0.50 seconds: {visual}\n"
            )
        } else {
            format!(
                "This is a video:\nFrame 1 sampled at 0.00 seconds and frame 2 sampled at 0.50 seconds: {visual}\n"
            )
        };
        assert_eq!(text, expected);
        let data = &prepared.items[0].data;
        let pixels = video_pixels(&prepared);
        assert_eq!(pixels.len(), 2);
        assert!(pixels.iter().all(|frame| tensor(frame).shape == [3, 448, 448]));
        let times = tensor(data["video_timestamps"].data.as_ref().unwrap());
        assert_eq!(times.dtype.as_str(), "float64");
        assert_eq!(
            times.data.as_raw_view().unwrap().as_ref(),
            [0.0_f64, 0.5].into_iter().flat_map(f64::to_ne_bytes).collect::<Vec<_>>()
        );
        let mut tokens = vec![42, 1003];
        let ranges =
            crate::multimodal::expand::expand_prompt_token_ids(&mut tokens, &[prepared]).unwrap();
        let range = &ranges[&Modality::Video][0];
        assert_eq!(range.offset, 1);
        let mask = range.is_embed.as_ref().unwrap().data.as_raw_view().unwrap();
        assert_eq!(mask.iter().filter(|&&v| v == 1).count(), 512 / t);
        assert_eq!(mask.len(), ids.len());
    }
}

/// Cached ragged frame lists must retain their timestamped prompt and media identity.
#[tokio::test]
async fn video_cache_hit_preserves_frame_prompt_and_reuses_payload_address() {
    use crate::multimodal::cache::{is_address_item, test_shm_cache};

    for t in [1, 2] {
        let info = info(t, 56);
        let cache = test_shm_cache();
        let prepare = async |cache: Option<&crate::multimodal::MmProcessorCache>| {
            prepare_video(&info, clip(2), ModelDtype::BFloat16, cache).await.unwrap()
        };
        let inline = prepare(None).await;
        let cold = prepare(Some(&cache)).await;
        let hot = prepare(Some(&cache)).await;
        assert!(is_address_item(&cold.items[0].data));
        assert_eq!(hot.items[0].data, cold.items[0].data);
        assert_eq!(hot.items[0].mm_hash, inline.items[0].mm_hash);
        assert_eq!(hot.replacements[0].tokens, inline.replacements[0].tokens);
        assert_eq!(cache.cached_len(), 1);
        let error = info
            .prepare_videos(
                (0..2)
                    .map(|index| {
                        (
                            crate::multimodal::RawMediaInput::Deferred {
                                source: None,
                                cfg: Default::default(),
                                modality_index: index,
                            },
                            "content:video".into(),
                        )
                    })
                    .collect(),
                ModelDtype::BFloat16,
                Some(&cache),
            )
            .await
            .err()
            .expect("cache hits must not bypass the model's one-video limit");
        assert!(
            error.kind().is_invalid_request(),
            "unsupported video counts must return a request error"
        );
    }
}

/// Public media preparation must retain separate CHW shapes for differently sized images.
#[tokio::test]
async fn images_preserve_ragged_shapes_and_checkpoint_resize() {
    let info = model(1, 56, &["<vision>", "<row>", "<end>", "<video>"]);
    let parts = [(84, 56), (1, 1)]
        .into_iter()
        .map(|(w, h)| {
            let mut data = std::io::Cursor::new(Vec::new());
            DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb([255, 0, 0])))
                .write_to(&mut data, image::ImageFormat::Png)
                .unwrap();
            llm_multimodal::MediaContentPart::ImageData {
                data: data.into_inner(),
                mime_type: Some("image/png".into()),
                uuid: None,
                detail: None,
            }
        })
        .collect::<Vec<_>>();
    let mut prompt = vec![42, 1000, 43, 1000];
    let features = info
        .prepare_multimodal(parts, &mut prompt, ModelDtype::Float32, None, None)
        .await
        .unwrap();
    assert_eq!(features.len(), 2);
    assert_eq!(
        prompt,
        [42, 1000, 1000, 1001, 1000, 1000, 1002, 43, 1000, 1002]
    );
    let shapes: Vec<_> = features
        .iter()
        .map(|f| {
            tensor(f.data.as_ref().unwrap()["pixel_values"].data.as_ref().unwrap())
                .shape
                .clone()
        })
        .collect();
    assert_eq!(shapes, [vec![3, 56, 56], vec![3, 28, 28]]);
}

#[test]
fn video_geometry_matches_training_budget() {
    let config = json!({"vision_config":{"patch_size":14},"spatial_merge_size":2,"video_maintain_aspect_ratio":true});
    let p = Processor::new(&config, &PreProcessorConfig::default()).unwrap();
    assert_eq!(p.video_size(720, 1280).unwrap(), (336, 588));
    assert!(p.video_size(1, 10000).is_err());
    let mut config = config;
    config["video_target_num_patches"] = 1000.into();
    let p = Processor::new(&config, &PreProcessorConfig::default()).unwrap();
    assert_eq!(p.video_size(1, 1).unwrap(), (448, 448));
}

/// Legacy video text can merge with adjacent whitespace; replace it with a special marker first.
#[test]
fn legacy_video_marker_is_stable_at_chat_boundaries() {
    let info = model(1, 56, &["<img>", "<image_break>", "</img>"]);
    let part = llm_multimodal::MediaContentPart::VideoUrl {
        url: "https://example.com/video.mp4".to_owned().into(),
        uuid: None,
        fps: None,
        max_long_side_pixel: None,
    };
    assert_eq!(
        info.rewrite_rendered_markers("Watch <video> now".into(), &[part]),
        "Watch <image_break> now"
    );
}

/// Borrowed and materialized clips must match serial transforms, including concurrent requests.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn video_buffers_and_concurrency_preserve_serial_payloads() {
    for t in [1, 2] {
        let info = info(t, 56);
        let processor =
            Processor::new(&info.context.config, &PreProcessorConfig::default()).unwrap();
        for count in [1, 3, 6, 18, 35] {
            let rgb = clip(count);
            let images = rgb.materialized_frames().unwrap().into_owned();
            let owned = Arc::new(VideoClip {
                frames: images.clone(),
                rgb_video: None,
                ..(*rgb).clone()
            });
            let selected = match (t, count) {
                (2, 1) => vec![0, 0],
                (2, 3) => vec![0, 2],
                (_, 18 | 35) => (0..16).map(|i| i * (count - 1) / 15).collect(),
                _ => (0..count).collect(),
            };
            for dtype in [
                ModelDtype::Float32,
                ModelDtype::BFloat16,
                ModelDtype::Float16,
            ] {
                let expected: Vec<_> = selected
                    .iter()
                    .map(|&i| {
                        processor.preprocess(&images[i], true).unwrap().into_wire(dtype).unwrap()
                    })
                    .collect();
                let baseline = prepare_video(&info, Arc::clone(&owned), dtype, None).await.unwrap();
                assert_eq!(video_pixels(&baseline), expected);
                let times =
                    tensor(baseline.items[0].data["video_timestamps"].data.as_ref().unwrap());
                assert_eq!(
                    times.data.as_raw_view().unwrap().as_ref(),
                    selected
                        .iter()
                        .flat_map(|&i| (i as f64 / 2.0).to_ne_bytes())
                        .collect::<Vec<_>>()
                );
                let results = futures::future::join_all((0..4).map(|i| {
                    prepare_video(
                        &info,
                        Arc::clone(if i % 2 == 0 { &rgb } else { &owned }),
                        dtype,
                        None,
                    )
                }))
                .await;
                for result in results {
                    let actual = result.unwrap();
                    assert_eq!(
                        actual.replacements[0].tokens,
                        baseline.replacements[0].tokens
                    );
                    assert_eq!(actual.items[0].data, baseline.items[0].data);
                }
            }
        }
    }
}
