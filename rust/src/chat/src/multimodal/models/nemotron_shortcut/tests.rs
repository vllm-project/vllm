// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use image::{DynamicImage, Rgb, RgbImage};
use llm_multimodal::{PreProcessorConfig, VideoSamplingInfo, VideoSource};
use serde_json::json;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::*;
use crate::multimodal::{MultimodalModelInfo, TokenizerResolver};

fn info(t: usize, size: usize) -> MultimodalModelInfo {
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<img>", 1000)
        .with_regular_token("<image_break>", 1001)
        .with_regular_token("</img>", 1002)
        .with_regular_token("<video>", 1003);
    let context = MultimodalModelContext {
        model_id: "nemotron-shortcut-test".into(),
        model_type: Some("nemotron4".into()),
        config: json!({"model_type":"nemotron4", "vision_config":{"patch_size":14},
            "spatial_merge_size":2,"video_temporal_patch_size":t}),
        tokenizer: TokenizerResolver(Arc::new(tokenizer)),
    };
    MultimodalModelInfo::from_loaded(
        context,
        &SPEC,
        PreProcessorConfig::from_value(json!({"size":{"longest_edge":size}})).unwrap(),
        PreProcessorConfig::default(),
        PreProcessorConfig::default(),
        HashMap::new(),
    )
    .unwrap()
    .unwrap()
}

fn clip(frames: usize) -> Arc<VideoClip> {
    Arc::new(
        VideoClip::new_with_sample_fps(
            (0..frames)
                .map(|_| DynamicImage::ImageRgb8(RgbImage::from_pixel(84, 56, Rgb([120, 30, 200]))))
                .collect(),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "video".into(),
            2.0,
        )
        .with_sampling(Some(VideoSamplingInfo {
            source_fps: 2.0,
            frame_indices: (0..frames).collect(),
        })),
    )
}

/// The engine receives frame lists, F64 times, and exactly one grid per tubelet.
#[tokio::test]
async fn video_prompt_and_features_match_python_for_both_temporal_sizes() {
    for t in [1, 2] {
        let info = info(t, 56);
        let prepared = info
            .prepare_videos(vec![clip(2)], vec![None], ModelDtype::Float32, None, None)
            .await
            .unwrap();
        let ids: Vec<u32> = prepared.replacements[0].tokens.iter().map(|&n| n as u32).collect();
        let text = info.context.tokenizer().decode(&ids, false).unwrap();
        let visual = (0..16)
            .map(|i| {
                format!(
                    "{}{}",
                    "<img>".repeat(16),
                    if i == 15 { "</img>" } else { "<image_break>" }
                )
            })
            .collect::<String>();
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
        let Some(MmKwargValue::List(pixels)) = data["pixel_values_videos"].data.as_ref() else {
            panic!("video must be a ragged frame list")
        };
        assert_eq!(pixels.len(), 2);
        for frame in pixels {
            let MmKwargValue::Tensor(tensor) = frame else {
                panic!("frame must be a tensor")
            };
            assert_eq!(tensor.shape, [3, 448, 448]);
        }
        let Some(MmKwargValue::Tensor(times)) = data["video_timestamps"].data.as_ref() else {
            panic!("missing times")
        };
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

#[tokio::test]
async fn video_pads_short_clips_and_caps_long_clips() {
    let info = info(2, 56);
    for (n, expected) in [(1, 2), (3, 2), (35, 16)] {
        let prepared = info
            .prepare_videos(vec![clip(n)], vec![None], ModelDtype::BFloat16, None, None)
            .await
            .unwrap();
        let Some(MmKwargValue::List(frames)) =
            prepared.items[0].data["pixel_values_videos"].data.as_ref()
        else {
            panic!()
        };
        assert_eq!(frames.len(), expected);
        let MmKwargValue::Tensor(frame) = &frames[0] else {
            panic!()
        };
        assert_eq!(frame.dtype.as_str(), "bfloat16");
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
            info.prepare_videos(vec![clip(2)], vec![None], ModelDtype::BFloat16, cache, None)
                .await
                .unwrap()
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
                vec![clip(2), clip(2)],
                vec![None, None],
                ModelDtype::BFloat16,
                Some(&cache),
                None,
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

/// Concurrent clips must retain serial pixel bytes, frame order and padded times.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn parallel_video_preprocessing_preserves_serial_frame_payloads() {
    for (t, count) in [(1, 6), (2, 6), (2, 1)] {
        let info = info(t, 56);
        let processor =
            Processor::new(&info.context.config, &PreProcessorConfig::default()).unwrap();
        let frames: Vec<_> = (0..count)
            .map(|i| {
                DynamicImage::ImageRgb8(RgbImage::from_pixel(
                    84,
                    56,
                    Rgb([23 * i as u8, 255 - 17 * i as u8, 31 * i as u8]),
                ))
            })
            .collect();
        let indices = if count == 1 {
            vec![0, 0]
        } else {
            (0..count).collect()
        };
        let expected: Vec<_> = indices
            .iter()
            .map(|&i| {
                let pixels = processor.preprocess(&frames[i], true).unwrap();
                rmp_serde::to_vec(&pixels.into_wire(ModelDtype::BFloat16).unwrap()).unwrap()
            })
            .collect();
        let clip = Arc::new(
            VideoClip::new_with_sample_fps(
                frames,
                bytes::Bytes::new(),
                VideoSource::InlineBytes,
                "ordered-video".into(),
                3.0,
            )
            .with_sampling(Some(VideoSamplingInfo {
                source_fps: 3.0,
                frame_indices: (0..count).map(|i| 3 * i + 1).collect(),
            })),
        );
        for concurrency in [1, 4, 8] {
            let budget = Arc::new(VideoWorkBudget::new(concurrency.max(4), 8));
            let mut work = Vec::new();
            for _ in 0..concurrency {
                work.push(budget.acquire().await.unwrap());
            }
            let results = futures::future::join_all(work.into_iter().map(|work| {
                info.prepare_videos(
                    vec![Arc::clone(&clip)],
                    vec![None],
                    ModelDtype::BFloat16,
                    None,
                    Some(work),
                )
            }))
            .await;
            for result in results {
                let prepared = result.unwrap();
                let Some(MmKwargValue::List(frames)) =
                    &prepared.items[0].data["pixel_values_videos"].data
                else {
                    panic!("video must retain a ragged frame list")
                };
                let actual: Vec<_> = frames.iter().map(|v| rmp_serde::to_vec(v).unwrap()).collect();
                assert_eq!(actual, expected);
                let Some(MmKwargValue::Tensor(times)) =
                    &prepared.items[0].data["video_timestamps"].data
                else {
                    panic!("video must retain timestamps")
                };
                let expected_times: Vec<_> =
                    indices.iter().map(|&i| i as f64 + 1.0 / 3.0).collect();
                let expected_times =
                    vllm_engine_core_client::protocol::tensor::WireTensor::from_raw(
                        vllm_engine_core_client::protocol::dtype::TensorDtype::F64,
                        vec![indices.len()],
                        expected_times.into_iter().flat_map(f64::to_ne_bytes).collect(),
                    );
                assert_eq!(
                    rmp_serde::to_vec(times).unwrap(),
                    rmp_serde::to_vec(&expected_times).unwrap()
                );
            }
        }
    }
}

/// Cancelling an HTTP waiter must not admit another clip while its CPU task still runs.
#[tokio::test]
async fn video_admission_survives_cancelled_waiters_and_releases_failed_work() {
    use std::time::Duration;
    use tokio::sync::oneshot;

    struct DecodedDropProbe {
        budget: Arc<VideoWorkBudget>,
        freed: Arc<std::sync::atomic::AtomicBool>,
    }
    impl Drop for DecodedDropProbe {
        fn drop(&mut self) {
            assert_eq!(self.budget.permits.available_permits(), 0);
            self.freed.store(true, Ordering::Release);
        }
    }

    let budget = Arc::new(VideoWorkBudget::new(1, 1));
    let freed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let decoded = DecodedDropProbe {
        budget: Arc::clone(&budget),
        freed: Arc::clone(&freed),
    };
    let worker_budget = Arc::clone(&budget);
    let (started, ready) = oneshot::channel();
    let (finish, blocked) = std::sync::mpsc::channel();
    let waiter = tokio::spawn(async move {
        let work = worker_budget.acquire().await.unwrap();
        work.run(async move {
            tokio::task::spawn_blocking(move || {
                started.send(()).unwrap();
                blocked.recv().unwrap();
                Ok(decoded)
            })
            .await
            .unwrap()
        })
        .await
    });
    ready.await.unwrap();
    waiter.abort();
    assert!(waiter.await.is_err_and(|error| error.is_cancelled()));
    assert_eq!(budget.permits.available_permits(), 0);
    finish.send(()).unwrap();
    let work = tokio::time::timeout(Duration::from_secs(5), budget.acquire())
        .await
        .unwrap()
        .unwrap();
    assert!(freed.load(Ordering::Acquire));
    assert!(work.run(async { Err::<(), _>(multimodal!("invalid video")) }).await.is_err());
    drop(work);
    let valid = budget.acquire().await.unwrap();
    assert_eq!(valid.parallel_frames(1), 1);
    drop(valid);

    // Mirror a mixed request: the image fetch fails while native video decode
    // is still running in the other branch of try_join.
    let worker_budget = Arc::clone(&budget);
    let (started, ready) = oneshot::channel();
    let (finish, blocked) = std::sync::mpsc::channel();
    let peer_failure = tokio::spawn(async move {
        let work = worker_budget.acquire().await.unwrap();
        tokio::try_join!(
            async {
                ready.await.unwrap();
                Err::<(), _>(multimodal!("image fetch failed"))
            },
            work.run(async move {
                tokio::task::spawn_blocking(move || {
                    started.send(()).unwrap();
                    blocked.recv().unwrap();
                    Ok(())
                })
                .await
                .unwrap()
            }),
        )
    });
    assert!(peer_failure.await.unwrap().is_err());
    assert_eq!(budget.permits.available_permits(), 0);
    finish.send(()).unwrap();
    let valid = tokio::time::timeout(Duration::from_secs(5), budget.acquire())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(valid.parallel_frames(1), 1);
}

/// Public media preparation must retain separate CHW shapes for differently sized images.
#[tokio::test]
async fn images_preserve_ragged_shapes_and_checkpoint_resize() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.json");
    let processor = dir.path().join("processor_config.json");
    std::fs::write(&config,json!({"model_type":"nemotron4","image_token_id":1000,"vision_config":{"patch_size":14},"spatial_merge_size":2}).to_string()).unwrap();
    std::fs::write(
        &processor,
        json!({"image_processor":{"size":{"longest_edge":56}}}).to_string(),
    )
    .unwrap();
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<img>", 1000)
        .with_regular_token("<image_break>", 1001)
        .with_regular_token("</img>", 1002)
        .with_regular_token("<video>", 1003);
    let info = MultimodalModelInfo::from_paths(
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
    )
    .unwrap()
    .unwrap();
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
    let original_parts = parts.clone();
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
            let Some(MmKwargValue::Tensor(p)) =
                f.data.as_ref().unwrap()["pixel_values"].data.as_ref()
            else {
                panic!()
            };
            p.shape.clone()
        })
        .collect();
    assert_eq!(shapes, [vec![3, 56, 56], vec![3, 28, 28]]);

    let cache = crate::multimodal::cache::test_shm_cache();
    let prepare_cached = async || {
        let mut prompt = vec![42, 1000, 43, 1000];
        let features = info
            .prepare_multimodal(
                original_parts.clone(),
                &mut prompt,
                ModelDtype::Float32,
                None,
                Some(&cache),
            )
            .await
            .unwrap();
        (prompt, features)
    };
    let cold = prepare_cached().await;
    let hot = prepare_cached().await;
    assert_eq!(hot, cold);
    assert_eq!(hot.0, prompt);
    assert!(hot.1.iter().all(|feature| {
        crate::multimodal::cache::is_address_item(feature.data.as_ref().unwrap())
    }));
    assert_eq!(cache.cached_len(), 2);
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
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<img>", 1000)
        .with_regular_token("<image_break>", 1001)
        .with_regular_token("</img>", 1002);
    let mut config = json!({"model_type":"nemotron4","image_token_id":1000});
    resolve_media_tokens(&mut config, None, None, &tokenizer).unwrap();
    let context = MultimodalModelContext {
        model_id: "shortcut".into(),
        model_type: Some("nemotron4".into()),
        config,
        tokenizer: TokenizerResolver(Arc::new(tokenizer)),
    };
    let info = MultimodalModelInfo::from_loaded(
        context,
        &SPEC,
        PreProcessorConfig::default(),
        PreProcessorConfig::default(),
        PreProcessorConfig::default(),
        HashMap::new(),
    )
    .unwrap()
    .unwrap();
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

/// Decode a generated lossless clip without adding a binary fixture to the repository.
#[tokio::test]
#[ignore = "requires FFmpeg and FFprobe"]
async fn encoded_video_builds_engine_features() {
    let temporary = tempfile::tempdir().unwrap();
    let clip_path = temporary.path().join("clip.mkv");
    let encoded = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=84x56:r=2:d=1",
            "-threads",
            "2",
            "-c:v",
            "ffv1",
            "-f",
            "matroska",
        ])
        .arg(&clip_path)
        .output()
        .expect("FFmpeg should generate a synthetic clip");
    assert!(
        encoded.status.success(),
        "{}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    let bytes = std::fs::read(clip_path).unwrap();
    for temporal in [1, 2] {
        let info = info(temporal, 56);
        let video = llm_multimodal::MediaContentPart::VideoData {
            data: bytes.clone(),
            mime_type: Some("video/matroska".into()),
            uuid: None,
        };
        let mut prompt = vec![42, 1003];
        let features = info
            .prepare_multimodal(vec![video], &mut prompt, ModelDtype::Float32, None, None)
            .await
            .unwrap();
        assert_eq!(features.len(), 1);
        let feature = &features[0];
        assert_eq!(feature.mm_position.offset, 1);
        let mask = feature.mm_position.is_embed.as_ref().unwrap().data.as_raw_view().unwrap();
        assert_eq!(
            mask.iter().filter(|&&value| value == 1).count(),
            512 / temporal
        );
        let Some(MmKwargValue::Tensor(times)) =
            feature.data.as_ref().unwrap()["video_timestamps"].data.as_ref()
        else {
            panic!("missing times")
        };
        assert_eq!(
            times.data.as_raw_view().unwrap().as_ref(),
            [0.0_f64, 0.5].into_iter().flat_map(f64::to_ne_bytes).collect::<Vec<_>>()
        );
    }
}

/// Borrowed decoder buffers preserve frame selection, padding, and final engine tensors.
#[tokio::test]
async fn borrowed_rgb_video_matches_materialized_frames() {
    use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};

    for t in [1, 2] {
        for count in [1, 3, 18] {
            let (width, height) = (84, 56);
            let frame_len = width * height * 3;
            let bytes = (0..count * frame_len)
                .map(|i| ((i * 37 + i / frame_len * 23) % 256) as u8)
                .collect::<Vec<_>>();
            let rgb = VideoClip::new_rgb_with_sample_fps(
                DecodedRgbVideo::new(
                    bytes.into(),
                    (0..count)
                        .map(|i| DecodedRgbFrame {
                            width: width as u32,
                            height: height as u32,
                            offset: i * frame_len,
                            len: frame_len,
                        })
                        .collect(),
                ),
                bytes::Bytes::new(),
                VideoSource::InlineBytes,
                "video".into(),
                2.0,
            )
            .with_sampling(Some(VideoSamplingInfo {
                source_fps: 30.0,
                frame_indices: (0..count).map(|i| i * 15).collect(),
            }));
            let images = VideoClip::new_with_sample_fps(
                rgb.materialized_frames().unwrap().into_owned(),
                bytes::Bytes::new(),
                VideoSource::InlineBytes,
                "video".into(),
                2.0,
            )
            .with_sampling(rgb.sampling.clone());
            let model = info(t, 56);
            for dtype in [
                ModelDtype::Float32,
                ModelDtype::BFloat16,
                ModelDtype::Float16,
            ] {
                let prepare = async |clip| {
                    model
                        .prepare_videos(vec![Arc::new(clip)], vec![None], dtype, None, None)
                        .await
                        .unwrap()
                };
                let borrowed = prepare(rgb.clone()).await;
                let materialized = prepare(images.clone()).await;
                assert_eq!(
                    borrowed.replacements[0].tokens,
                    materialized.replacements[0].tokens
                );
                assert_eq!(borrowed.items[0].data, materialized.items[0].data);
            }
        }
    }
}

/// A parent video request remains live until every sampling stream finishes or drops.
#[tokio::test]
async fn video_request_hint_releases_terminal_failed_empty_and_dropped_streams() {
    use futures::{StreamExt as _, stream};
    let requests = Arc::new(AtomicUsize::new(0));
    let work = VideoRequestWork::enter(Arc::clone(&requests));
    let dropped = work.hold_stream(stream::pending());
    let mut empty = work.hold_stream(stream::empty());
    drop(work);
    assert_eq!(requests.load(Ordering::Relaxed), 1);
    assert!(empty.next().await.is_none());
    assert_eq!(requests.load(Ordering::Relaxed), 1);
    drop(dropped);
    assert_eq!(requests.load(Ordering::Relaxed), 0);

    let work = VideoRequestWork::enter(Arc::clone(&requests));
    let mut failed = work.hold_stream(stream::iter([Err(multimodal!("cancelled"))]));
    drop(work);
    assert!(failed.next().await.unwrap().is_err());
    assert_eq!(requests.load(Ordering::Relaxed), 0);

    let work = VideoRequestWork::enter(Arc::clone(&requests));
    let done = crate::ChatEvent::Done {
        message: Default::default(),
        usage: Default::default(),
        timestamps: Default::default(),
        first_content_token_ts: None,
        spec_decode_metrics: None,
        finish_reason: crate::FinishReason::Stop(None),
        kv_transfer_params: None,
        ec_transfer_params: None,
        weight_versions: None,
        routed_experts: None,
    };
    let mut finished = work.hold_stream(stream::iter([Ok(done)]));
    drop(work);
    assert!(matches!(
        finished.next().await.unwrap(),
        Ok(crate::ChatEvent::Done { .. })
    ));
    assert_eq!(requests.load(Ordering::Relaxed), 0);

    assert!(
        track_video_request(&[crate::ChatMessage::user(crate::ChatContent::Parts(vec![
            crate::ChatContentPart::image_url("https://example.com/image.png"),
        ]))])
        .is_none()
    );
}
