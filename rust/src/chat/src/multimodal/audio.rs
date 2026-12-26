// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Audio-modality preparation through `llm-multimodal`.

use std::sync::Arc;

use llm_multimodal::{AudioClip, AudioSource, Modality, PromptReplacement};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::{
    AudioModalitySupport, MmCachePins, MmModality, MultimodalModelInfo, PreparedItem,
    PreparedMedia, RawMediaInput,
};
use crate::error::{Result, multimodal};

/// Forward-kwargs name of the primary audio encoder input.
pub(super) const AUDIO_PRIMARY_KEY: &str = "input_audio_features";

impl MultimodalModelInfo {
    /// Decode and preprocess fetched audio inputs, skipping decode and
    /// preprocessing on SHM cache hits.
    ///
    /// Each clip runs through the preprocessor independently (a batch of one)
    /// so clips do not pad to each other and stay batch-independent in the SHM
    /// cache.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_audio")
    )]
    pub(super) async fn prepare_audios(
        &self,
        sources: Vec<(RawMediaInput<AudioSource>, String)>,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<PreparedMedia> {
        let support = self
            .audio
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Audio))?;

        self.prepare_media(
            Modality::Audio,
            &support.placeholder,
            sources,
            mm_cache,
            async |misses| {
                let (inputs, hashes): (Vec<_>, Vec<_>) = misses.into_iter().unzip();
                let clips = futures::future::try_join_all(inputs.into_iter().zip(&hashes).map(
                    |(input, key)| async move {
                        let (raw, ()) = input
                            .resolve_bytes(Modality::Audio, |s| {
                                self.media_connector.fetch_audio_bytes(s)
                            })
                            .await?;
                        let clip = self.media_connector.decode_audio(raw.bytes, raw.source).await?;
                        debug_assert!(key.strip_prefix("content:").is_none_or(|h| clip.hash == h));
                        Ok::<_, crate::error::Error>(clip)
                    },
                ))
                .await?;
                let mut computed = Vec::with_capacity(clips.len());
                for (clip, mm_hash) in clips.into_iter().zip(hashes) {
                    computed.push(self.preprocess_audio_item(support, clip, mm_hash).await?);
                }
                Ok(computed.into_iter().unzip())
            },
        )
        .await
    }

    /// Preprocess one audio clip and build its prompt replacement and engine
    /// kwargs.
    pub(super) async fn preprocess_audio_item(
        &self,
        support: &AudioModalitySupport,
        clip: Arc<AudioClip>,
        mm_hash: String,
    ) -> Result<(PromptReplacement, PreparedItem)> {
        let processor = Arc::clone(&support.processor);
        let preprocessed = tokio::task::spawn_blocking(move || processor.preprocess(&[clip]))
            .await
            .map_err(|error| multimodal!("audio preprocessing task failed: {error}"))??;
        let (mut replacements, mut items) = support.spec.build_batch(
            &self.context,
            preprocessed,
            vec![mm_hash],
            ModelDtype::Float32,
        )?;
        Ok((replacements.pop().unwrap(), items.pop().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use llm_multimodal::{
        MediaContentPart, ModelSpecificValue, PreProcessorConfig, PreprocessedEncoderInputs,
    };
    use ndarray::ArrayD;
    use vllm_engine_core_client::protocol::multimodal::{MmField, MmKwargValue};
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::super::tests::from_context;
    use super::super::{MultimodalModelContext, TokenizerResolver, item};
    use super::*;
    use crate::request::{ChatContentPart, ChatMessage, ChatRequest};
    use crate::{ChatRenderer, InklingChatRenderer};

    const AUDIO_PAD_ID: u32 = 151_676;
    const INKLING_IMAGE_MARKER_ID: u32 = 200_005;
    const INKLING_IMAGE_EMBED_ID: u32 = 200_054;
    const INKLING_END_MESSAGE_ID: u32 = 200_010;
    const INKLING_AUDIO_MARKER_ID: u32 = 200_020;
    const INKLING_AUDIO_END_ID: u32 = 200_043;
    const INKLING_AUDIO_EMBED_ID: i32 = 200_053;
    const INKLING_AUDIO_SOFT_PLACEHOLDER: &str = "<|unused_200053|>";
    const INKLING_IMAGE_SOFT_PLACEHOLDER: &str = "<|unused_200054|>";
    /// 41x2 RGBA PNG.
    const INKLING_TEST_IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACkAAAACCAYAAADFC/UDAAAAF0lEQVR4nGM8wcDAwMDAwDaYMRPDEAAA6bUBvJDJE7sAAAAASUVORK5CYII=";

    /// Inkling's media and framing tokens, enough for both the multimodal spec
    /// and the native renderer.
    fn inkling_tokenizer() -> TestTokenizer {
        [
            ("<|message_user|>", 200_000),
            ("<|message_model|>", 200_001),
            ("<|message_system|>", 200_002),
            ("<|message_tool|>", 200_003),
            ("<|content_text|>", 200_004),
            ("<|content_image|>", INKLING_IMAGE_MARKER_ID),
            ("<|content_model_end_sampling|>", 200_006),
            ("<|content_thinking|>", 200_008),
            ("<|end_message|>", INKLING_END_MESSAGE_ID),
            ("<|content_audio_input|>", INKLING_AUDIO_MARKER_ID),
            ("<|content_xml|>", 200_024),
            ("<|audio_end|>", INKLING_AUDIO_END_ID),
            ("<|content_invoke_tool_json|>", 200_049),
            (
                INKLING_AUDIO_SOFT_PLACEHOLDER,
                INKLING_AUDIO_EMBED_ID as u32,
            ),
            (INKLING_IMAGE_SOFT_PLACEHOLDER, INKLING_IMAGE_EMBED_ID),
        ]
        .into_iter()
        .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
            tokenizer.with_regular_token(token, id)
        })
    }

    fn inkling_info(decoder_dmodel: serde_json::Value) -> MultimodalModelInfo {
        let config = serde_json::json!({
            "model_type": "inkling_mm_model",
            // Keep the vision tower enabled so audio gating alone decides
            // whether the model still resolves multimodal support.
            "vision_config": {"decoder_dmodel": 6144},
            "audio_config": {
                "decoder_dmodel": decoder_dmodel,
                "n_mel_bins": 80,
                "mel_vocab_size": 16,
                "dmel_min_value": -7.0,
                "dmel_max_value": 2.0
            }
        });
        let context = MultimodalModelContext {
            model_id: "inkling-test".to_string(),
            model_type: Some("inkling_mm_model".to_string()),
            config,
            tokenizer: TokenizerResolver(Arc::new(inkling_tokenizer())),
        };

        from_context(
            context,
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            HashMap::new(),
        )
        .unwrap()
        .expect("Inkling multimodal support")
    }

    fn qwen3_asr_info() -> MultimodalModelInfo {
        let context = MultimodalModelContext {
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            model_type: Some("qwen3_asr".to_string()),
            config: serde_json::json!({"model_type": "qwen3_asr"}),
            tokenizer: TokenizerResolver(Arc::new(
                TestTokenizer::new().with_regular_token("<|audio_pad|>", AUDIO_PAD_ID),
            )),
        };

        from_context(
            context,
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            HashMap::new(),
        )
        .unwrap()
        .expect("Qwen3-ASR multimodal support")
    }

    fn wav_i16_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = samples.len() as u32 * 2;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn resolves_inkling_audio_from_model_spec() {
        let info = inkling_info(serde_json::json!(1024));
        let support = info.audio.as_ref().expect("audio support");

        // The spec renders the checkpoint's soft placeholder; the template's
        // `<|content_audio_input|>` marker rides in the structural prefix.
        assert_eq!(
            info.placeholder_token(Modality::Audio),
            Some(INKLING_AUDIO_SOFT_PLACEHOLDER)
        );
        assert_eq!(
            support.placeholder.marker_token_ids,
            vec![INKLING_AUDIO_EMBED_ID as u32]
        );
        assert_eq!(
            support.placeholder.embed_token_id,
            INKLING_AUDIO_EMBED_ID as u32
        );
        assert_eq!(support.spec.primary_key(), AUDIO_PRIMARY_KEY);
        assert!(matches!(
            &support.spec.field_layouts.encoder_input,
            llm_multimodal::FieldLayout::Flat { sizes_key }
                if sizes_key == "tokens_per_item"
        ));
        assert!(matches!(
            support.spec.field_layouts.model_specific.get("tokens_per_item"),
            Some(llm_multimodal::FieldLayout::Batched)
        ));
    }

    #[test]
    fn inkling_decoder_config_gates_audio_capability() {
        let info = inkling_info(serde_json::Value::Null);

        assert!(info.audio.is_none());
        assert_eq!(info.placeholder_token(Modality::Audio), None);
    }

    #[test]
    fn resolves_qwen_audio_from_model_spec() {
        let info = qwen3_asr_info();
        let support = info.audio.as_ref().expect("audio support");

        assert_eq!(
            info.placeholder_token(Modality::Audio),
            Some("<|audio_pad|>")
        );
        assert_eq!(support.placeholder.marker_token_ids, vec![AUDIO_PAD_ID]);
        assert_eq!(support.placeholder.embed_token_id, AUDIO_PAD_ID);
        assert!(matches!(
            support.spec.field_layouts.encoder_input,
            llm_multimodal::FieldLayout::Batched
        ));

        let preprocessed = PreprocessedEncoderInputs {
            encoder_input: ArrayD::zeros(vec![1, 128, 4]).into(),
            feature_token_counts: vec![1],
            item_sizes: vec![(128, 4)],
            model_specific: HashMap::from([
                (
                    "feature_attention_mask".to_string(),
                    ModelSpecificValue::int_2d(vec![1; 4], 1, 4),
                ),
                (
                    "audio_feature_lengths".to_string(),
                    ModelSpecificValue::int_1d(vec![4]),
                ),
            ]),
        };
        let item = item::build_batched_items(
            &support.spec,
            preprocessed,
            vec!["<hash>".to_string()],
            ModelDtype::Float32,
        )
        .unwrap()
        .pop()
        .unwrap();

        assert!(matches!(
            &item.data[AUDIO_PRIMARY_KEY].field,
            MmField::Batched(_)
        ));
    }

    #[tokio::test]
    async fn audio_pipeline_attributes_stage_timings_to_request() {
        use std::sync::LazyLock;

        use tracing::Instrument as _;
        use tracing_subscriber::layer::SubscriberExt as _;
        use vllm_tracing::timing::RequestTimingStats;

        use crate::{mm_request_span, mm_timing_layer};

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
        const REQUEST_ID: &str = "audio-stage-timings";

        let info = qwen3_asr_info();
        LazyLock::force(&TIMINGS);
        let parts = vec![MediaContentPart::AudioData {
            data: wav_i16_mono(16_000, &[0; 1_600]),
            mime_type: Some("audio/wav".to_string()),
            uuid: Some("audio-1".to_string()),
        }];
        info.prepare_multimodal(
            parts,
            &mut vec![AUDIO_PAD_ID],
            ModelDtype::Float32,
            None,
            None,
        )
        .instrument(mm_request_span(REQUEST_ID))
        .await
        .unwrap();

        let mut stages = TIMINGS
            .stat()
            .remove(REQUEST_ID)
            .expect("request timings")
            .into_keys()
            .collect::<Vec<_>>();
        stages.sort();
        expect_test::expect![[r#"
            [
                "media_fetch_secs",
                "preprocess_audio_secs",
                "preprocessor_total_secs",
                "prompt_expansion_secs",
            ]
        "#]]
        .assert_debug_eq(&stages);
    }

    #[tokio::test]
    async fn tracker_processor_and_lowering_preserve_audio_contract() {
        let info = qwen3_asr_info();
        let wav = wav_i16_mono(16_000, &[0; 1_600]);
        let fetched = info
            .fetch_raw_media(
                vec![MediaContentPart::AudioData {
                    data: wav,
                    mime_type: Some("audio/wav".to_string()),
                    uuid: Some("audio-1".to_string()),
                }],
                None,
            )
            .await
            .unwrap();

        let prepared = info.prepare_audios(fetched.audios, None).await.unwrap();

        assert_eq!(prepared.replacements.len(), 1);
        assert!(
            prepared.replacements[0]
                .tokens
                .iter()
                .all(|token| *token == AUDIO_PAD_ID as i32)
        );
        let item = &prepared.items[0];
        assert_eq!(item.mm_hash, "uuid:audio-1");

        let features = &item.data[AUDIO_PRIMARY_KEY];
        assert!(matches!(&features.field, MmField::Batched(_)));
        assert!(matches!(
            features.data.as_ref(),
            Some(MmKwargValue::Tensor(tensor))
                if tensor.dtype.as_str() == "float32" && tensor.shape.first() == Some(&128)
        ));
        let lengths = &item.data["audio_feature_lengths"];
        assert!(matches!(&lengths.field, MmField::Batched(_)));
        assert!(matches!(
            lengths.data.as_ref(),
            Some(MmKwargValue::Tensor(tensor))
                if tensor.dtype.as_str() == "int64" && tensor.shape.is_empty()
        ));
    }

    #[tokio::test]
    async fn inkling_tracker_and_processor_use_standard_audio_key() {
        let info = inkling_info(serde_json::json!(1024));
        let wav = wav_i16_mono(16_000, &[0; 1_600]);
        let fetched = info
            .fetch_raw_media(
                vec![MediaContentPart::AudioData {
                    data: wav,
                    mime_type: Some("audio/wav".to_string()),
                    uuid: Some("audio-1".to_string()),
                }],
                None,
            )
            .await
            .unwrap();

        let prepared = info.prepare_audios(fetched.audios, None).await.unwrap();

        assert_eq!(prepared.replacements.len(), 1);
        // Every replacement token is the soft placeholder; the typed
        // `<|content_audio_input|>` marker is the structural prefix owned by
        // the chat template.
        assert!(
            prepared.replacements[0]
                .tokens
                .iter()
                .all(|token| *token == INKLING_AUDIO_EMBED_ID)
        );
        let item = &prepared.items[0];
        assert_eq!(item.mm_hash, "uuid:audio-1");

        let features = &item.data[AUDIO_PRIMARY_KEY];
        assert!(matches!(&features.field, MmField::Flat(_)));
        assert!(matches!(
            features.data.as_ref(),
            Some(MmKwargValue::Tensor(tensor))
                if tensor.dtype.as_str() == "float32" && tensor.shape.get(1) == Some(&80)
        ));
        let count = &item.data["tokens_per_item"];
        assert!(matches!(&count.field, MmField::Batched(_)));
        assert!(matches!(
            count.data.as_ref(),
            Some(MmKwargValue::Tensor(tensor))
                if tensor.dtype.as_str() == "int64" && tensor.shape.is_empty()
        ));
    }

    /// The native Inkling renderer's media blocks expand with the resolved
    /// model spec into the Python processor's prompt: each marker kept as a
    /// structural token, followed by one embedded pad per feature token.
    #[tokio::test]
    async fn native_renderer_media_blocks_expand_like_python_processor() {
        let info = inkling_info(serde_json::json!(1024));
        let renderer =
            InklingChatRenderer::new(Arc::new(inkling_tokenizer()), Default::default()).unwrap();
        let request = ChatRequest {
            messages: vec![ChatMessage::user(vec![
                ChatContentPart::image_url(INKLING_TEST_IMAGE),
                ChatContentPart::audio_url("data:audio/wav;base64,"),
            ])],
            ..ChatRequest::for_test()
        };
        let mut tokens = renderer.render(&request).unwrap().prompt.into_token_ids().unwrap();
        let media = vec![
            MediaContentPart::ImageUrl {
                url: INKLING_TEST_IMAGE.to_string().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            },
            MediaContentPart::AudioData {
                data: wav_i16_mono(16_000, &[0; 1_600]),
                mime_type: Some("audio/wav".to_string()),
                uuid: None,
            },
        ];

        let features = info
            .prepare_multimodal(media, &mut tokens, ModelDtype::BFloat16, None, None)
            .await
            .unwrap();

        let [image, audio] = [&features[0], &features[1]].map(|feature| {
            let position = &feature.mm_position;
            let is_embed = position.is_embed.as_ref().unwrap().data.as_raw_view().unwrap();
            let is_embed = is_embed.iter().map(|&byte| byte != 0).collect::<Vec<_>>();
            (position.offset, is_embed)
        });
        // The processors' feature counts for the 41x2 image and the 0.1 s clip.
        let (image_pads, audio_pads) = (2, 2);
        let message_user = 200_000;
        let user_start = tokens.iter().position(|&token| token == message_user).unwrap();
        let expected = [
            vec![message_user, INKLING_IMAGE_MARKER_ID],
            vec![INKLING_IMAGE_EMBED_ID; image_pads],
            vec![
                INKLING_END_MESSAGE_ID,
                message_user,
                INKLING_AUDIO_MARKER_ID,
            ],
            vec![INKLING_AUDIO_EMBED_ID as u32; audio_pads],
            vec![INKLING_AUDIO_END_ID, INKLING_END_MESSAGE_ID, 200_001],
        ]
        .concat();
        assert_eq!(tokens[user_start..], expected);
        let marker_then_pads = |pads| [vec![false], vec![true; pads]].concat();
        assert_eq!(image, (user_start + 1, marker_then_pads(image_pads)));
        assert_eq!(
            audio,
            (user_start + image_pads + 4, marker_then_pads(audio_pads))
        );
    }

    fn nemotron_transcribe_info() -> MultimodalModelInfo {
        let context = MultimodalModelContext {
            model_id: "nvidia/nemotron-3.5-transcribe-test".to_string(),
            model_type: Some("nemotron3_5_transcribe".to_string()),
            config: serde_json::json!({
                "model_type": "nemotron3_5_transcribe",
                "audio_config": {
                    "preprocessor": {
                        "sample_rate": 16_000,
                        "hop_length": 160,
                        "n_fft": 512
                    },
                    "asr_encoder": {
                        "subsampling_factor": 8
                    }
                }
            }),
            tokenizer: TokenizerResolver(Arc::new(
                TestTokenizer::new().with_regular_token("<|audio|>", 131_072),
            )),
        };

        from_context(
            context,
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            PreProcessorConfig::default(),
            HashMap::new(),
        )
        .unwrap()
        .expect("Nemotron-Transcribe multimodal support")
    }

    fn tensor_shape<'a>(item: &'a super::super::PreparedItem, key: &str) -> &'a [usize] {
        match item.data[key].data.as_ref() {
            Some(MmKwargValue::Tensor(tensor)) => &tensor.shape,
            other => panic!("expected tensor for `{key}`, got {other:?}"),
        }
    }

    fn audio_part(samples: &[i16], uuid: &str) -> MediaContentPart {
        MediaContentPart::AudioData {
            data: wav_i16_mono(16_000, samples),
            mime_type: Some("audio/wav".to_string()),
            uuid: Some(uuid.to_string()),
        }
    }

    async fn prepare_clips(
        info: &MultimodalModelInfo,
        parts: Vec<MediaContentPart>,
    ) -> PreparedMedia {
        let fetched = info.fetch_raw_media(parts, None).await.unwrap();
        info.prepare_audios(fetched.audios, None).await.unwrap()
    }

    #[tokio::test]
    async fn qwen3_audio_prepares_each_clip_without_cross_clip_padding() {
        let info = qwen3_asr_info();
        let long_samples = vec![1_000_i16; 16_000]; // 1.0 s -> 100 mel frames
        let short_samples: Vec<i16> = (0..1_600).map(|i| ((i % 32) as i16 - 16) * 200).collect(); // 0.1 s -> 10 mel frames

        let solo = prepare_clips(&info, vec![audio_part(&short_samples, "short")]).await;
        let mixed = prepare_clips(
            &info,
            vec![
                audio_part(&long_samples, "long"),
                audio_part(&short_samples, "short"),
            ],
        )
        .await;

        assert_eq!(
            tensor_shape(&mixed.items[0], AUDIO_PRIMARY_KEY),
            &[128, 100]
        );
        assert_eq!(
            tensor_shape(&mixed.items[0], "feature_attention_mask"),
            &[100]
        );
        assert_eq!(tensor_shape(&mixed.items[1], AUDIO_PRIMARY_KEY), &[128, 10]);
        assert_eq!(
            tensor_shape(&mixed.items[1], "feature_attention_mask"),
            &[10]
        );
        assert_eq!(mixed.items[1].data, solo.items[0].data);
        assert_eq!(mixed.replacements[1].tokens, solo.replacements[0].tokens);

        // Many distinct short clips beside a long clip scale with sum(clip_len),
        // not item_count * longest_clip.
        let mut parts = vec![audio_part(&long_samples, "batch-long")];
        parts.extend((0..16).map(|i| {
            let distinct: Vec<i16> = short_samples.iter().map(|&s| s.wrapping_add(i)).collect();
            audio_part(&distinct, &format!("batch-short-{i}"))
        }));
        let batch = prepare_clips(&info, parts).await;
        let total_elems: usize = batch
            .items
            .iter()
            .map(|item| tensor_shape(item, AUDIO_PRIMARY_KEY).iter().product::<usize>())
            .sum();
        assert_eq!(total_elems, 128 * (100 + 16 * 10));

        // Short clips stay small enough to cache in SHM beside an oversized clip.
        let shm = Arc::new(
            super::super::MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
                shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
                data_buffer_size: 256 * 1024,
                max_object_size: 16 * 1024,
            })
            .unwrap(),
        );
        shm.set_n_readers(1);
        let pins = shm.pins();
        let mut tokens = vec![1, AUDIO_PAD_ID, 2, AUDIO_PAD_ID, 3];
        let features = info
            .prepare_multimodal(
                vec![
                    audio_part(&long_samples, "shm-long"),
                    audio_part(&short_samples, "shm-short"),
                ],
                &mut tokens,
                ModelDtype::Float32,
                None,
                Some(&pins),
            )
            .await
            .unwrap();
        assert!(!super::super::cache::is_address_item(
            features[0].data.as_ref().unwrap()
        ));
        assert!(super::super::cache::is_address_item(
            features[1].data.as_ref().unwrap()
        ));
    }

    #[tokio::test]
    async fn nemotron_transcribe_audio_prepares_each_clip_without_cross_clip_padding() {
        let info = nemotron_transcribe_info();
        let long_samples = vec![500_i16; 16_000];
        let short_samples = vec![-250_i16; 1_600];

        let solo = prepare_clips(&info, vec![audio_part(&short_samples, "short")]).await;
        let mixed = prepare_clips(
            &info,
            vec![
                audio_part(&long_samples, "long"),
                audio_part(&short_samples, "short"),
            ],
        )
        .await;

        assert_eq!(tensor_shape(&mixed.items[0], "audio_signal"), &[16_000]);
        assert_eq!(tensor_shape(&mixed.items[1], "audio_signal"), &[1_600]);
        assert_eq!(mixed.items[1].data, solo.items[0].data);
        assert_eq!(mixed.replacements[1].tokens, solo.replacements[0].tokens);
    }

    #[tokio::test]
    async fn inkling_multi_clip_audio_matches_standalone_items() {
        let info = inkling_info(serde_json::json!(1024));
        let first = vec![200_i16; 3_200];
        let second = vec![-300_i16; 1_600];

        let solo_a = prepare_clips(&info, vec![audio_part(&first, "a")]).await;
        let solo_b = prepare_clips(&info, vec![audio_part(&second, "b")]).await;
        let combined = prepare_clips(
            &info,
            vec![audio_part(&first, "a"), audio_part(&second, "b")],
        )
        .await;

        assert_eq!(combined.items[0].data, solo_a.items[0].data);
        assert_eq!(combined.items[1].data, solo_b.items[0].data);
        assert_eq!(
            combined.replacements[0].tokens,
            solo_a.replacements[0].tokens
        );
        assert_eq!(
            combined.replacements[1].tokens,
            solo_b.replacements[0].tokens
        );
    }
}
