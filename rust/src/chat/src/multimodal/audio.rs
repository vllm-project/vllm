// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Audio-modality preparation through `llm-multimodal`.

use std::sync::Arc;

use llm_multimodal::{AudioClip, AudioSource, Modality, PreprocessedEncoderInputs};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::tracker::cache_key;
use super::{
    AudioModalitySupport, MmModality, MmProcessorCache, MultimodalModelInfo, PreparedMedia,
    RawMediaInput,
};
use crate::error::{Result, multimodal};

/// Forward-kwargs name of the primary audio encoder input.
pub(super) const AUDIO_PRIMARY_KEY: &str = "input_audio_features";

impl MultimodalModelInfo {
    /// Decode and preprocess fetched audio inputs as one batch, skipping
    /// decode and preprocessing on SHM cache hits.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_audio")
    )]
    pub(super) async fn prepare_audios(
        &self,
        sources: Vec<(RawMediaInput<AudioSource>, String)>,
        mm_cache: Option<&MmProcessorCache>,
        cache_salt: Option<&str>,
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
                        debug_assert!(
                            !key.starts_with("content:")
                                || *key == cache_key("content", &clip.hash, cache_salt)
                        );
                        Ok::<_, crate::error::Error>(clip)
                    },
                ))
                .await?;
                let preprocessed = self.preprocess_audios(support, &clips).await?;
                support
                    .spec
                    .build_batch(&self.context, preprocessed, hashes, ModelDtype::Float32)
            },
        )
        .await
    }

    /// Run CPU-heavy audio preprocessing in a blocking task.
    pub(super) async fn preprocess_audios(
        &self,
        support: &AudioModalitySupport,
        clips: &[Arc<AudioClip>],
    ) -> Result<PreprocessedEncoderInputs> {
        let processor = Arc::clone(&support.processor);
        let clips = clips.to_vec();
        tokio::task::spawn_blocking(move || Ok(processor.preprocess(&clips)?))
            .await
            .map_err(|error| multimodal!("audio preprocessing task failed: {error}"))?
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use llm_multimodal::{MediaContentPart, ModelSpecificValue, PreProcessorConfig};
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
                None,
            )
            .await
            .unwrap();

        let prepared = info.prepare_audios(fetched.audios, None, None).await.unwrap();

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
                None,
            )
            .await
            .unwrap();

        let prepared = info.prepare_audios(fetched.audios, None, None).await.unwrap();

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
            .prepare_multimodal(media, &mut tokens, ModelDtype::BFloat16, None, None, None)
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
}
