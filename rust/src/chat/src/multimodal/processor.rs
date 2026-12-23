// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The interface to a multimodal processor outside this crate, such as vLLM's
//! Python processor.

use std::collections::HashMap;

use llm_multimodal::MediaContentPart;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmModality};

use super::preprocessed;
use crate::error::{Result, bail_multimodal, multimodal};

/// A multimodal processor that takes all media of a request at once, in place
/// of the model's Rust spec. [`MultimodalRegistry::set_processor`] selects it.
///
/// It is built for one model with the server's options, and applies
/// `--mm-processor-kwargs` and the media access flags itself.
///
/// [`MultimodalRegistry::set_processor`]: super::MultimodalRegistry::set_processor
#[async_trait::async_trait]
pub trait MultimodalProcessor: Send + Sync {
    /// The modalities it takes.
    fn modalities(&self) -> &HashMap<MmModality, ProcessorModality>;

    /// Fetch and process `media`, listed in the placeholder order that the
    /// renderer reports, else in request order, and expand its placeholders in
    /// `prompt_token_ids`. If the request also has preprocessed features, these
    /// are only the tokens after the last one. Dropping the future cancels the
    /// request.
    ///
    /// [`Error::MultimodalProcessor`] tells the request's faults from the
    /// processor's own.
    ///
    /// [`Error::MultimodalProcessor`]: crate::Error::MultimodalProcessor
    async fn process(
        &self,
        prompt_token_ids: &[u32],
        media: Vec<MediaContentPart>,
    ) -> Result<ProcessedPrompt>;
}

/// How a [`MultimodalProcessor`] takes one modality.
#[derive(Clone, Debug)]
pub struct ProcessorModality {
    /// The text that stands for one item in a rendered prompt, for chat
    /// templates that do not write it themselves. `None` if there is no such
    /// text: the template writes it, or the processor inserts the tokens.
    pub placeholder: Option<String>,
    /// Maximum number of items per prompt, with `--limit-mm-per-prompt` applied.
    /// The frontend enforces it.
    pub limit: usize,
}

/// What a [`MultimodalProcessor`] makes of one request.
#[derive(Debug)]
pub struct ProcessedPrompt {
    /// The given prompt with its placeholders expanded. It may differ elsewhere
    /// too, such as before the first placeholder.
    pub prompt_token_ids: Vec<u32>,
    /// The engine's features, with their data inline. One media part may give
    /// several, such as a video and its audio track.
    pub features: MmFeatures,
}

/// Run `processor` on a request's media and replace its prompt with the
/// expanded one.
pub(super) async fn prepare(
    processor: &dyn MultimodalProcessor,
    media_parts: Vec<MediaContentPart>,
    prompt_token_ids: &mut Vec<u32>,
) -> Result<MmFeatures> {
    let media_parts_len = media_parts.len();
    let mut processed = processor.process(prompt_token_ids, media_parts).await?;
    // Malformed output is the processor's fault, not the request's.
    preprocessed::validate_features(&mut processed.features, processed.prompt_token_ids.len())
        .map_err(|error| multimodal!("multimodal processor output: {error}"))?;
    if processed.features.len() < media_parts_len {
        bail_multimodal!(
            "multimodal processor output: {} features for {media_parts_len} media parts",
            processed.features.len()
        );
    }
    *prompt_token_ids = processed.prompt_token_ids;
    Ok(processed.features)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use llm_multimodal::Modality;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, PlaceholderRange};
    use vllm_engine_core_client::protocol::tensor::WireTensor;
    use vllm_text::Prompt;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::super::{
        MultimodalModelInfo, MultimodalRegistry, RawMediaAtPlaceholder, finalize_rendered_prompt,
    };
    use super::*;
    use crate::error::multimodal_processor;
    use crate::request::{ChatContentPart, ChatMessage, ChatRequest};
    use crate::{ErrorKind, RenderedPrompt};

    const VIDEO_ID: u32 = 1000;

    type Reply = fn() -> Result<ProcessedPrompt>;

    /// Takes one video and one audio per prompt, for a model without a spec.
    struct FakeProcessor {
        modalities: HashMap<MmModality, ProcessorModality>,
        reply: Reply,
        requests: Mutex<Vec<(Vec<u32>, Vec<MediaContentPart>)>>,
    }

    #[async_trait::async_trait]
    impl MultimodalProcessor for FakeProcessor {
        fn modalities(&self) -> &HashMap<MmModality, ProcessorModality> {
            &self.modalities
        }

        async fn process(
            &self,
            prompt_token_ids: &[u32],
            media: Vec<MediaContentPart>,
        ) -> Result<ProcessedPrompt> {
            self.requests.lock().unwrap().push((prompt_token_ids.to_vec(), media));
            (self.reply)()
        }
    }

    fn load(reply: Reply) -> (MultimodalModelInfo, Arc<FakeProcessor>) {
        let processor = Arc::new(FakeProcessor {
            modalities: [
                (MmModality::Video, Some("<video>".to_string())),
                (MmModality::Audio, None),
            ]
            .map(|(modality, placeholder)| {
                (
                    modality,
                    ProcessorModality {
                        placeholder,
                        limit: 1,
                    },
                )
            })
            .into(),
            reply,
            requests: Mutex::default(),
        });
        let mut registry = MultimodalRegistry::default();
        registry.set_processor(processor.clone());
        let info = MultimodalModelInfo::from_paths(
            "test-model".to_string(),
            None,
            Default::default(),
            Arc::new(TestTokenizer::new().with_regular_token("<video>", VIDEO_ID)),
            HashMap::new(),
            &HashMap::new(),
            &Default::default(),
            &registry,
        )
        .unwrap()
        .unwrap();
        (info, processor)
    }

    /// A feature on tokens 2 and 3 that embeds the ones in `is_embed`.
    fn feature(modality: MmModality, is_embed: [bool; 2]) -> MmFeatureSpec {
        MmFeatureSpec {
            data: Some(BTreeMap::new()),
            modality,
            identifier: "hash".to_string(),
            mm_position: PlaceholderRange {
                offset: 2,
                length: 2,
                is_embed: Some(WireTensor::from_bool(vec![2], is_embed.to_vec()).unwrap()),
            },
            mm_hash: None,
            is_metadata_only: false,
        }
    }

    fn media(part: ChatContentPart) -> Vec<MediaContentPart> {
        let request = ChatRequest {
            messages: vec![ChatMessage::user(vec![part])],
            ..ChatRequest::for_test()
        };
        super::super::extract_media_parts(&request, None).unwrap()
    }

    fn video() -> ChatContentPart {
        ChatContentPart::VideoUrl {
            video_url: "https://example.com/a.mp4".to_string(),
            uuid: None,
        }
    }

    /// The processor gets the unexpanded prompt and the media unfetched. Its
    /// result is the prompt, here with a token before the placeholder and a
    /// video whose audio track shares the span.
    #[tokio::test]
    async fn processor_replaces_the_whole_prompt() {
        let (info, processor) = load(|| {
            Ok(ProcessedPrompt {
                prompt_token_ids: vec![7, 97, 8, 9, 98],
                features: vec![
                    feature(MmModality::Video, [true, false]),
                    feature(MmModality::Audio, [false, true]),
                ],
            })
        });
        let request = ChatRequest {
            messages: vec![ChatMessage::user(vec![video()])],
            ..ChatRequest::for_test()
        };
        let rendered = RenderedPrompt {
            prompt: Prompt::Text("a<video>b".to_string()),
            media_order: None,
            effective_template_kwargs: HashMap::new(),
        };

        let (prompt, features) = finalize_rendered_prompt(
            &request,
            rendered,
            Some(&info),
            ModelDtype::Float32,
            None,
            None,
        )
        .await
        .unwrap();

        assert_eq!(prompt, Prompt::TokenIds(vec![7, 97, 8, 9, 98]));
        let modalities: Vec<_> = features.unwrap().iter().map(|feature| feature.modality).collect();
        assert_eq!(modalities, [MmModality::Video, MmModality::Audio]);
        let requests = processor.requests.lock().unwrap();
        let [(prompt_token_ids, media)] = requests.as_slice() else {
            panic!("expected one request, got {requests:?}")
        };
        assert_eq!(prompt_token_ids, &[97, VIDEO_ID, 98]);
        assert!(
            matches!(&media[..], [MediaContentPart::VideoUrl { url, .. }] if url.as_str() == "https://example.com/a.mp4"),
            "{media:?}"
        );
    }

    /// What the processor reports about its own failure stands, and output the
    /// engine could not use is never the client's fault.
    #[tokio::test]
    async fn processor_faults_are_not_the_requests() {
        let cases: [(Reply, ErrorKind); 3] = [
            (
                || {
                    Err(multimodal_processor!(
                        kind = ErrorKind::Unavailable,
                        "failed"
                    ))
                },
                ErrorKind::Unavailable,
            ),
            // The feature lies past the prompt.
            (
                || {
                    Ok(ProcessedPrompt {
                        prompt_token_ids: vec![97],
                        features: vec![feature(MmModality::Video, [true, true])],
                    })
                },
                ErrorKind::Internal,
            ),
            // The video is missing.
            (
                || {
                    Ok(ProcessedPrompt {
                        prompt_token_ids: vec![97],
                        features: vec![],
                    })
                },
                ErrorKind::Internal,
            ),
        ];
        for (reply, kind) in cases {
            let (info, _) = load(reply);
            let mut prompt = vec![VIDEO_ID];
            let error = info
                .prepare_multimodal(media(video()), &mut prompt, ModelDtype::Float32, None, None)
                .await
                .unwrap_err();
            assert_eq!(error.kind(), kind, "{error}");
            assert_eq!(prompt, [VIDEO_ID]);
        }
    }

    /// The renderer rejects a modality without a token, so one without
    /// placeholder text gets an empty token.
    #[test]
    fn placeholder_tokens_tell_what_the_processor_takes() {
        let (info, _) = load(|| unreachable!());
        let tokens = [Modality::Video, Modality::Audio, Modality::Image]
            .map(|modality| info.placeholder_token(modality));
        assert_eq!(tokens, [Some("<video>"), Some(""), None]);
    }

    #[tokio::test]
    async fn unsupported_media_never_reaches_the_processor() {
        let (info, processor) = load(|| unreachable!());
        let image = ChatContentPart::ImageUrl {
            image_url: "https://example.com/a.png".to_string(),
            detail: None,
            uuid: None,
        };
        for (parts, expected) in [
            (media(image), "`image` input is not supported by this model"),
            (
                [media(video()), media(video())].concat(),
                "At most 1 video(s) may be provided in one prompt.",
            ),
        ] {
            let error = info
                .append_multimodal(
                    &mut vec![],
                    parts,
                    &mut vec![1],
                    ModelDtype::Float32,
                    None,
                    None,
                )
                .await
                .unwrap_err();
            assert_eq!(error.to_string(), expected);
            assert!(error.kind().is_invalid_request());
        }
        let [part] = media(video()).try_into().unwrap();
        let error = info
            .append_raw_at_placeholders(
                &mut vec![],
                vec![RawMediaAtPlaceholder {
                    part,
                    offset: 0,
                    length: 1,
                    expected_mm_hash: None,
                }],
                &[VIDEO_ID],
                ModelDtype::Float32,
                None,
                None,
            )
            .await
            .unwrap_err();
        assert!(error.kind().is_invalid_request(), "{error}");
        assert!(processor.requests.lock().unwrap().is_empty());
    }
}
