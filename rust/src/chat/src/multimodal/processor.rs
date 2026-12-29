// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The interface to a multimodal processor outside this crate, such as vLLM's
//! Python processor.

use std::collections::HashMap;

use llm_multimodal::MediaContentPart;
use serde::Deserialize;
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
#[derive(Clone, Debug, Deserialize)]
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
    use std::sync::Arc;

    use serde_json::json;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_text::{Prompt, TextRequest};
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::super::preprocessed::tests::{batched, feature};
    use super::*;
    use crate::backend::hf::HfChatBackend;
    use crate::backend::hf::tests::resolved_files;
    use crate::request::{ChatContentPart, ChatMessage, ChatRequest};
    use crate::{ChatRequestProcessor, LoadModelBackendsOptions, ModelRegistry};

    /// Puts a token in front of each prompt and adds `features`.
    struct FakeProcessor {
        modalities: HashMap<MmModality, ProcessorModality>,
        features: MmFeatures,
    }

    #[async_trait::async_trait]
    impl MultimodalProcessor for FakeProcessor {
        fn modalities(&self) -> &HashMap<MmModality, ProcessorModality> {
            &self.modalities
        }

        async fn process(
            &self,
            prompt_token_ids: &[u32],
            _media: Vec<MediaContentPart>,
        ) -> Result<ProcessedPrompt> {
            Ok(ProcessedPrompt {
                prompt_token_ids: [&[7], prompt_token_ids].concat(),
                features: self.features.clone(),
            })
        }
    }

    /// Prepare a chat for a model without a spec whose processor gives `features`.
    async fn prepare_chat(
        content: Vec<ChatContentPart>,
        features: MmFeatures,
    ) -> Result<TextRequest> {
        let modalities = json!({
            "video": {"placeholder": "<video>", "limit": 1},
            "audio": {"placeholder": null, "limit": 1},
        });
        let mut registry = ModelRegistry::new();
        registry.multimodal.set_processor(Arc::new(FakeProcessor {
            modalities: serde_json::from_value(modalities).unwrap(),
            features,
        }));
        let backend = HfChatBackend::from_resolved_model_files(
            resolved_files("{}", r#"{"chat_template": "{{ messages[0].content }}"}"#),
            "test-model".to_string(),
            LoadModelBackendsOptions::default(),
            Arc::new(TestTokenizer::new().with_regular_token("<video>", 1000)),
            &registry,
        )?;
        let request = ChatRequest {
            messages: vec![ChatMessage::user(content)],
            ..ChatRequest::for_test()
        };
        ChatRequestProcessor::new(Arc::new(backend), Some(ModelDtype::Float32), None)
            .prepare_for_tokenization(request)
            .await
    }

    fn video() -> ChatContentPart {
        ChatContentPart::video_url("https://example.com/a.mp4")
    }

    /// The processor gets the prompt with the placeholder text of each item, if
    /// it has one, and its result is the prompt.
    #[tokio::test]
    async fn processor_replaces_the_whole_prompt() {
        let audio = ChatContentPart::audio_url("https://example.com/a.mp3");
        let content = vec![video(), audio, ChatContentPart::text("b")];
        let features = vec![feature(0, batched()), feature(2, batched())];

        let request = prepare_chat(content, features.clone()).await.unwrap();

        // `<video>\nb` after the processor's own token
        assert_eq!(request.prompt, Prompt::TokenIds(vec![7, 1000, 10, 98]));
        assert_eq!(request.mm_features, Some(features));
    }

    /// Too many items are the client's fault. Output that the engine could not
    /// use is not.
    #[tokio::test]
    async fn processor_faults_are_not_the_requests() {
        for (content, features, is_invalid_request) in [
            (vec![video(), video()], vec![], true),
            // The feature ends past the prompt.
            (vec![video()], vec![feature(1, batched())], false),
            // The video is missing.
            (vec![video()], vec![], false),
        ] {
            let error = prepare_chat(content, features).await.unwrap_err();
            let kind = error.kind();
            assert_eq!(kind.is_invalid_request(), is_invalid_request, "{error}");
        }
    }
}
