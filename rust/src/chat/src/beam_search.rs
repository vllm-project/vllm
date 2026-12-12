// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Beam search on chat requests. The search itself runs in [`vllm_text`];
//! this module renders the request and parses each beam as its own choice.

use std::sync::Arc;
use std::time::Instant;

use futures::{StreamExt as _, TryStreamExt as _};
use vllm_metrics::{METRICS, RenderRequestType};
use vllm_text::{BeamSearchOutput, BeamSearchParams};

use crate::error::{Error, Result};
use crate::{ChatEventStream, ChatLlm, ChatRequest, ChatToolChoice, PreparedChatRequest};

impl ChatLlm {
    /// Run beam search and return one finished chat stream per beam, best first.
    pub async fn beam_search(
        &self,
        request: ChatRequest,
        params: BeamSearchParams,
    ) -> Result<BeamSearchOutput<ChatEventStream, (Arc<[u32]>, Option<String>)>> {
        // Checked again when the search is prepared; checking first skips
        // rendering and media fetches for a rejected request.
        vllm_text::validate_beam_search_request(&request.sampling_params, &request.decode_options)?;
        let grammar_param = match request.tool_context.tool_choice {
            ChatToolChoice::Required | ChatToolChoice::Function { .. } => Some("tool_choice"),
            _ if !request.tool_context.effective_tools.is_empty() => Some("tools"),
            _ => None,
        };
        // Like `chat_n`, record successful renders.
        let render_start = Instant::now();
        // Each step resubmits the prompt's media, but the workers count one
        // read per shm handle, so a reused handle can be reclaimed mid-search:
        // bypass the shm cache and send the features with their tensors.
        let PreparedChatRequest {
            text_request,
            output_processors,
            prompt_text,
        } = (self.processor)
            .prepare_with_mm_cache(
                request,
                params.beam_width,
                self.text.request_processor(),
                None,
            )
            .await?;
        // The engine cannot resume a tool output grammar from a beam's
        // tokens. TODO: enforce it per beam with a frontend grammar matcher, as
        // Python's offline `LLM.beam_search` does.
        if text_request.sampling_params.structured_outputs.is_some() {
            return Err(Error::OutputGrammarWithBeamSearch {
                param: grammar_param,
            });
        }
        let request_id = text_request.request_id.clone();
        let prepared = self.text.prepare_beam_search(text_request, params)?;
        METRICS.renderer.observe_request_render_duration(
            self.served_model_name(),
            RenderRequestType::Chat,
            render_start.elapsed(),
        );
        let sampling = prepared.effective_sampling();
        let BeamSearchOutput {
            beams,
            unfilled_prompt,
        } = self.text.beam_search_prepared(prepared).await?;
        let beams = beams
            .into_iter()
            .zip(output_processors)
            .map(|(beam, output_processor)| {
                let structured_stream =
                    output_processor.process(beam.map_err(Error::from).boxed())?;
                Ok(
                    ChatEventStream::new(request_id.clone(), sampling, structured_stream)
                        .with_prompt_text(prompt_text.clone()),
                )
            })
            .collect::<Result<_>>()?;
        Ok(BeamSearchOutput {
            beams,
            unfilled_prompt: unfilled_prompt.map(|ids| (ids, prompt_text)),
        })
    }
}
