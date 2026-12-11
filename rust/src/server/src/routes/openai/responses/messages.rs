// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_chat::ChatEvent;

use super::types::{ResponseRawMessageAndToken, ResponsesResponse};

/// Raw records retained only for `enable_response_messages` requests.
pub(super) struct ResponseMessages {
    input: ResponseRawMessageAndToken,
    output: ResponseRawMessageAndToken,
}

impl ResponseMessages {
    pub(super) fn new(prompt: String) -> Self {
        Self {
            input: ResponseRawMessageAndToken {
                message: prompt,
                ..Default::default()
            },
            output: ResponseRawMessageAndToken::default(),
        }
    }

    pub(super) fn on_event(&mut self, event: &ChatEvent) {
        match event {
            ChatEvent::Start {
                prompt_token_ids, ..
            } => {
                self.input.tokens = prompt_token_ids.to_vec();
            }
            ChatEvent::RawTextDelta { delta } => self.output.message.push_str(delta),
            ChatEvent::LogprobsDelta { token_ids, .. } => {
                self.output.tokens.extend_from_slice(token_ids);
            }
            _ => {}
        }
    }

    pub(super) fn finish(self, response: &mut ResponsesResponse) {
        response.input_messages = Some(vec![self.input]);
        response.output_messages = (!self.output.message.is_empty()
            || !self.output.tokens.is_empty())
        .then(|| vec![self.output]);
    }
}
