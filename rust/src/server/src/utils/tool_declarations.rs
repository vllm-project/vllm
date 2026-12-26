// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use vllm_chat::{ChatMessage, ChatTool, OperatorRole};

/// The tools of a request while a route moves those declared mid-conversation
/// to the developer messages that declare them.
///
/// A name has one definition, the latest, so a declaration takes the tool away
/// from wherever it was declared before.
pub(crate) struct ToolDeclarations {
    /// Each tool with the index of its message, in declaration order.
    declared: Vec<Option<(Option<usize>, ChatTool)>>,
    /// The position of each name's definition in `declared`.
    latest: HashMap<String, usize>,
}

impl ToolDeclarations {
    /// Start from the request-level tools.
    pub(crate) fn new(request_tools: Vec<ChatTool>) -> Self {
        let latest = request_tools
            .iter()
            .enumerate()
            .map(|(slot, tool)| (tool.name.clone(), slot))
            .collect();
        let declared = request_tools.into_iter().map(|tool| Some((None, tool))).collect();
        Self { declared, latest }
    }

    /// The definition of the tool named `name`.
    pub(crate) fn get(&self, name: &str) -> Option<&ChatTool> {
        let slot = *self.latest.get(name)?;
        let (_, tool) = self.declared[slot].as_ref().expect("a name's latest slot is occupied");
        Some(tool)
    }

    /// Declare `tool` at the developer message at `message_index`.
    pub(crate) fn declare(&mut self, message_index: usize, tool: ChatTool) {
        if let Some(slot) = self.latest.insert(tool.name.clone(), self.declared.len()) {
            self.declared[slot] = None;
        }
        self.declared.push(Some((Some(message_index), tool)));
    }

    /// Turn each developer message that declares tools into a tool declaration
    /// with its text, and return the tools left at the request level.
    pub(crate) fn place(self, messages: &mut Vec<ChatMessage>) -> Vec<ChatTool> {
        let mut request_tools = Vec::new();
        let mut message_tools = vec![Vec::new(); messages.len()];
        for (message_index, tool) in self.declared.into_iter().flatten() {
            match message_index {
                Some(message_index) => message_tools[message_index].push(tool),
                None => request_tools.push(tool),
            }
        }
        *messages = std::mem::take(messages)
            .into_iter()
            .zip(message_tools)
            .map(|(message, tools)| match message {
                message if tools.is_empty() => message,
                ChatMessage::Developer { content, .. } => {
                    ChatMessage::tool_declaration_with_text(tools, OperatorRole::Developer, content)
                }
                _ => unreachable!("only developer messages declare tools"),
            })
            .collect();
        request_tools
    }
}
