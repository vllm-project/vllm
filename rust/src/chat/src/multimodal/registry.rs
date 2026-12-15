// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use super::MmModality;

/// Model-specific multimodal facts: default item limits.
#[derive(Clone, Default)]
pub struct MultimodalRegistry {
    /// Per-prompt item cap for a modality `--limit-mm-per-prompt` gives no
    /// count, by checkpoint `model_type`.
    default_item_limits: HashMap<String, HashMap<MmModality, usize>>,
}

impl MultimodalRegistry {
    /// Cap `modality` at `limit` items per prompt for a checkpoint whose
    /// config `model_type` is `model_type`, when `--limit-mm-per-prompt` gives
    /// it no count, as Python's `BaseProcessingInfo.default_mm_limits` does.
    pub fn set_default_item_limit(
        &mut self,
        model_type: &str,
        modality: MmModality,
        limit: usize,
    ) -> &mut Self {
        (self.default_item_limits.entry(model_type.to_string()).or_default())
            .insert(modality, limit);
        self
    }

    /// The default item cap per prompt for `modality` of a checkpoint, if its
    /// `model_type` has one.
    pub(crate) fn default_item_limit(
        &self,
        model_type: &str,
        modality: MmModality,
    ) -> Option<usize> {
        self.default_item_limits.get(model_type)?.get(&modality).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::MultimodalRegistry;
    use crate::multimodal::MmModality;

    #[test]
    fn default_item_limit_is_keyed_by_model_type_and_modality() {
        let mut registry = MultimodalRegistry::default();
        registry.set_default_item_limit("test_model_type", MmModality::Video, 7);
        let limit = |model_type, modality| registry.default_item_limit(model_type, modality);
        assert_eq!(limit("test_model_type", MmModality::Video), Some(7));
        assert_eq!(limit("test_model_type", MmModality::Image), None);
        assert_eq!(limit("other_model_type", MmModality::Video), None);
    }
}
