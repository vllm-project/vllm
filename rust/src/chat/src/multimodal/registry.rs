// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use super::MmModality;
use super::models::LocalFamily;

/// Model-specific multimodal facts: families implemented here, consulted
/// before dmm, model type aliases, and default item limits.
#[derive(Clone, Default)]
pub struct MultimodalRegistry {
    /// Consulted before dmm, first match in registration order.
    local: Vec<LocalFamily>,
    /// Config `model_type` → the `model_type` whose local family it reuses.
    model_type_aliases: HashMap<String, String>,
    /// Per-prompt item cap for a modality `--limit-mm-per-prompt` gives no
    /// count, by checkpoint `model_type`.
    default_item_limits: HashMap<String, HashMap<MmModality, usize>>,
}

impl MultimodalRegistry {
    /// Add a local family, consulted after every family registered earlier
    /// and before dmm.
    pub fn register_local(&mut self, family: LocalFamily) -> &mut Self {
        self.local.push(family);
        self
    }

    /// Resolve a local family for a checkpoint whose config `model_type` is
    /// `model_type` as if it were `target`, for a model that reuses another
    /// family unchanged.
    pub fn alias_model_type(&mut self, model_type: &str, target: &str) -> &mut Self {
        self.model_type_aliases.insert(model_type.to_string(), target.to_string());
        self
    }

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

    pub(crate) fn local_families(&self) -> &[LocalFamily] {
        &self.local
    }

    /// The `model_type` local families see for a checkpoint's `model_type`.
    pub(crate) fn resolve_alias<'a>(&'a self, model_type: &'a str) -> &'a str {
        self.model_type_aliases.get(model_type).map_or(model_type, String::as_str)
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
