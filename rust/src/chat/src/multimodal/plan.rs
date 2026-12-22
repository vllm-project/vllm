// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Media layout planning: a request's expanded prompt layout from the sizes of
//! its media alone, without decoding pixels.
//!
//! A model supports planning when the registry has an [`ImagePlannerFactory`]
//! for its spec. Planning is the first half of preparing media; producing the
//! encoder tensors for a plan is the second.

use std::collections::HashMap;
use std::sync::Arc;

use llm_multimodal::registry::ModelRegistryError;
use llm_multimodal::{PreprocessedEncoderInputs, PromptReplacement, VisionPreProcessor};

use super::{MultimodalModelContext, ResolvedMultimodalSpec};
use crate::error::{Error, Result};

/// What a planner reads about one image: its size from the header.
// TODO: frame count and duration once videos are planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MediaInfo {
    pub width: u32,
    pub height: u32,
}

/// The prompt layout of one media item.
// TODO: the item's processed size and crop plan, once tensors are produced
// from a plan.
#[derive(Debug, Clone)]
pub(crate) struct ItemPlan {
    /// The tokens the item's placeholder expands to, with the template tokens
    /// its range folds in and the span holding encoder features.
    pub replacement: PromptReplacement,
}

/// Lays out the images of a request, built once per loaded model.
pub(crate) trait ImagePlanner: Send + Sync {
    /// Plan every image of one request, in request order. `budget` is the
    /// token count the request's media may take, from [`media_token_budget`].
    fn plan(&self, images: &[MediaInfo], budget: Option<usize>) -> Result<Vec<ItemPlan>>;
}

/// The resolved image lane of a loaded model, which a planner is built from.
#[derive(Clone)]
pub(crate) struct PlannerParts {
    pub(super) spec: ResolvedMultimodalSpec,
    pub(super) context: MultimodalModelContext,
    pub(super) processor: Arc<dyn VisionPreProcessor>,
}

/// Builds a model's [`ImagePlanner`] when the model loads.
pub(crate) type ImagePlannerFactory = fn(PlannerParts) -> Box<dyn ImagePlanner>;

/// The tokens a request's media may take: `max_model_len` less the prompt's
/// text tokens, `prompt_len - media_tokens`.
///
/// Before expansion, `media_tokens` counts the placeholder markers; after it,
/// the tokens of the media ranges. A range also covers the template tokens its
/// replacement folds in (`structural_prefix`), which count as text before
/// expansion, so the two agree only for models that fold none. Every model
/// whose layout reads the budget folds none.
pub(super) fn media_token_budget(
    max_model_len: Option<usize>,
    prompt_len: usize,
    media_tokens: usize,
) -> Option<usize> {
    let text_tokens = prompt_len.saturating_sub(media_tokens);
    max_model_len.map(|limit| limit.saturating_sub(text_tokens))
}

/// The error for planning images of a model that cannot be planned.
pub(super) fn unsupported() -> Error {
    Error::UnsupportedMultimodalContent("image pre-expansion is not supported for this model")
}

/// Plans with the vision processor's token count for each image size and the
/// spec's replacements over a batch that carries no tensor.
///
/// Register it only for a spec whose replacements read nothing of a
/// preprocessed batch but `feature_token_counts` and `item_sizes`, and whose
/// processor sizes each image regardless of the token budget, which this
/// planner ignores.
pub(crate) struct TokenCountPlanner {
    parts: PlannerParts,
    /// The pair the processor writes to `item_sizes` for an image.
    item_size: fn(MediaInfo) -> (u32, u32),
}

impl TokenCountPlanner {
    /// For a processor that writes `(height, width)` to `item_sizes`.
    pub(crate) fn height_width(parts: PlannerParts) -> Box<dyn ImagePlanner> {
        Box::new(Self {
            parts,
            item_size: |image| (image.height, image.width),
        })
    }

    /// For a processor that writes `(width, height)` to `item_sizes`.
    pub(crate) fn width_height(parts: PlannerParts) -> Box<dyn ImagePlanner> {
        Box::new(Self {
            parts,
            item_size: |image| (image.width, image.height),
        })
    }
}

impl ImagePlanner for TokenCountPlanner {
    fn plan(&self, images: &[MediaInfo], _budget: Option<usize>) -> Result<Vec<ItemPlan>> {
        let feature_token_counts = images
            .iter()
            .map(|image| self.parts.processor.calculate_num_tokens(image.width, image.height))
            .collect::<std::result::Result<_, _>>()?;
        let batch = PreprocessedEncoderInputs {
            encoder_input: ndarray::ArrayD::<f32>::zeros(vec![0]).into(),
            feature_token_counts,
            item_sizes: images.iter().map(|&image| (self.item_size)(image)).collect(),
            model_specific: HashMap::new(),
        };
        match self.parts.spec.prompt_replacements_for(&self.parts.context, &batch) {
            Ok(replacements) => {
                Ok(replacements.into_iter().map(|replacement| ItemPlan { replacement }).collect())
            }
            // A checkpoint whose replacements read a field only preprocessing
            // produces.
            Err(Error::MultimodalSpec(ModelRegistryError::InvalidPreprocessedField { .. })) => {
                Err(unsupported())
            }
            Err(error) => Err(error),
        }
    }
}
