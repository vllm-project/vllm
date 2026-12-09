// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The model families built into vLLM's Rust frontend: their renderers,
//! parser registrations, and multimodal specs, registered into a
//! [`ModelRegistry`] by [`register`].
//!
//! Multimodal specs live here until `llm-multimodal` ships them. Both the
//! specs and the model type aliases are consulted before the `llm-multimodal`
//! registry. Once `llm-multimodal` supports a model, delete its entry in the
//! same change that bumps the dependency. The default item limits hold vLLM's
//! own per-model serving defaults, which stay here whichever crate provides
//! the spec.

use vllm_chat::ModelRegistry;

mod beam;
mod cohere;
mod deepseek;
mod ergo;
mod gemma;
mod glm;
mod granite;
mod harmony;
mod hermes;
mod hy;
mod inkling;
mod internlm;
mod kimi;
mod llama;
mod mimo;
mod minimax;
mod mistral;
mod muse;
mod nemotron;
mod qwen;
mod seed_oss;
mod step;

#[cfg(test)]
mod test_utils;
#[cfg(test)]
mod tests;

/// Every family's registration, run in this order.
const FAMILIES: &[fn(&mut ModelRegistry)] = &[
    mistral::register,
    mimo::register,
    deepseek::register,
    qwen::register,
    hermes::register,
    internlm::register,
    llama::register,
    glm::register,
    granite::register,
    kimi::register,
    minimax::register,
    step::register,
    seed_oss::register,
    cohere::register,
    nemotron::register,
    ergo::register,
    gemma::register,
    hy::register,
    inkling::register,
    muse::register,
    harmony::register,
    beam::register,
];

/// Register every built-in model family.
pub fn register(registry: &mut ModelRegistry) {
    for family in FAMILIES {
        family(registry);
    }
}

/// The generic frontend plus every built-in family.
pub fn registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    register(&mut registry);
    registry
}
