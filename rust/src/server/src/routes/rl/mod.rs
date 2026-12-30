// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Development-only routes for RL training, the counterpart of Python's
//! `vllm/entrypoints/rl/online`.

pub(super) mod abort_requests;
pub(super) mod pause;
pub(super) mod weight_checker;
pub(super) mod weight_transfer;
pub(super) mod world_size;

#[cfg(test)]
mod tests;
