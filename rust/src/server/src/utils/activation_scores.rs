// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use thiserror_ext::AsReport as _;
use vllm_engine_core_client::protocol::tensor::WireNdArray;

use crate::error::{ApiError, server_error};

/// JSON rows of activation monitor scores.
pub(crate) fn activation_scores_json(
    scores: Option<&WireNdArray>,
) -> Result<Option<Vec<Vec<f32>>>, ApiError> {
    scores
        .map(|scores| {
            (scores.f32_rows())
                .map_err(|error| server_error!("invalid activation scores: {}", error.as_report()))
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_scores_print_as_float32() {
        let scores = WireNdArray::from_f32(vec![2, 2], vec![0.25, 0.3, -1.5, 2.0]).unwrap();
        let json = serde_json::to_string(&activation_scores_json(Some(&scores)).unwrap()).unwrap();
        expect_test::expect![[r#"[[0.25,0.3],[-1.5,2.0]]"#]].assert_eq(&json);
    }

    #[test]
    fn activation_scores_reject_non_matrices() {
        let scores = WireNdArray::from_f32(vec![4], vec![0.0; 4]).unwrap();
        assert!(activation_scores_json(Some(&scores)).is_err());
        assert_eq!(activation_scores_json(None).unwrap(), None);
    }
}
