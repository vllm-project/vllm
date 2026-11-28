// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_engine_core_client::protocol::tensor::WireNdArray;

use crate::error::{ApiError, server_error};

/// JSON rows of activation monitor scores, as Python's `ndarray.tolist()`
/// returns them.
///
/// Widened to `f64` so each value prints like Python's float of the same
/// float32 (e.g. `0.30000001192092896`), not as the shortest `f32` text.
pub(crate) fn activation_scores_json(
    scores: Option<&WireNdArray>,
) -> Result<Option<Vec<Vec<f64>>>, ApiError> {
    scores
        .map(|scores| {
            scores.f32_rows_as_f64().ok_or_else(|| {
                server_error!(
                    "activation scores must be a float32 matrix, got {:?} {:?}",
                    scores.dtype,
                    scores.shape
                )
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_scores_print_like_python_floats() {
        let scores = WireNdArray::from_f32(vec![2, 2], vec![0.25, 0.3, -1.5, 2.0]).unwrap();
        let json = serde_json::to_string(&activation_scores_json(Some(&scores)).unwrap()).unwrap();
        // `np.array([[0.25, 0.3], [-1.5, 2.0]], np.float32).tolist()`
        expect_test::expect![[r#"[[0.25,0.30000001192092896],[-1.5,2.0]]"#]].assert_eq(&json);
    }

    #[test]
    fn activation_scores_reject_non_matrices() {
        let scores = WireNdArray::from_f32(vec![4], vec![0.0; 4]).unwrap();
        assert!(activation_scores_json(Some(&scores)).is_err());
        assert_eq!(activation_scores_json(None).unwrap(), None);
    }
}
