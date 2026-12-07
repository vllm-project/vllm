// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Step5-VL through the frontend's multimodal preparation.

use llm_multimodal::{MediaContentPart, Modality};
use vllm_chat::multimodal::{MultimodalModelInfo, test_util as mm};
use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
use vllm_engine_core_client::protocol::multimodal::{MmField, MmKwargValue, MmModality};
use vllm_tokenizer::test_utils::TestTokenizer;

use crate::registry;
use crate::test_utils::mm_test_info as test_info;

const STEP3_IM_PATCH_ID: u32 = 151680;
const STEP3_IM_START_ID: u32 = 151681;
const STEP3_IM_END_ID: u32 = 151682;
const STEP3_PATCH_START_ID: u32 = 151683;
const STEP3_PATCH_END_ID: u32 = 151684;
const STEP3_PATCH_NEWLINE_ID: u32 = 151685;

/// Step5-VL reuses Step3-VL's six multimodal special tokens.
fn step3_vl_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<im_patch>", STEP3_IM_PATCH_ID)
        .with_regular_token("<im_start>", STEP3_IM_START_ID)
        .with_regular_token("<im_end>", STEP3_IM_END_ID)
        .with_regular_token("<patch_start>", STEP3_PATCH_START_ID)
        .with_regular_token("<patch_end>", STEP3_PATCH_END_ID)
        .with_regular_token("<patch_newline>", STEP3_PATCH_NEWLINE_ID)
}

fn step5_vl_info() -> MultimodalModelInfo {
    let config = serde_json::json!({"model_type": "step5_vl"});
    test_info("step5_vl", config, step3_vl_tokenizer())
}

#[test]
fn step5_vl_declares_unlimited_image_modality_only() {
    let info = step5_vl_info();
    let raw = mm::lookup_spec(&registry().multimodal, &mm::metadata(&info))
        .expect("step3_vl spec should resolve");
    let limits = raw.modality_limits(&mm::metadata(&info)).unwrap();

    assert_eq!(limits.get(&Modality::Image), Some(&usize::MAX));
    assert_eq!(limits.get(&Modality::Video), None);
    assert_eq!(limits.get(&Modality::Audio), None);
}

#[tokio::test]
async fn step5_vl_image_builds_engine_features() {
    let info = step5_vl_info();
    let media = MediaContentPart::ImageUrl {
        url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=".to_string().into(),
        detail: None,
        uuid: Some("image-1".to_string()),
        max_long_side_pixel: None,
    };
    let mut prompt_token_ids = vec![11, 12, STEP3_IM_PATCH_ID];

    let features = mm::prepare_multimodal(
        &info,
        vec![media],
        &mut prompt_token_ids,
        ModelDtype::Float32,
    )
    .await
    .unwrap();

    // The 1x1 input image yields no sliding-window patches, so the
    // `<im_patch>` marker expands to the global-view span only:
    // `<im_start>` + 169 `<im_patch>` embed tokens + `<im_end>`.
    assert!(prompt_token_ids.contains(&STEP3_IM_PATCH_ID));
    assert!(prompt_token_ids.contains(&STEP3_IM_START_ID));
    assert!(prompt_token_ids.contains(&STEP3_IM_END_ID));
    assert!(!prompt_token_ids.contains(&STEP3_PATCH_START_ID));
    assert!(!prompt_token_ids.contains(&STEP3_PATCH_END_ID));
    assert!(!prompt_token_ids.contains(&STEP3_PATCH_NEWLINE_ID));
    assert_eq!(
        prompt_token_ids.iter().filter(|&&id| id == STEP3_IM_PATCH_ID).count(),
        169
    );

    assert_eq!(features.len(), 1);
    assert_eq!(features[0].modality, MmModality::Image);
    assert_eq!(features[0].identifier, "uuid:image-1");
    assert_eq!(features[0].mm_position.length, 169 + 2);

    let is_embed = features[0].mm_position.is_embed.as_ref().expect("is_embed mask");
    assert_eq!(is_embed.dtype, TensorDtype::Bool);
    assert_eq!(is_embed.shape, vec![169 + 2]);
    let mask = is_embed.data.as_raw_view().expect("inline is_embed mask");
    assert_eq!(mask.first(), Some(&0));
    assert_eq!(mask.last(), Some(&0));
    assert_eq!(mask.iter().filter(|&&bit| bit != 0).count(), 169);

    let data = features[0].data.as_ref().expect("feature data");
    let tensor =
        |key: &str| match &data.get(key).unwrap_or_else(|| panic!("missing `{key}` kwarg")).data {
            Some(MmKwargValue::Tensor(tensor)) => tensor,
            other => panic!("`{key}` should be a tensor, got {other:?}"),
        };

    // Global view, resized to the default 728x728 image size.
    let pixel_values = tensor("pixel_values");
    assert_eq!(pixel_values.dtype, TensorDtype::F32);
    assert_eq!(pixel_values.shape, vec![3, 728, 728]);
    assert!(matches!(data["pixel_values"].field, MmField::Batched(_)));

    // No patches for a 1x1 image: the flat patch tensors are empty
    // but still carry the step3_vl patch_size layout.
    let patch_pixel_values = tensor("patch_pixel_values");
    assert_eq!(patch_pixel_values.dtype, TensorDtype::F32);
    assert_eq!(patch_pixel_values.shape, vec![0, 3, 504, 504]);
    assert!(matches!(data["patch_pixel_values"].field, MmField::Flat(_)));

    let patch_newline_mask = tensor("patch_newline_mask");
    assert_eq!(patch_newline_mask.dtype, TensorDtype::U32);
    assert_eq!(patch_newline_mask.shape, vec![0]);
    assert!(matches!(data["patch_newline_mask"].field, MmField::Flat(_)));

    // Batched fields drop the batch axis, leaving the scalar count.
    let num_patches = tensor("num_patches");
    assert_eq!(num_patches.dtype, TensorDtype::I64);
    assert!(num_patches.shape.is_empty());
    assert_eq!(
        num_patches.data.as_raw_view().expect("inline num_patches").as_ref(),
        0_i64.to_ne_bytes()
    );
    assert!(matches!(data["num_patches"].field, MmField::Batched(_)));
}
