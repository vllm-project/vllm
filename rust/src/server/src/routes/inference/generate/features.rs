// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal features passed from render or an encoder to generate.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use thiserror_ext::AsReport as _;
use vllm_engine_core_client::protocol::multimodal::{
    MmFeatureSpec, MmFeatures, MmKwargsItem, MmModality, PlaceholderRange,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::types::PlaceholderRangeInfo;
use crate::error::{ApiError, bail_invalid_request, server_error};
use crate::mm_wire;

/// Modality order breaks ties when the consumer sorts shared spans by offset.
type ModalityItems<T> = IndexMap<MmModality, Vec<T>>;

/// Mirrors the Python vLLM `MultiModalFeatures` class.
///
/// Each modality maps to parallel lists, one entry per item in placeholder
/// order. As the render docs specify, unset `kwargs_data` and `mm_metadata`
/// are `null` rather than absent.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiModalFeatures {
    /// Item identifiers: the request's `uuid` for the item tagged `uuid:`,
    /// else its content hash tagged `content:`.
    pub mm_hashes: ModalityItems<String>,
    pub mm_placeholders: ModalityItems<PlaceholderRangeInfo>,
    /// Base64-encoded MessagePack `MultiModalKwargsItem`s. Render sets it only
    /// for `mm_payload: "tensors"`.
    #[serialize_always]
    pub kwargs_data: Option<ModalityItems<Option<String>>>,
    /// Each item's `keep_on_cpu` fields, encoded like `kwargs_data`, which
    /// prefill still needs when the embeddings arrive through the EC
    /// connector. Render sets this to `null` for `mm_payload: "none"` or when
    /// a modality has none. An encoder retains items with empty maps.
    #[serialize_always]
    pub mm_metadata: Option<ModalityItems<Option<String>>>,
    /// Python's object-store references to processed tensors, which the Rust
    /// frontend does not load (it refuses `--mm-tensor-refs-config`). Modeled
    /// only so that a reference is rejected instead of ignored.
    pub kwargs_refs: Option<ModalityItems<Option<serde_json::Value>>>,
}

/// Which multimodal payload render returns, mirroring Python's `MMPayload`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MmPayload {
    /// Hashes, placeholders, processed tensors and `mm_metadata`.
    #[default]
    Tensors,
    /// Hashes, placeholders and `mm_metadata`, for prefill that loads the
    /// embeddings through the EC connector.
    Metadata,
    /// Hashes and placeholders only, for callers that route on the prompt
    /// layout. Such features cannot be sent to generate.
    None,
}

impl MultiModalFeatures {
    /// Group prepared features by modality, keeping their order.
    pub(crate) fn from_prepared(
        features: MmFeatures,
        payload: MmPayload,
    ) -> Result<Self, ApiError> {
        Self::from_items(features, payload, |mut data| {
            data.retain(|_, elem| elem.field.keep_on_cpu());
            (!data.is_empty()).then_some(data)
        })
    }

    /// An empty map tells the EC consumer the item needs no CPU fields.
    /// A missing item would require a processor cache lookup.
    pub(super) fn from_prompt_features(features: &[MmFeatureSpec]) -> Result<Self, ApiError> {
        Self::from_items(
            features.iter().map(MmFeatureSpec::cpu_subset),
            MmPayload::Metadata,
            Some,
        )
    }

    fn from_items(
        features: impl IntoIterator<Item = MmFeatureSpec>,
        payload: MmPayload,
        metadata_for: impl Fn(MmKwargsItem) -> Option<MmKwargsItem>,
    ) -> Result<Self, ApiError> {
        let mut mm_hashes = ModalityItems::new();
        let mut mm_placeholders = ModalityItems::new();
        let mut kwargs_data = (payload == MmPayload::Tensors).then(ModalityItems::new);
        let mut mm_metadata = (payload != MmPayload::None).then(ModalityItems::new);
        for feature in features {
            let modality = feature.modality;
            let position = feature.mm_position;
            mm_hashes.entry(modality).or_default().push(feature.identifier);
            mm_placeholders.entry(modality).or_default().push(PlaceholderRangeInfo {
                offset: position.offset,
                length: position.length,
                is_embed: position
                    .is_embed
                    .as_ref()
                    .map(mm_wire::mask_to_bools)
                    .transpose()
                    .map_err(|error| server_error!("{error}"))?,
            });
            if let Some(kwargs_data) = &mut kwargs_data {
                let data = feature.data.as_ref().map(encode_kwargs).transpose()?;
                kwargs_data.entry(modality).or_default().push(data);
            }
            if let Some(mm_metadata) = &mut mm_metadata {
                let metadata = feature.data.and_then(&metadata_for);
                let encoded = metadata.as_ref().map(encode_kwargs).transpose()?;
                mm_metadata.entry(modality).or_default().push(encoded);
            }
        }
        let mm_metadata = mm_metadata
            .filter(|metadata| metadata.values().all(|items| items.iter().any(Option::is_some)));
        if payload == MmPayload::Metadata && mm_metadata.is_none() {
            bail_invalid_request!(
                param = "mm_payload",
                "mm_payload='metadata' requires metadata for every modality in the request. Render with mm_payload='tensors' instead."
            );
        }
        Ok(Self {
            mm_hashes,
            mm_placeholders,
            kwargs_data,
            mm_metadata,
            kwargs_refs: None,
        })
    }

    /// Rebuild the prepared features, ordered by placeholder offset.
    ///
    /// Every item must carry kwargs or metadata: the Rust frontend has no
    /// multimodal processor cache to resolve a missing item from. As in
    /// Python, an item's metadata fields override its kwargs fields. An item
    /// without an encoder input is marked `is_metadata_only` whether it came
    /// in `kwargs_data` or `mm_metadata`: its embedding has to come through
    /// the EC connector or remote prefill KV.
    pub(crate) fn into_prepared(self) -> Result<MmFeatures, ApiError> {
        let Self {
            mm_hashes,
            mut mm_placeholders,
            mut kwargs_data,
            mut mm_metadata,
            kwargs_refs,
        } = self;
        if kwargs_refs.iter().flat_map(IndexMap::values).flatten().any(Option::is_some) {
            bail_invalid_request!(
                param = "features",
                "features.kwargs_refs is not supported; send kwargs_data or mm_metadata instead."
            );
        }
        if kwargs_data.is_none() && mm_metadata.is_none() {
            bail_invalid_request!(
                param = "features",
                "features.kwargs_data or mm_metadata is required; cache-only multimodal features are not supported."
            );
        }
        let covers_hashes = |items: &Option<ModalityItems<Option<String>>>| {
            items.as_ref().is_none_or(|items| items.len() == mm_hashes.len())
        };
        if mm_placeholders.len() != mm_hashes.len()
            || !covers_hashes(&kwargs_data)
            || !covers_hashes(&mm_metadata)
        {
            bail_invalid_request!(
                param = "features",
                "features.mm_hashes, mm_placeholders, kwargs_data and mm_metadata must use the same modalities."
            );
        }

        let mut features = Vec::new();
        for (modality, hashes) in mm_hashes {
            let placeholders = mm_placeholders.swap_remove(&modality);
            let kwargs_items = take_items(&mut kwargs_data, modality, hashes.len());
            let metadata_items = take_items(&mut mm_metadata, modality, hashes.len());
            let (Some(placeholders), Some(kwargs_items), Some(metadata_items)) =
                (placeholders, kwargs_items, metadata_items)
            else {
                bail_invalid_request!(
                    param = "features",
                    "features.mm_hashes, mm_placeholders, kwargs_data and mm_metadata must use the same modalities."
                );
            };
            if placeholders.len() != hashes.len()
                || kwargs_items.len() != hashes.len()
                || metadata_items.len() != hashes.len()
            {
                bail_invalid_request!(
                    param = "features",
                    "features.{} lists must have the same length.",
                    modality.as_str()
                );
            }
            for (((hash, placeholder), kwargs), metadata) in
                hashes.into_iter().zip(placeholders).zip(kwargs_items).zip(metadata_items)
            {
                if kwargs.is_none() && metadata.is_none() {
                    bail_invalid_request!(
                        param = "features",
                        "features.kwargs_data or mm_metadata items must be set; cache-only multimodal features are not supported."
                    );
                }
                let mut data = kwargs
                    .map(|item| decode_kwargs(&item, "kwargs_data"))
                    .transpose()?
                    .unwrap_or_default();
                if let Some(metadata) = metadata {
                    data.extend(decode_kwargs(&metadata, "mm_metadata")?);
                }
                let is_embed = placeholder
                    .is_embed
                    .map(|mask| WireTensor::from_bool(vec![placeholder.length], mask))
                    .transpose()
                    .map_err(|error| {
                        ApiError::invalid_request(
                            format!("invalid features.mm_placeholders is_embed: {error}"),
                            Some("features"),
                        )
                    })?;
                let mut feature = MmFeatureSpec {
                    data: Some(data),
                    modality,
                    // Like Python, the hash also identifies the item.
                    identifier: hash.clone(),
                    mm_hash: Some(hash),
                    mm_position: PlaceholderRange {
                        offset: placeholder.offset,
                        length: placeholder.length,
                        is_embed,
                    },
                    is_metadata_only: false,
                };
                feature.is_metadata_only = !feature.has_encoder_input();
                features.push(feature);
            }
        }
        features.sort_by_key(|feature| feature.mm_position.offset);
        Ok(features)
    }
}

fn take_items(
    items: &mut Option<ModalityItems<Option<String>>>,
    modality: MmModality,
    n: usize,
) -> Option<Vec<Option<String>>> {
    match items {
        Some(items) => items.swap_remove(&modality),
        None => Some(vec![None; n]),
    }
}

fn encode_kwargs(item: &MmKwargsItem) -> Result<String, ApiError> {
    mm_wire::encode_kwargs(item)
        .map(|bytes| BASE64.encode(bytes))
        .map_err(|error| server_error!("{error}"))
}

fn decode_kwargs(item: &str, field: &str) -> Result<MmKwargsItem, ApiError> {
    BASE64
        .decode(item)
        .map_err(|error| error.to_report_string())
        .and_then(|bytes| mm_wire::decode_kwargs(&bytes))
        .map_err(|error| {
            ApiError::invalid_request(
                format!("invalid features.{field}: {error}"),
                Some("features"),
            )
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use vllm_engine_core_client::protocol::multimodal::{
        MmBatchedField, MmField, MmFieldElem, MmKwargValue,
    };

    use super::*;

    fn field(keep_on_cpu: bool, values: Vec<f32>) -> MmFieldElem {
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(
                WireTensor::from_f32(vec![values.len()], values).unwrap(),
            )),
            field: MmField::Batched(MmBatchedField { keep_on_cpu }),
        }
    }

    fn metadata_feature(modality: MmModality, offset: usize, with_grid: bool) -> MmFeatureSpec {
        let mut feature = feature(modality, offset, None);
        let data = feature.data.as_mut().unwrap();
        if with_grid {
            data.insert(
                "image_grid_thw".to_owned(),
                field(true, vec![1.0, 2.0, 2.0]),
            );
        }
        feature
    }

    fn wire_keys(features: &MultiModalFeatures) -> (Vec<String>, Vec<String>) {
        let json = serde_json::to_value(features).unwrap();
        let object = json.as_object().unwrap();
        let mut keys = object.keys().cloned().collect::<Vec<_>>();
        let mut nulls = object
            .iter()
            .filter(|(_, value)| value.is_null())
            .map(|(key, _)| key.clone())
            .collect::<Vec<_>>();
        keys.sort();
        nulls.sort();
        (keys, nulls)
    }

    fn feature(modality: MmModality, offset: usize, is_embed: Option<Vec<bool>>) -> MmFeatureSpec {
        let length = is_embed.as_ref().map_or(2, Vec::len);
        MmFeatureSpec {
            data: Some(BTreeMap::from([(
                "pixel_values".to_owned(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(
                        WireTensor::from_f32(vec![2], vec![1.0, 2.0]).unwrap(),
                    )),
                    field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                },
            )])),
            modality,
            identifier: format!("{}-{offset}", modality.as_str()),
            mm_hash: Some(format!("{}-{offset}", modality.as_str())),
            mm_position: PlaceholderRange {
                offset,
                length,
                is_embed: is_embed.map(|mask| WireTensor::from_bool(vec![length], mask).unwrap()),
            },
            is_metadata_only: false,
        }
    }

    /// Render's JSON features rebuild the same prepared features in generate.
    #[test]
    fn features_round_trip_through_json() {
        let prepared = vec![
            feature(MmModality::Image, 1, None),
            feature(MmModality::Audio, 4, None),
            feature(MmModality::Image, 8, Some(vec![true, false, true])),
        ];

        let features =
            MultiModalFeatures::from_prepared(prepared.clone(), MmPayload::Tensors).unwrap();
        let json = serde_json::to_value(&features).unwrap();
        assert_eq!(
            json["mm_hashes"]["image"],
            serde_json::json!(["image-1", "image-8"])
        );
        assert!(json["mm_placeholders"]["image"][0].get("is_embed").is_none());
        let decoded: MultiModalFeatures = serde_json::from_value(json).unwrap();

        assert_eq!(decoded.into_prepared().unwrap(), prepared);
    }

    #[test]
    fn prompt_features_preserve_shared_spans_and_parallel_metadata() {
        let prepared = [
            feature(MmModality::Video, 1, Some(vec![true, false])),
            feature(MmModality::Audio, 1, Some(vec![false, true])),
            metadata_feature(MmModality::Image, 4, true),
            metadata_feature(MmModality::Image, 7, false),
        ];
        let features = MultiModalFeatures::from_prompt_features(&prepared).unwrap();
        let wire = serde_json::to_vec(&features).unwrap();
        let decoded: MultiModalFeatures = serde_json::from_slice(&wire).unwrap();
        let expected: Vec<_> = prepared.iter().map(MmFeatureSpec::cpu_subset).collect();
        assert_eq!(decoded.into_prepared().unwrap(), expected);
    }

    #[test]
    fn hash_only_features_are_rejected_by_generate() {
        let features = MultiModalFeatures::from_prepared(
            vec![feature(MmModality::Image, 1, None)],
            MmPayload::None,
        )
        .unwrap();
        assert_eq!(features.kwargs_data, None);

        let error = features.into_prepared().unwrap_err();
        assert!(
            error.to_error_response().error.message.contains("cache-only"),
            "{error:?}"
        );
    }

    #[test]
    fn features_with_reserved_model_argument_are_rejected() {
        for modality in [MmModality::Image, MmModality::Video, MmModality::Audio] {
            let mut item = feature(modality, 0, None);
            let data = item.data.as_mut().unwrap();
            let value = data.remove("pixel_values").unwrap();
            data.insert("self".to_owned(), value);
            let features =
                MultiModalFeatures::from_prepared(vec![item], MmPayload::Tensors).unwrap();

            let error = features.into_prepared().unwrap_err().to_error_response().error;
            assert_eq!(error.code, 400);
            assert_eq!(error.param.as_deref(), Some("features"));
            assert!(error.message.contains("reserved key 'self'"));
        }
    }

    #[test]
    fn features_with_mismatched_lists_are_rejected() {
        let mut features = MultiModalFeatures::from_prepared(
            vec![
                feature(MmModality::Image, 1, None),
                feature(MmModality::Image, 4, None),
            ],
            MmPayload::Tensors,
        )
        .unwrap();
        features.mm_hashes.get_mut(&MmModality::Image).unwrap().pop();

        features.into_prepared().unwrap_err();
    }

    #[test]
    fn features_wire_keys_match_python_for_each_payload() {
        let keys = [MmPayload::Tensors, MmPayload::Metadata, MmPayload::None].map(|payload| {
            let prepared = vec![metadata_feature(MmModality::Image, 1, true)];
            (
                payload,
                wire_keys(&MultiModalFeatures::from_prepared(prepared, payload).unwrap()),
            )
        });
        expect_test::expect![[r#"
            [
                (
                    Tensors,
                    (
                        [
                            "kwargs_data",
                            "mm_hashes",
                            "mm_metadata",
                            "mm_placeholders",
                        ],
                        [],
                    ),
                ),
                (
                    Metadata,
                    (
                        [
                            "kwargs_data",
                            "mm_hashes",
                            "mm_metadata",
                            "mm_placeholders",
                        ],
                        [
                            "kwargs_data",
                        ],
                    ),
                ),
                (
                    None,
                    (
                        [
                            "kwargs_data",
                            "mm_hashes",
                            "mm_metadata",
                            "mm_placeholders",
                        ],
                        [
                            "kwargs_data",
                            "mm_metadata",
                        ],
                    ),
                ),
            ]
        "#]]
        .assert_debug_eq(&keys);
    }

    #[test]
    fn metadata_only_features_round_trip_through_json() {
        let prepared = vec![metadata_feature(MmModality::Image, 1, true)];
        let features =
            MultiModalFeatures::from_prepared(prepared.clone(), MmPayload::Metadata).unwrap();
        assert_eq!(features.kwargs_data, None);

        let decoded: MultiModalFeatures =
            serde_json::from_value(serde_json::to_value(&features).unwrap()).unwrap();
        let rebuilt = decoded.into_prepared().unwrap();
        let mut expected = prepared;
        expected[0].data.as_mut().unwrap().remove("pixel_values");
        expected[0].is_metadata_only = true;
        assert_eq!(rebuilt, expected);
    }

    #[test]
    fn tensors_features_carry_metadata_without_needing_ec() {
        let prepared = vec![metadata_feature(MmModality::Image, 1, true)];
        let features =
            MultiModalFeatures::from_prepared(prepared.clone(), MmPayload::Tensors).unwrap();
        assert!(features.mm_metadata.is_some());
        assert_eq!(features.into_prepared().unwrap(), prepared);
    }

    /// Like Python's `merge_mm_kwargs_items`, an item's metadata fields
    /// override its kwargs fields, and its other kwargs fields stay.
    #[test]
    fn metadata_overrides_kwargs_fields_on_merge() {
        let prepared = vec![metadata_feature(MmModality::Image, 1, true)];
        let mut features = MultiModalFeatures::from_prepared(prepared, MmPayload::Tensors).unwrap();
        let metadata = MmKwargsItem::from([(
            "image_grid_thw".to_owned(),
            field(true, vec![1.0, 4.0, 4.0]),
        )]);
        features.mm_metadata.as_mut().unwrap().get_mut(&MmModality::Image).unwrap()[0] =
            Some(encode_kwargs(&metadata).unwrap());

        let rebuilt = features.into_prepared().unwrap();
        let data = rebuilt[0].data.as_ref().unwrap();
        assert_eq!(data["image_grid_thw"], metadata["image_grid_thw"]);
        assert!(data.contains_key("pixel_values"));
    }

    /// Like Python's `metadata_only_indices`, only the item without kwargs is
    /// metadata-only, so a full item does not let another item skip the
    /// transfer requirement; an item with neither kwargs nor metadata is not
    /// metadata-only but cache-only, which is rejected.
    #[test]
    fn metadata_only_items_are_checked_per_item() {
        let mixed = |second_has_metadata: bool| {
            let prepared = vec![
                metadata_feature(MmModality::Image, 1, true),
                metadata_feature(MmModality::Image, 4, true),
            ];
            let mut features =
                MultiModalFeatures::from_prepared(prepared, MmPayload::Tensors).unwrap();
            features.kwargs_data.as_mut().unwrap().get_mut(&MmModality::Image).unwrap()[1] = None;
            if !second_has_metadata {
                features.mm_metadata.as_mut().unwrap().get_mut(&MmModality::Image).unwrap()[1] =
                    None;
            }
            features.into_prepared()
        };

        let flags = mixed(true)
            .unwrap()
            .iter()
            .map(|feature| feature.is_metadata_only)
            .collect::<Vec<_>>();
        assert_eq!(flags, [false, true]);
        let error = mixed(false).unwrap_err();
        assert!(
            error.to_error_response().error.message.contains("cache-only"),
            "{error:?}"
        );
    }

    /// A tensor reference is rejected rather than ignored, which would turn
    /// its item into a metadata-only one; `null` entries are accepted.
    #[test]
    fn kwargs_refs_are_rejected() {
        let with_refs = |reference: serde_json::Value| {
            let prepared = vec![metadata_feature(MmModality::Image, 1, true)];
            let mut json = serde_json::to_value(
                MultiModalFeatures::from_prepared(prepared, MmPayload::Metadata).unwrap(),
            )
            .unwrap();
            json["kwargs_refs"] = serde_json::json!({"image": [reference]});
            serde_json::from_value::<MultiModalFeatures>(json).unwrap().into_prepared()
        };

        let error = with_refs(serde_json::json!({"uri": "s3://bucket/item"})).unwrap_err();
        let response = error.to_error_response();
        assert_eq!(response.error.param.as_deref(), Some("features"));
        assert!(response.error.message.contains("kwargs_refs"), "{error:?}");
        with_refs(serde_json::Value::Null).unwrap();
    }

    #[test]
    fn modality_without_metadata_nulls_mm_metadata() {
        let prepared = || {
            vec![
                metadata_feature(MmModality::Image, 1, true),
                metadata_feature(MmModality::Video, 4, false),
            ]
        };
        let tensors = MultiModalFeatures::from_prepared(prepared(), MmPayload::Tensors).unwrap();
        assert_eq!(tensors.mm_metadata, None);
        assert!(tensors.kwargs_data.is_some());
        let json = serde_json::to_value(&tensors).unwrap();
        assert_eq!(json.get("mm_metadata"), Some(&serde_json::Value::Null));

        let error = MultiModalFeatures::from_prepared(prepared(), MmPayload::Metadata).unwrap_err();
        let response = error.to_error_response();
        assert_eq!(response.error.param.as_deref(), Some("mm_payload"));
        assert!(
            response.error.message.contains("requires metadata for every modality"),
            "{error:?}"
        );
    }
}
