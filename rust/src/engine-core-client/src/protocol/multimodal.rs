// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_tuple::{Deserialize_tuple, Serialize_tuple};

use super::tensor::WireTensor;

/// Modalities represented by engine-ready multimodal features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MmModality {
    Image,
    Audio,
    Video,
}

impl MmModality {
    /// The wire name, matching Python's modality strings.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }
}

/// Multimodal feature payload accepted from higher-level frontend code.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/engine/__init__.py#L88>
pub type MmFeatures = Vec<MmFeatureSpec>;

/// Represents a single multimodal input with its processed data and metadata.
///
/// Used to track multimodal data through processing and caching. A request
/// containing multiple multimodal items will have one `MmFeatureSpec`
/// per item.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L301-L332>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmFeatureSpec {
    /// Represents multimodal data for this feature.
    ///
    /// Can be `None` if the item is cached, to skip IPC between API server
    /// and engine core processes.
    pub data: Option<MmKwargsItem>,

    /// The input modality, e.g., `"image"`, `"audio"`, `"video"`.
    pub modality: MmModality,

    /// The hash for caching encoder outputs (with LoRA prefix if applicable).
    pub identifier: String,

    /// The location of the `modality` tokens corresponding to this item
    /// in the prompt, e.g., `PlaceholderRange(offset=2, length=336)`.
    pub mm_position: PlaceholderRange,

    /// The hash for caching processor outputs (without LoRA prefix).
    #[serde(default)]
    pub mm_hash: Option<String>,

    /// Whether `data` only supplies the layout, not inputs for the encoder, so
    /// the embedding must come from an EC or KV transfer.
    ///
    /// TODO: derive this from `data` instead of storing it. Every producer
    /// sets it to `!has_encoder_input()`, or to `true` for a CPU subset.
    #[serde(default)]
    pub is_metadata_only: bool,
}

/// Placeholder location information for multi-modal data.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L118-L145>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaceholderRange {
    /// The start index of the placeholder in the prompt.
    pub offset: usize,

    /// The length of the placeholder.
    pub length: usize,

    /// A boolean mask of shape `(length,)` indicating which positions
    /// between `offset` and `offset + length` to assign embeddings to.
    /// `None` means all positions.
    #[serde(default)]
    pub is_embed: Option<WireTensor>,
}

impl PlaceholderRange {
    /// The number of positions that take embeddings, like Python's
    /// `get_num_embeds()`. The `is_embed` mask must be stored inline.
    pub fn num_embeds(&self) -> Result<usize, String> {
        let Some(mask) = &self.is_embed else {
            return Ok(self.length);
        };
        let mask = mask
            .data
            .as_raw_view()
            .ok_or_else(|| "is_embed mask must be stored inline".to_string())?;
        Ok(mask.iter().filter(|&&b| b != 0).count())
    }
}

/// A dictionary of processed keyword arguments to pass to the model,
/// corresponding to a single item in `MultiModalDataItems`.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L854-L871>
pub type MmKwargsItem = BTreeMap<String, MmFieldElem>;

/// Represents a processed keyword argument to pass to a model for a
/// `MmKwargsItem`.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L348-L369>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmFieldElem {
    /// The processed value of this field in `MmKwargsItem`, i.e. the
    /// keyword argument value to be passed to the model.
    ///
    /// It may be set to `None` if it is determined that the item is cached
    /// in `EngineCore`.
    pub data: Option<MmKwargValue>,

    /// Defines how to combine this field's processed values with others in
    /// order to batch multi-modal items together for model inference.
    pub field: MmField,
}

/// Processed multimodal keyword argument value.
///
/// Original Python definition (`NestedTensors`) and wire encoding:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L218-L226>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/serial_utils.py#L292-L299>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/serial_utils.py#L456-L465>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MmKwargValue {
    Tensor(WireTensor),
    Int(i64),
    Float(f64),
    List(Vec<MmKwargValue>),
}

impl MmFeatureSpec {
    /// Whether `data` carries an input for the encoder, judged from the kwargs
    /// alone: a field not marked `keep_on_cpu`, such as `pixel_values` or
    /// precomputed `image_embeds`. The `keep_on_cpu` fields, such as grid
    /// sizes, only describe the item's layout. Like Python's
    /// `has_encoder_input` in the EC connector utilities, whose placeholder
    /// metadata fields are all `keep_on_cpu`.
    pub fn has_encoder_input(&self) -> bool {
        self.data.as_ref().is_some_and(|data| {
            data.values().any(|elem| !elem.field.keep_on_cpu() && elem.data.is_some())
        })
    }

    /// Clone this feature keeping only the kwargs fields marked `keep_on_cpu`,
    /// possibly none. These are the fields the engine still reads when it
    /// takes the encoder output from an EC or KV transfer instead of running
    /// the encoder, such as the grid sizes M-RoPE positions are built from.
    /// The encoder input is never kept on the CPU, so the subset is
    /// metadata-only.
    pub fn cpu_subset(&self) -> Self {
        Self {
            data: self.data.as_ref().map(|data| {
                data.iter()
                    .filter(|(_, elem)| elem.field.keep_on_cpu())
                    .map(|(key, elem)| (key.clone(), elem.clone()))
                    .collect()
            }),
            modality: self.modality,
            identifier: self.identifier.clone(),
            mm_position: self.mm_position.clone(),
            mm_hash: self.mm_hash.clone(),
            is_metadata_only: true,
        }
    }

    /// Extract large tensor buffers from this feature in serialized field order.
    pub(crate) fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        if let Some(data) = &mut self.data {
            for elem in data.values_mut() {
                elem.extract_aux_frames(aux_frames, threshold);
            }
        }
        if let Some(is_embed) = &mut self.mm_position.is_embed {
            is_embed.extract_aux_frame(aux_frames, threshold);
        }
    }

    /// Resolve tensor buffers sent in auxiliary frames, the inverse of
    /// [`Self::extract_aux_frames`].
    pub(crate) fn resolve_aux_frames(&mut self, frames: &[Bytes]) -> Result<(), String> {
        if let Some(data) = &mut self.data {
            for elem in data.values_mut() {
                if let Some(value) = &mut elem.data {
                    value.resolve_aux_frames(frames)?;
                }
            }
        }
        if let Some(is_embed) = &mut self.mm_position.is_embed {
            is_embed.resolve_aux_frame(frames)?;
        }
        Ok(())
    }
}

impl MmFieldElem {
    /// Extract large tensor buffers from this field element.
    fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        if let Some(data) = &mut self.data {
            data.extract_aux_frames(aux_frames, threshold);
        }
    }
}

impl MmKwargValue {
    /// Recursively resolve tensor buffers sent in auxiliary frames.
    fn resolve_aux_frames(&mut self, frames: &[Bytes]) -> Result<(), String> {
        match self {
            Self::Tensor(tensor) => tensor.resolve_aux_frame(frames),
            Self::List(values) => values.iter_mut().try_for_each(|v| v.resolve_aux_frames(frames)),
            Self::Int(_) | Self::Float(_) => Ok(()),
        }
    }

    /// Recursively extract large tensor buffers from this nested value.
    fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        match self {
            Self::Tensor(tensor) => tensor.extract_aux_frame(aux_frames, threshold),
            Self::List(values) => {
                for value in values {
                    value.extract_aux_frames(aux_frames, threshold);
                }
            }
            Self::Int(_) | Self::Float(_) => {}
        }
    }
}

/// Defines how to interpret tensor data belonging to a keyword argument for
/// `MultiModalKwargsItems`, and vice versa.
///
/// Original Python definitions and wire encoding:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L385-L630>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/serial_utils.py#L301-L310>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/serial_utils.py#L440-L454>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "MmFieldWire", into = "MmFieldWire")]
pub enum MmField {
    Batched(MmBatchedField),
    Flat(MmFlatField),
    Shared(MmSharedField),
}

impl MmField {
    pub fn keep_on_cpu(&self) -> bool {
        match self {
            Self::Batched(field) => field.keep_on_cpu,
            Self::Flat(field) => field.keep_on_cpu,
            Self::Shared(field) => field.keep_on_cpu,
        }
    }
}

/// Info: `MultiModalFieldConfig.batched`.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L385-L502>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MmBatchedField {
    /// If `True`, then this field is excluded from being moved to the
    /// accelerator when multimodal items are grouped and batched.
    pub keep_on_cpu: bool,
}

/// Info: `MultiModalFieldConfig.flat` and
/// `MultiModalFieldConfig.flat_from_sizes`.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L385-L397>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L505-L603>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MmFlatField {
    /// For each multi-modal item, a slice (`dim=0`) or a tuple of slices
    /// (`dim>0`) that is used to extract the data corresponding to it.
    pub slices: Vec<MmSlice>,

    /// The dimension to extract data, default to 0.
    pub dim: i32,

    /// If `True`, then this field is excluded from being moved to the
    /// accelerator when multimodal items are grouped and batched.
    pub keep_on_cpu: bool,
}

/// Info: `MultiModalFieldConfig.shared`.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L385-L397>
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/multimodal/inputs.py#L606-L630>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MmSharedField {
    pub batch_size: usize,

    /// If `True`, then this field is excluded from being moved to the
    /// accelerator when multimodal items are grouped and batched.
    pub keep_on_cpu: bool,
}

/// Python slice encoded as `(start, stop, step)`.
///
/// Original Python wire encoding:
/// <https://github.com/vllm-project/vllm/blob/5a0a8fc1ea7542394ff315138bd5677b7b53bca1/vllm/v1/serial_utils.py#L199-L204>
#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
pub struct SliceSpec {
    pub start: Option<isize>,
    pub stop: Option<isize>,
    pub step: Option<isize>,
}

/// A single slice or a tuple of slices used by `MmFlatField`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MmSlice {
    Slice(SliceSpec),
    Slices(Vec<SliceSpec>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
struct MmFieldWire {
    name: String,
    inner: MmFieldWireInner,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
enum MmFieldWireInner {
    Batched(MmBatchedField),
    Flat(MmFlatField),
    Shared(MmSharedField),
}

impl TryFrom<MmFieldWire> for MmField {
    type Error = String;

    fn try_from(value: MmFieldWire) -> Result<Self, Self::Error> {
        match (value.name.as_str(), value.inner) {
            ("batched", MmFieldWireInner::Batched(kwargs)) => Ok(Self::Batched(kwargs)),
            ("flat", MmFieldWireInner::Flat(kwargs)) => Ok(Self::Flat(kwargs)),
            ("shared", MmFieldWireInner::Shared(kwargs)) => Ok(Self::Shared(kwargs)),
            (name, _) => Err(format!(
                "mismatched or unknown multimodal field factory {name:?}"
            )),
        }
    }
}

impl From<MmField> for MmFieldWire {
    fn from(value: MmField) -> Self {
        match value {
            MmField::Batched(kwargs) => Self {
                name: "batched".to_string(),
                inner: MmFieldWireInner::Batched(kwargs),
            },
            MmField::Flat(kwargs) => Self {
                name: "flat".to_string(),
                inner: MmFieldWireInner::Flat(kwargs),
            },
            MmField::Shared(kwargs) => Self {
                name: "shared".to_string(),
                inner: MmFieldWireInner::Shared(kwargs),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use rmpv::Value;

    use super::*;
    use crate::protocol::tensor::WireArrayData;

    fn encode_value<T: Serialize>(value: &T) -> Value {
        let bytes = rmp_serde::to_vec_named(value).expect("encode value");
        rmpv::decode::read_value(&mut Cursor::new(bytes)).expect("decode value")
    }

    #[test]
    fn num_embeds_counts_embed_positions() {
        let mut range = PlaceholderRange {
            offset: 3,
            length: 4,
            is_embed: None,
        };
        assert_eq!(range.num_embeds(), Ok(4));
        range.is_embed =
            Some(WireTensor::from_bool(vec![4], vec![true, false, true, false]).unwrap());
        assert_eq!(range.num_embeds(), Ok(2));
        range.is_embed.as_mut().unwrap().data = WireArrayData::AuxIndex(1);
        assert!(range.num_embeds().is_err());
    }

    #[test]
    fn multimodal_field_serializes_to_python_factory_tuple() {
        let field = MmField::Flat(MmFlatField {
            slices: vec![MmSlice::Slice(SliceSpec {
                start: Some(0),
                stop: Some(1200),
                step: None,
            })],
            dim: 0,
            keep_on_cpu: false,
        });

        let value = encode_value(&field);
        let Value::Array(items) = value else {
            panic!("field should encode as tuple array");
        };
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_str(), Some("flat"));

        let Value::Map(kwargs) = &items[1] else {
            panic!("field kwargs should encode as map");
        };
        assert!(kwargs.iter().any(|(key, _)| key.as_str() == Some("slices")));
        assert!(kwargs.iter().any(|(key, _)| key.as_str() == Some("dim")));
        assert!(kwargs.iter().any(|(key, _)| key.as_str() == Some("keep_on_cpu")));
    }

    #[test]
    fn cpu_subset_keeps_only_keep_on_cpu_fields() {
        let elem = |value, keep_on_cpu| MmFieldElem {
            data: Some(MmKwargValue::Int(value)),
            field: MmField::Batched(MmBatchedField { keep_on_cpu }),
        };
        let feature = MmFeatureSpec {
            data: Some(BTreeMap::from([
                ("pixel_values".to_owned(), elem(1, false)),
                ("image_grid_thw".to_owned(), elem(2, true)),
            ])),
            modality: MmModality::Image,
            identifier: "uuid:image".to_owned(),
            mm_position: PlaceholderRange {
                offset: 3,
                length: 4,
                is_embed: None,
            },
            mm_hash: Some("uuid:image".to_owned()),
            is_metadata_only: false,
        };

        let subset = feature.cpu_subset();
        assert!(feature.has_encoder_input());
        assert!(!subset.has_encoder_input());
        assert_eq!(
            subset,
            MmFeatureSpec {
                data: Some(BTreeMap::from([(
                    "image_grid_thw".to_owned(),
                    elem(2, true)
                )])),
                is_metadata_only: true,
                ..feature.clone()
            }
        );
        // No CPU field leaves an empty map, which is not a cache-only `None`.
        let mut gpu_only = feature;
        gpu_only.data.as_mut().unwrap().remove("image_grid_thw");
        assert_eq!(gpu_only.cpu_subset().data, Some(BTreeMap::new()));
    }

    #[test]
    fn multimodal_field_round_trips_python_factory_tuple() {
        let field = MmField::Batched(MmBatchedField { keep_on_cpu: true });
        let encoded = rmp_serde::to_vec_named(&field).expect("encode field");
        let decoded: MmField = rmp_serde::from_slice(&encoded).expect("decode field");
        assert_eq!(decoded, field);
    }
}
