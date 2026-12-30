// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Protobuf media adaptation into the shared multimodal preparation boundary.

<<<<<<< HEAD
use std::collections::BTreeMap;
use std::io::Cursor;

use llm_multimodal::ImageDetail;
use llm_multimodal::tracker::{MAX_SAMPLE_FPS, MIN_SAMPLE_FPS};
use prost::Message;
=======
>>>>>>> origin/main
use serde::Deserialize;
use thiserror_ext::AsReport as _;
use tonic::Status;
use url::Url;
use vllm_chat::MediaContentPart;
<<<<<<< HEAD
use vllm_chat::multimodal::{MediaOptions, MultimodalInput, PlacedMedia};
use vllm_engine_core_client::protocol::dtype::{Endianness, NumpyDtype, TensorDtype};
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem,
    MmModality, MmSlice, PlaceholderRange, SliceSpec,
};
=======
use vllm_chat::multimodal::{
    MAX_SAMPLE_FPS, MIN_SAMPLE_FPS, MultimodalInput, RawMedia, RawMediaAtPlaceholder,
};
use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};
>>>>>>> origin/main
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::convert::proto_struct_to_json;
use super::pb;

/// Maximum inline feature payload accepted in one gRPC request.
/// Kwargs, `.npy` tensor bytes, and serialized metadata all count.
const MAX_INLINE_MM_BYTES: usize = 16 * 1024 * 1024;
const MAX_MSGPACK_DEPTH: usize = 32;

/// Adapt a request containing raw media, expanded media, preprocessed features,
/// or a mix of preprocessed features and expanded media.
///
/// Raw media whose prompt tokens are not expanded yet cannot be mixed with
/// either of the others, because expanding its markers would shift the prompt
/// positions they declare. Shared media preparation validates features, spans,
/// model support, item limits, and prompt bounds.
pub(super) fn from_proto(
    media: Vec<pb::MediaItem>,
    video_fps: Option<f64>,
    allow_metadata_only: bool,
) -> Result<MultimodalInput, Status> {
<<<<<<< HEAD
    let is_feature =
        |item: &pb::MediaItem| matches!(item.source, Some(pb::media_item::Source::Features(_)));
    if !media.iter().any(is_feature) {
        return raw_parts_from_proto(media, video_fps).map(MultimodalInput::Raw);
    }
    let mut encoded_bytes = 0usize;
    for item in &media {
        match &item.source {
            Some(pb::media_item::Source::Features(feature)) => {
                encoded_bytes = encoded_bytes.saturating_add(inline_feature_payload_bytes(feature));
            }
            _ if item.marker_offset.is_none() => return Err(mixed_media_error()),
            _ => {}
        }
    }
    if encoded_bytes > MAX_INLINE_MM_BYTES {
        return Err(Status::resource_exhausted(format!(
            "inline multimodal payload exceeds {MAX_INLINE_MM_BYTES} bytes"
        )));
    }
    let mut features = Vec::new();
    let mut raw = Vec::new();
    for (index, item) in media.into_iter().enumerate() {
        if is_feature(&item) {
            features.push(
                feature_from_proto(item, allow_metadata_only).map_err(|error| {
                    Status::new(error.code(), format!("media[{index}]: {}", error.message()))
                })?,
            );
        } else {
            let marker_offset = usize::try_from(item.marker_offset.unwrap_or_default())
                .map_err(|_| Status::invalid_argument("marker_offset exceeds platform limits"))?;
            raw.push(PlacedMedia {
                part: raw_part_from_proto(index, item, video_fps)?,
                marker_offset,
            });
        }
    }
    if raw.is_empty() {
        Ok(MultimodalInput::Preprocessed(features))
    } else {
        Ok(MultimodalInput::Mixed { raw, features })
    }
=======
    let video_fps = video_fps(media_io_kwargs)?;
    let mut has_features = false;
    let mut has_expanded = false;
    let mut has_unexpanded = false;
    let mut encoded_bytes = 0usize;

    for (index, item) in media.iter().enumerate() {
        match &item.source {
            Some(pb::media_item::Source::Features(feature)) => {
                has_features = true;
                encoded_bytes =
                    encoded_bytes.saturating_add(feature.kwargs.as_ref().map_or(0, Vec::len));
            }
            Some(pb::media_item::Source::Expanded(_)) => has_expanded = true,
            Some(_) => has_unexpanded = true,
            None => {
                return Err(Status::invalid_argument(format!(
                    "media[{index}].source is required"
                )));
            }
        }
    }

    if !has_features && !has_expanded {
        return raw_parts_from_proto(media, video_fps).map(MultimodalInput::from);
    }
    if has_unexpanded {
        return Err(mixed_media_error());
    }
    if video_fps.is_some() {
        let message = if has_expanded {
            "media_io_kwargs is not supported with expanded media"
        } else {
            "media_io_kwargs cannot change preprocessed media features"
        };
        return Err(Status::invalid_argument(message));
    }
    check_inline_kwargs_size(encoded_bytes)?;

    let mut preprocessed = Vec::new();
    let mut expanded_items = Vec::new();
    for (index, mut item) in media.into_iter().enumerate() {
        match item.source.take() {
            Some(pb::media_item::Source::Expanded(expanded)) => {
                expanded_items.push(expanded_from_proto(index, item, expanded)?);
            }
            source => {
                item.source = source;
                let feature = feature_from_proto(item).map_err(|error| {
                    Status::new(error.code(), format!("media[{index}]: {}", error.message()))
                })?;
                preprocessed.push(feature);
            }
        }
    }
    Ok(MultimodalInput {
        preprocessed,
        raw: RawMedia::AtPlaceholders(expanded_items),
    })
}

/// Convert one expanded item, its source taken off `item`, to the chat layer's
/// type. The span, its modality, and `mm_hash` are checked there, against the
/// worker's own preprocessing.
fn expanded_from_proto(
    index: usize,
    mut item: pb::MediaItem,
    expanded: pb::ExpandedMedia,
) -> Result<RawMediaAtPlaceholder, Status> {
    let offset = usize::try_from(expanded.offset).map_err(|_| {
        Status::invalid_argument(format!(
            "media[{index}]: expanded.offset exceeds platform limits"
        ))
    })?;
    let length = usize::try_from(expanded.length).map_err(|_| {
        Status::invalid_argument(format!(
            "media[{index}]: expanded.length exceeds platform limits"
        ))
    })?;
    if expanded.mm_hash.as_ref().is_some_and(String::is_empty) {
        return Err(Status::invalid_argument(format!(
            "media[{index}]: mm_hash must be nonempty"
        )));
    }
    item.source = Some(match expanded.source {
        Some(pb::expanded_media::Source::Url(url)) => pb::media_item::Source::Url(url),
        Some(pb::expanded_media::Source::DataUri(uri)) => pb::media_item::Source::DataUri(uri),
        Some(pb::expanded_media::Source::RawBytes(data)) => pb::media_item::Source::RawBytes(data),
        None => {
            return Err(Status::invalid_argument(format!(
                "media[{index}].expanded.source is required"
            )));
        }
    });
    let part = raw_part_from_proto(index, item, None)?;
    Ok(RawMediaAtPlaceholder {
        part,
        offset,
        length,
        expected_mm_hash: expanded.mm_hash,
    })
>>>>>>> origin/main
}

/// Request-level preprocessing options; an absent struct means none.
pub(super) fn options_from_proto(
    processor_kwargs: Option<prost_types::Struct>,
    media_io: &MediaIo,
) -> MediaOptions {
    let processor_kwargs = match processor_kwargs.as_ref().map(proto_struct_to_json) {
        Some(serde_json::Value::Object(kwargs)) => kwargs,
        _ => serde_json::Map::new(),
    };
    MediaOptions {
        processor_kwargs,
        video_num_frames: media_io.num_frames,
    }
}

fn feature_from_proto(
    item: pb::MediaItem,
    allow_metadata_only: bool,
) -> Result<MmFeatureSpec, Status> {
    let modality = match item.modality() {
        pb::Modality::Image => MmModality::Image,
        pb::Modality::Video => MmModality::Video,
        pb::Modality::Audio => MmModality::Audio,
        pb::Modality::Unspecified => return Err(Status::invalid_argument("modality is required")),
    };
    let Some(pb::media_item::Source::Features(feature)) = item.source else {
        return Err(mixed_media_error());
    };
    let metadata = feature.metadata;
    let (data, identifier) = match feature.kwargs {
        Some(bytes) => (decode_inline_mm_kwargs(&bytes)?, feature.identifier),
        None => {
            let has_tensors = !feature.tensors.is_empty();
            if !allow_metadata_only && !has_tensors {
                return Err(Status::invalid_argument(
                    "metadata-only multimodal items require an EC or KV consumer engine",
                ));
            }
            let hash =
                feature.mm_hash.clone().filter(|hash| !hash.is_empty()).ok_or_else(|| {
                    Status::invalid_argument("metadata-only features require mm_hash")
                })?;
            let identifier = if feature.identifier.is_empty() {
                hash
            } else {
                feature.identifier
            };
            let mut kwargs = match metadata {
                Some(metadata) if !(has_tensors && metadata.fields.is_empty()) => {
                    kwargs_from_metadata(&metadata)?
                }
                _ if has_tensors => BTreeMap::new(),
                _ => {
                    return Err(Status::invalid_argument(
                        "features.kwargs is required; cache-only features are unsupported",
                    ));
                }
            };
            for (key, bytes) in &feature.tensors {
                let field = tensor_field(key, bytes).map_err(|error| {
                    Status::invalid_argument(format!("features.tensors.{key}: {error}"))
                })?;
                kwargs.insert(key.clone(), field);
            }
            (kwargs, identifier)
        }
    };
    let offset = usize::try_from(feature.offset)
        .map_err(|_| Status::invalid_argument("features.offset exceeds platform limits"))?;
    let length = usize::try_from(feature.length)
        .map_err(|_| Status::invalid_argument("features.length exceeds platform limits"))?;
    let is_embed = if feature.is_embed.is_empty() {
        None
    } else {
        Some(
            WireTensor::from_bool(vec![length], feature.is_embed)
                .map_err(Status::invalid_argument)?,
        )
    };
    let data = crate::mm_wire::decode_kwargs(&bytes).map_err(Status::invalid_argument)?;
    let mut feature = MmFeatureSpec {
        modality,
        data: Some(data),
<<<<<<< HEAD
        identifier,
=======
        identifier: feature.identifier,
>>>>>>> origin/main
        mm_hash: feature.mm_hash,
        mm_position: PlaceholderRange {
            offset,
            length,
            is_embed,
        },
        is_metadata_only: false,
    };
    // The wire has no metadata-only flag; the kwargs tell.
    feature.is_metadata_only = !feature.has_encoder_input();
    Ok(feature)
}

/// Turn HTTP-style placeholder metadata into the keep-on-CPU kwargs the engine
/// already accepts. Pixel tensors stay out of this path.
fn kwargs_from_metadata(metadata: &prost_types::Struct) -> Result<MmKwargsItem, Status> {
    if metadata.fields.is_empty() {
        return Err(Status::invalid_argument(
            "features.metadata must contain at least one field",
        ));
    }
    let mut kwargs = BTreeMap::new();
    for (key, value) in &metadata.fields {
        let mut numbers = Vec::new();
        flatten_metadata_numbers(value, &mut numbers)?;
        if numbers.is_empty() {
            return Err(Status::invalid_argument(format!(
                "features.metadata.{key} must contain numbers"
            )));
        }
        // Qwen mRoPE reads one feature as a 1-D `[t, h, w]`. A leading
        // batch axis (`[1, 3]`) makes `t, h, w = grid.tolist()` fail.
        // Several rows stay `[n, 3]` for a single item that owns n grids.
        let shape = if key.contains("grid_thw") && numbers.len() == 3 {
            vec![3]
        } else if key.contains("grid_thw") && numbers.len().is_multiple_of(3) {
            vec![numbers.len() / 3, 3]
        } else {
            vec![numbers.len()]
        };
        // Timestamps stay float even when every stamp is whole.
        let integral =
            !key.contains("timestamp") && numbers.iter().all(|number| number.fract() == 0.0);
        let data = if integral {
            let ints = numbers.into_iter().map(|number| number as i64).collect();
            MmKwargValue::Tensor(
                WireTensor::from_i64(shape, ints).map_err(Status::invalid_argument)?,
            )
        } else {
            MmKwargValue::Tensor(
                WireTensor::from_f32(
                    shape,
                    numbers.into_iter().map(|number| number as f32).collect(),
                )
                .map_err(Status::invalid_argument)?,
            )
        };
        kwargs.insert(
            key.clone(),
            MmFieldElem {
                data: Some(data),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
            },
        );
    }
    Ok(kwargs)
}

/// One `.npy` tensor as a kwarg: embeddings are flat over the item (one row
/// per placeholder token), grids follow the metadata shape rule.
fn tensor_field(key: &str, bytes: &[u8]) -> Result<MmFieldElem, String> {
    let (dtype, mut shape, data) = parse_npy(bytes)?;
    let field = if key.ends_with("_embeds") {
        let rows = *shape.first().ok_or("embeddings need at least one dimension")?;
        MmField::Flat(MmFlatField {
            slices: vec![MmSlice::Slice(SliceSpec {
                start: Some(0),
                stop: Some(isize::try_from(rows).map_err(|_| "too many rows")?),
                step: None,
            })],
            dim: 0,
            keep_on_cpu: false,
        })
    } else {
        if key.contains("grid_thw") && shape == [1, 3] {
            shape = vec![3];
        }
        MmField::Batched(MmBatchedField { keep_on_cpu: true })
    };
    Ok(MmFieldElem {
        data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
            dtype, shape, data,
        ))),
        field,
    })
}

/// Parse a C-order little-endian NumPy `.npy` buffer (format 1.0–3.0).
fn parse_npy(bytes: &[u8]) -> Result<(TensorDtype, Vec<usize>, Vec<u8>), String> {
    let rest = bytes
        .strip_prefix(b"\x93NUMPY")
        .ok_or("not a NumPy .npy buffer; torch.save payloads are unsupported on gRPC")?;
    let (header_len, rest) = match rest {
        [1, _, a, b, rest @ ..] => (usize::from(u16::from_le_bytes([*a, *b])), rest),
        [2 | 3, _, a, b, c, d, rest @ ..] => (u32::from_le_bytes([*a, *b, *c, *d]) as usize, rest),
        _ => return Err("unsupported .npy version".to_string()),
    };
    if rest.len() < header_len {
        return Err("truncated .npy header".to_string());
    }
    let (header, data) = rest.split_at(header_len);
    let header = std::str::from_utf8(header).map_err(|_| "non-UTF-8 .npy header")?;
    let value_of = |key: &str| {
        let start = header.find(&format!("'{key}'"))? + key.len() + 2;
        let tail = header[start..].trim_start().strip_prefix(':')?.trim_start();
        Some(tail)
    };
    let descr = value_of("descr")
        .and_then(|tail| tail.strip_prefix('\'')?.split('\'').next())
        .ok_or(".npy header has no descr")?;
    let dtype: NumpyDtype = descr.parse()?;
    if dtype.endianness == Endianness::Big {
        return Err("big-endian .npy data is unsupported".to_string());
    }
    if value_of("fortran_order").is_none_or(|tail| !tail.starts_with("False")) {
        return Err("only C-order .npy data is supported".to_string());
    }
    let shape = value_of("shape")
        .and_then(|tail| tail.strip_prefix('(')?.split(')').next())
        .ok_or(".npy header has no shape")?
        .split(',')
        .map(str::trim)
        .filter(|dim| !dim.is_empty())
        .map(|dim| dim.parse::<usize>().map_err(|_| format!("bad .npy dimension {dim:?}")))
        .collect::<Result<Vec<_>, _>>()?;
    let expected = shape
        .iter()
        .try_fold(dtype.scalar.element_size(), |size, dim| {
            size.checked_mul(*dim)
        })
        .ok_or(".npy shape overflows")?;
    if data.len() != expected {
        return Err(format!(
            ".npy holds {} data bytes, shape needs {expected}",
            data.len()
        ));
    }
    Ok((dtype.scalar, shape, data.to_vec()))
}

fn flatten_metadata_numbers(value: &prost_types::Value, out: &mut Vec<f64>) -> Result<(), Status> {
    match value.kind.as_ref() {
        Some(prost_types::value::Kind::NumberValue(number)) => {
            if !number.is_finite() {
                return Err(Status::invalid_argument(
                    "features.metadata numbers must be finite",
                ));
            }
            out.push(*number);
            Ok(())
        }
        Some(prost_types::value::Kind::ListValue(list)) => {
            for item in &list.values {
                flatten_metadata_numbers(item, out)?;
            }
            Ok(())
        }
        _ => Err(Status::invalid_argument(
            "features.metadata values must be numbers or arrays of numbers",
        )),
    }
}

/// Decode one inline item using the engine protocol's typed serde schema.
fn decode_inline_mm_kwargs(bytes: &[u8]) -> Result<MmKwargsItem, Status> {
    let mut decoder = rmp_serde::Deserializer::new(Cursor::new(bytes));
    decoder.set_max_depth(MAX_MSGPACK_DEPTH);
    let kwargs = MmKwargsItem::deserialize(&mut decoder).map_err(|error| {
        Status::invalid_argument(format!(
            "invalid multimodal kwargs MessagePack: {}",
            error.as_report()
        ))
    })?;
    if decoder.position() != bytes.len() as u64 {
        return Err(Status::invalid_argument(
            "kwargs contains trailing MessagePack data",
        ));
    }
    Ok(kwargs)
}

/// The `media_io_kwargs` options the Rust media loader applies; any other
/// modality or option is rejected rather than ignored.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MediaIoKwargs {
    #[serde(default)]
    video: VideoIoKwargs,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct VideoIoKwargs {
    /// Frames sampled per second.
    fps: Option<f64>,
    /// Frame budget; a negative value keeps every frame, as in vLLM.
    num_frames: Option<i64>,
}

/// The applied `media_io_kwargs`: `fps` goes on each raw video part,
/// `num_frames` bounds the loader.
#[derive(Debug, Default, PartialEq)]
pub(super) struct MediaIo {
    pub fps: Option<f64>,
    /// `0` keeps every frame.
    pub num_frames: Option<usize>,
}

pub(super) fn media_io(media_io_kwargs: Option<&prost_types::Struct>) -> Result<MediaIo, Status> {
    let Some(kwargs) = media_io_kwargs else {
        return Ok(MediaIo::default());
    };
    let kwargs = proto_struct_to_json(kwargs);
    // A derived struct also deserializes from a positional array, which would
    // read `{"video": [1]}` as fps 1.
    if kwargs.get("video").is_some_and(|video| !video.is_object()) {
        return Err(Status::invalid_argument(
            "invalid media_io_kwargs: video must be a map of options",
        ));
    }
    let kwargs = MediaIoKwargs::deserialize(kwargs).map_err(|error| {
        Status::invalid_argument(format!(
            "invalid media_io_kwargs: {}; only video.fps and video.num_frames are supported",
            error.as_report()
        ))
    })?;
    let fps = kwargs.video.fps;
    if let Some(fps) = fps
        && !(MIN_SAMPLE_FPS..=MAX_SAMPLE_FPS).contains(&fps)
    {
        return Err(Status::invalid_argument(format!(
            "invalid media_io_kwargs.video.fps: {fps} is outside [{MIN_SAMPLE_FPS}, {MAX_SAMPLE_FPS}]"
        )));
    }
    let num_frames = kwargs.video.num_frames.map(|frames| usize::try_from(frames).unwrap_or(0));
    Ok(MediaIo { fps, num_frames })
}

/// Convert one prepared feature into the preprocessed-media form accepted by
/// [`from_proto`].
pub(super) fn feature_to_proto(feature: MmFeatureSpec) -> Result<pb::MediaItem, Status> {
    let kwargs = match feature.data {
        Some(data) => Some(crate::mm_wire::encode_kwargs(&data).map_err(Status::internal)?),
        None => None,
    };
    let is_embed = match &feature.mm_position.is_embed {
        Some(mask) => crate::mm_wire::mask_to_bools(mask).map_err(Status::internal)?,
        None => Vec::new(),
    };
    Ok(pb::MediaItem {
        modality: match feature.modality {
            MmModality::Image => pb::Modality::Image,
            MmModality::Video => pb::Modality::Video,
            MmModality::Audio => pb::Modality::Audio,
        } as i32,
        source: Some(pb::media_item::Source::Features(
            pb::PreprocessedMediaFeatures {
                kwargs,
                identifier: feature.identifier,
                offset: feature.mm_position.offset as u64,
                length: feature.mm_position.length as u64,
                mm_hash: feature.mm_hash,
                is_embed,
                metadata: None,
                tensors: Default::default(),
            },
        )),
        ..Default::default()
    })
}

/// Reject inline kwargs totalling more than one gRPC request may carry.
pub(super) fn check_inline_kwargs_size(encoded_bytes: usize) -> Result<(), Status> {
    if encoded_bytes > MAX_INLINE_MM_BYTES {
        return Err(Status::resource_exhausted(format!(
            "inline multimodal payload exceeds {MAX_INLINE_MM_BYTES} bytes"
        )));
    }
    Ok(())
}

fn inline_feature_payload_bytes(feature: &pb::PreprocessedMediaFeatures) -> usize {
    let mut total = feature.kwargs.as_ref().map_or(0, Vec::len);
    for bytes in feature.tensors.values() {
        total = total.saturating_add(bytes.len());
    }
    if let Some(metadata) = &feature.metadata {
        total = total.saturating_add(metadata.encoded_len());
    }
    total
}

fn raw_bytes_option_error(index: usize, fields: &str, mime: &str) -> Status {
    Status::invalid_argument(format!(
        "media[{index}]: {fields} are not supported on raw_bytes; \
         base64-encode the bytes and send a data URI (data:{mime};base64,<base64>) or an http(s) URL"
    ))
}

fn mixed_media_error() -> Status {
    Status::invalid_argument(
<<<<<<< HEAD
        "raw media mixed with preprocessed media features must set marker_offset",
=======
        "unexpanded raw media cannot be mixed with preprocessed features or expanded media",
>>>>>>> origin/main
    )
}

fn raw_parts_from_proto(
    media: Vec<pb::MediaItem>,
    video_fps: Option<f64>,
) -> Result<Vec<MediaContentPart>, Status> {
    media
        .into_iter()
        .enumerate()
        .map(|(index, item)| raw_part_from_proto(index, item, video_fps))
        .collect()
<<<<<<< HEAD
}

/// `video_fps` is the request-level rate; an item's own `fps` wins.
fn raw_part_from_proto(
    index: usize,
    item: pb::MediaItem,
    video_fps: Option<f64>,
) -> Result<MediaContentPart, Status> {
    {
        let modality = item.modality();
        if modality == pb::Modality::Unspecified {
            return Err(Status::invalid_argument(format!(
                "media[{index}].modality is required"
            )));
        }
        let uuid = (!item.uuid.is_empty()).then_some(item.uuid);
        let mime_type = (!item.mime_type.is_empty()).then_some(item.mime_type);
        let detail = item
            .detail
            .as_deref()
            .map(|detail| {
                serde_json::from_value::<ImageDetail>(serde_json::Value::String(detail.to_owned()))
                    .map_err(|_| {
                        Status::invalid_argument(format!(
                            "media[{index}].detail must be auto, low or high"
                        ))
                    })
            })
            .transpose()?;
        let fps = item.fps.or(video_fps);
        let max_long_side_pixel = item.max_long_side_pixel;
        let source = item.source.ok_or_else(|| {
            Status::invalid_argument(format!("media[{index}].source is required"))
        })?;
        match &source {
            pb::media_item::Source::Url(url) => {
                validate_media_uri(index, "url", url, &["http", "https"])?;
            }
            pb::media_item::Source::DataUri(uri) => {
                validate_media_uri(index, "data_uri", uri, &["data"])?;
            }
            pb::media_item::Source::RawBytes(_) => {}
            pb::media_item::Source::Features(_) => return Err(mixed_media_error()),
        }
        let part = match (modality, source) {
            (
                pb::Modality::Image,
                pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
            ) => MediaContentPart::ImageUrl {
                url,
                detail,
                uuid,
                max_long_side_pixel,
            },
            (pb::Modality::Image, pb::media_item::Source::RawBytes(data)) => {
                if max_long_side_pixel.is_some() {
                    return Err(raw_bytes_option_error(
                        index,
                        "max_long_side_pixel",
                        "image/png",
                    ));
                }
                MediaContentPart::ImageData {
                    data,
                    mime_type,
                    uuid,
                    detail,
                }
            }
            (
                pb::Modality::Video,
                pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
            ) => MediaContentPart::VideoUrl {
                url,
                uuid,
                fps,
                max_long_side_pixel,
            },
            (pb::Modality::Video, pb::media_item::Source::RawBytes(data)) => {
                if fps.is_some() || max_long_side_pixel.is_some() {
                    return Err(raw_bytes_option_error(
                        index,
                        "fps and max_long_side_pixel",
                        "video/mp4",
                    ));
                }
                MediaContentPart::VideoData {
                    data,
                    mime_type,
                    uuid,
                }
            }
            (
                pb::Modality::Audio,
                pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
            ) => MediaContentPart::AudioUrl { url, uuid },
            (pb::Modality::Audio, pb::media_item::Source::RawBytes(data)) => {
                MediaContentPart::AudioData {
                    data,
                    mime_type,
                    uuid,
                }
            }
            (_, pb::media_item::Source::Features(_)) => return Err(mixed_media_error()),
            (pb::Modality::Unspecified, _) => unreachable!("modality validated above"),
        };
        Ok(part)
    }
=======
>>>>>>> origin/main
}

fn raw_part_from_proto(
    index: usize,
    item: pb::MediaItem,
    video_fps: Option<f64>,
) -> Result<MediaContentPart, Status> {
    let modality = item.modality();
    if modality == pb::Modality::Unspecified {
        return Err(Status::invalid_argument(format!(
            "media[{index}].modality is required"
        )));
    }
    let uuid = (!item.uuid.is_empty()).then_some(item.uuid);
    let mime_type = (!item.mime_type.is_empty()).then_some(item.mime_type);
    let source = item
        .source
        .ok_or_else(|| Status::invalid_argument(format!("media[{index}].source is required")))?;
    match &source {
        pb::media_item::Source::Url(url) => {
            validate_media_uri(index, "url", url, &["http", "https"])?;
        }
        pb::media_item::Source::DataUri(uri) => {
            validate_media_uri(index, "data_uri", uri, &["data"])?;
        }
        pb::media_item::Source::RawBytes(_) => {}
        pb::media_item::Source::Features(_) | pb::media_item::Source::Expanded(_) => {
            return Err(mixed_media_error());
        }
    }
    match (modality, source) {
        (
            pb::Modality::Image,
            pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
        ) => Ok(MediaContentPart::ImageUrl {
            url: url.into(),
            detail: None,
            uuid,
            max_long_side_pixel: None,
        }),
        (pb::Modality::Image, pb::media_item::Source::RawBytes(data)) => {
            Ok(MediaContentPart::ImageData {
                data,
                mime_type,
                uuid,
                detail: None,
            })
        }
        (
            pb::Modality::Video,
            pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
        ) => Ok(MediaContentPart::VideoUrl {
            url: url.into(),
            detail: None,
            uuid,
            fps: video_fps,
            max_long_side_pixel: None,
        }),
        (pb::Modality::Video, pb::media_item::Source::RawBytes(_)) if video_fps.is_some() => {
            Err(Status::invalid_argument(format!(
                "media[{index}]: media_io_kwargs.video.fps requires a url or data_uri source"
            )))
        }
        (pb::Modality::Video, pb::media_item::Source::RawBytes(data)) => {
            Ok(MediaContentPart::VideoData {
                data,
                mime_type,
                uuid,
            })
        }
        (
            pb::Modality::Audio,
            pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
        ) => Ok(MediaContentPart::AudioUrl {
            url: url.into(),
            uuid,
        }),
        (pb::Modality::Audio, pb::media_item::Source::RawBytes(data)) => {
            Ok(MediaContentPart::AudioData {
                data,
                mime_type,
                uuid,
            })
        }
        (_, pb::media_item::Source::Features(_) | pb::media_item::Source::Expanded(_)) => {
            Err(mixed_media_error())
        }
        (pb::Modality::Unspecified, _) => unreachable!("modality validated above"),
    }
}

/// Check that `value` is a URI with one of `allowed_schemes`.
///
/// A `data:` URI is checked by its header alone: its payload can run to
/// megabytes, and [`Url::parse`] would copy and percent-encode all of it only
/// to report the scheme.
pub(crate) fn validate_media_uri(
    index: usize,
    field: &str,
    value: &str,
    allowed_schemes: &[&str],
) -> Result<(), Status> {
    let data_uri = data_uri_body(value);
    let parsed;
    let scheme = match data_uri {
        Some(_) => "data",
        None => {
            parsed = Url::parse(value).map_err(|_| {
                Status::invalid_argument(format!("media[{index}].{field} is not a valid URI"))
            })?;
            parsed.scheme()
        }
    };
    if !allowed_schemes.contains(&scheme) {
        return Err(Status::invalid_argument(format!(
            "media[{index}].{field} must use the {} scheme",
            allowed_schemes.join(" or ")
        )));
    }
    // RFC 2397: `data:[<mediatype>][;base64],<data>`. The media loader reads
    // the payload after the first comma and refuses a URI without one.
    if data_uri.is_some_and(|body| !body.contains(',')) {
        return Err(Status::invalid_argument(format!(
            "media[{index}].{field} is not a valid data URI: missing ',' before the payload"
        )));
    }
    Ok(())
}

/// The text after the scheme of a `data:` URI (scheme matched without regard
/// to case, as [`Url::parse`] does), or `None` for any other input.
///
/// An authority form (`data://...`) is left to [`Url::parse`], whose host
/// check may refuse it; no data URI is written that way. [`Url::parse`] skips
/// ASCII tab, CR, and LF before and between the slashes, so this check does
/// too.
fn data_uri_body(value: &str) -> Option<&str> {
    value
        .get(..5)
        .filter(|scheme| scheme.eq_ignore_ascii_case("data:"))
        .map(|_| &value[5..])
        .filter(|body| !has_url_authority_prefix(body))
}

fn has_url_authority_prefix(body: &str) -> bool {
    let mut chars = body
        .as_bytes()
        .iter()
        .copied()
        .filter(|byte| !matches!(byte, b'\t' | b'\n' | b'\r'));
    chars.next() == Some(b'/') && chars.next() == Some(b'/')
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::BTreeMap;

    use super::super::convert::json_to_proto_struct;
    use super::*;
    use vllm_engine_core_client::protocol::multimodal::{
        MmBatchedField, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmSlice, SliceSpec,
    };

    fn preprocessed() -> pb::MediaItem {
        let kwargs = BTreeMap::from([(
            "x",
            MmFieldElem {
                data: Some(MmKwargValue::Int(1)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        )]);
        pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Features(
                pb::PreprocessedMediaFeatures {
                    kwargs: Some(rmp_serde::to_vec_named(&kwargs).unwrap()),
                    identifier: "image-id".to_owned(),
                    length: 1,
                    ..Default::default()
                },
            )),
            ..Default::default()
        }
    }

    #[test]
    fn mixed_media_needs_marker_offsets_in_both_orders() {
        let raw = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::RawBytes(vec![1])),
            ..Default::default()
        };
        for media in [
            vec![raw.clone(), preprocessed()],
            vec![preprocessed(), raw.clone()],
        ] {
            assert_eq!(
                from_proto(media, None, false).unwrap_err().code(),
                tonic::Code::InvalidArgument
            );
        }
        let placed = pb::MediaItem {
            marker_offset: Some(7),
            ..raw
        };
        let MultimodalInput::Mixed { raw, features } =
            from_proto(vec![preprocessed(), placed], None, false).unwrap()
        else {
            panic!("expected mixed input");
        };
        assert_eq!(raw.len(), 1);
        assert_eq!(raw[0].marker_offset, 7);
        assert_eq!(features.len(), 1);
    }

    fn npy(descr: &str, shape: &str, data: &[u8]) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend((header.len() as u16).to_le_bytes());
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn npy_tensors_become_flat_embeds_and_batched_grids() {
        let embeds = npy("<f4", "(2, 2)", &[0; 16]);
        let grid = npy(
            "<i8",
            "(1, 3)",
            &[
                1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0,
            ],
        );
        let mut item = preprocessed();
        let Some(pb::media_item::Source::Features(feature)) = &mut item.source else {
            unreachable!()
        };
        feature.kwargs = None;
        feature.mm_hash = Some("cached".into());
        feature.tensors = [
            ("image_embeds".to_owned(), embeds),
            ("image_grid_thw".to_owned(), grid),
        ]
        .into();
        let MultimodalInput::Preprocessed(features) = from_proto(vec![item], None, false).unwrap()
        else {
            panic!("expected features");
        };
        let data = features[0].data.as_ref().unwrap();
        assert!(matches!(&data["image_embeds"].field, MmField::Flat(flat)
            if flat.slices == [MmSlice::Slice(SliceSpec { start: Some(0), stop: Some(2), step: None })]));
        let Some(MmKwargValue::Tensor(grid)) = &data["image_grid_thw"].data else {
            panic!("grid tensor");
        };
        assert_eq!(grid.shape, [3]);
        assert!(parse_npy(&npy("<f4", "(3,)", &[0; 8])).is_err());
        assert!(parse_npy(&npy(">f4", "(2,)", &[0; 8])).is_err());
        assert!(parse_npy(b"PK\x03\x04torch").unwrap_err().contains("torch.save"));
    }

    #[test]
    fn request_options_convert_struct_values_to_json() {
        use prost_types::value::Kind;
        let number = |value| prost_types::Value {
            kind: Some(Kind::NumberValue(value)),
        };
        let processor = prost_types::Struct {
            fields: BTreeMap::from([
                ("min_pixels".to_owned(), number(1024.0)),
                ("scale".to_owned(), number(0.5)),
            ]),
        };
        let options = options_from_proto(Some(processor), &MediaIo::default());
        assert_eq!(
            options.processor_kwargs["min_pixels"],
            serde_json::json!(1024)
        );
        assert_eq!(options.processor_kwargs["scale"], serde_json::json!(0.5));
        assert_eq!(options.video_num_frames, None);
        assert!(options_from_proto(None, &MediaIo::default()).is_empty());
    }

    /// Parse `media_io_kwargs` as the handler does, then the media.
    fn parse(
        media: Vec<pb::MediaItem>,
        kwargs: Option<&prost_types::Struct>,
    ) -> Result<MultimodalInput, Status> {
        from_proto(media, media_io(kwargs)?.fps, false)
    }

    /// The check before data URIs skipped [`Url::parse`].
    fn validate_media_uri_by_full_parse(
        index: usize,
        field: &str,
        value: &str,
        allowed_schemes: &[&str],
    ) -> Result<(), Status> {
        let uri = Url::parse(value).map_err(|_| {
            Status::invalid_argument(format!("media[{index}].{field} is not a valid URI"))
        })?;
        if !allowed_schemes.contains(&uri.scheme()) {
            return Err(Status::invalid_argument(format!(
                "media[{index}].{field} must use the {} scheme",
                allowed_schemes.join(" or ")
            )));
        }
        Ok(())
    }

    const MEDIA_URI_CASES: &[(&str, &str)] = &[
        ("data_uri", "data:image/png;base64,iVBORw0KGgo="),
        ("data_uri", "DATA:image/png;base64,iVBORw0KGgo="),
        ("data_uri", "Data:image/png;BASE64,iVBORw0KGgo="),
        ("data_uri", "data:,"),
        ("data_uri", "data:image/png;charset=x;base64,AAAA"),
        ("data_uri", "data:image/png;name=a b.png;base64,AAAA"),
        ("data_uri", "data:image/png;base64,AA AA\t%zz\u{e9}"),
        ("data_uri", "data:/image/png;base64,AAAA"),
        ("data_uri", " data:image/png;base64,AAAA"),
        ("data_uri", "data://media.example/a.png"),
        ("data_uri", "data:\t//media.example/a.png"),
        ("data_uri", "data:/\n/media.example/a.png"),
        ("data_uri", "data:\r/\t/media.example/a.png"),
        ("data_uri", "data://a b,AAAA"),
        ("data_uri", "data:\t//a b,AAAA"),
        ("data_uri", "data:/\n/a b,AAAA"),
        ("data_uri", "data:"),
        ("data_uri", "data:image/png;base64"),
        ("data_uri", "DATA:image/png;base64AAAA"),
        ("data_uri", "dat:image/png;base64,AAAA"),
        ("data_uri", "datum:image/png;base64,AAAA"),
        ("data_uri", "https://media.example/a.png"),
        ("data_uri", "image/png;base64,AAAA"),
        ("data_uri", ""),
        ("url", "https://media.example/a.png"),
        ("url", "HTTP://media.example/a.png"),
        ("url", "http://[::1"),
        ("url", "https://media.example:99999/a.png"),
        ("url", "file:///tmp/a.png"),
        ("url", "data:image/png;base64,AAAA"),
        ("url", "data:image/png;base64"),
        ("url", "media.example/a.png"),
    ];

    fn check_media_uri(
        check: fn(usize, &str, &str, &[&str]) -> Result<(), Status>,
        field: &str,
        value: &str,
    ) -> Result<(), String> {
        let schemes: &[&str] = match field {
            "url" => &["http", "https"],
            _ => &["data"],
        };
        check(0, field, value, schemes).map_err(|error| {
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            error.message().to_owned()
        })
    }

    #[test]
    fn media_uri_checks_scheme_and_data_uri_header() {
        let results = MEDIA_URI_CASES
            .iter()
            .map(|&(field, value)| {
                let result = check_media_uri(validate_media_uri, field, value);
                format!(
                    "{field} {value:?}: {}\n",
                    result.err().as_deref().unwrap_or("ok")
                )
            })
            .collect::<String>();
        expect_test::expect![[r#"
            data_uri "data:image/png;base64,iVBORw0KGgo=": ok
            data_uri "DATA:image/png;base64,iVBORw0KGgo=": ok
            data_uri "Data:image/png;BASE64,iVBORw0KGgo=": ok
            data_uri "data:,": ok
            data_uri "data:image/png;charset=x;base64,AAAA": ok
            data_uri "data:image/png;name=a b.png;base64,AAAA": ok
            data_uri "data:image/png;base64,AA AA\t%zzé": ok
            data_uri "data:/image/png;base64,AAAA": ok
            data_uri " data:image/png;base64,AAAA": ok
            data_uri "data://media.example/a.png": ok
            data_uri "data:\t//media.example/a.png": ok
            data_uri "data:/\n/media.example/a.png": ok
            data_uri "data:\r/\t/media.example/a.png": ok
            data_uri "data://a b,AAAA": media[0].data_uri is not a valid URI
            data_uri "data:\t//a b,AAAA": media[0].data_uri is not a valid URI
            data_uri "data:/\n/a b,AAAA": media[0].data_uri is not a valid URI
            data_uri "data:": media[0].data_uri is not a valid data URI: missing ',' before the payload
            data_uri "data:image/png;base64": media[0].data_uri is not a valid data URI: missing ',' before the payload
            data_uri "DATA:image/png;base64AAAA": media[0].data_uri is not a valid data URI: missing ',' before the payload
            data_uri "dat:image/png;base64,AAAA": media[0].data_uri must use the data scheme
            data_uri "datum:image/png;base64,AAAA": media[0].data_uri must use the data scheme
            data_uri "https://media.example/a.png": media[0].data_uri must use the data scheme
            data_uri "image/png;base64,AAAA": media[0].data_uri is not a valid URI
            data_uri "": media[0].data_uri is not a valid URI
            url "https://media.example/a.png": ok
            url "HTTP://media.example/a.png": ok
            url "http://[::1": media[0].url is not a valid URI
            url "https://media.example:99999/a.png": media[0].url is not a valid URI
            url "file:///tmp/a.png": media[0].url must use the http or https scheme
            url "data:image/png;base64,AAAA": media[0].url must use the http or https scheme
            url "data:image/png;base64": media[0].url must use the http or https scheme
            url "media.example/a.png": media[0].url is not a valid URI
        "#]].assert_eq(&results);
    }

    /// Only a `data:` URI without the comma before its payload changes
    /// outcome; every other input keeps the full parse's result and message.
    #[test]
    fn media_uri_check_matches_full_parse_except_missing_data_comma() {
        let missing_data_comma = [
            "data:",
            "data:image/png;base64",
            "DATA:image/png;base64AAAA",
        ];
        for &(field, value) in MEDIA_URI_CASES {
            let header_check = check_media_uri(validate_media_uri, field, value);
            let full_parse = check_media_uri(validate_media_uri_by_full_parse, field, value);
            if field == "data_uri" && missing_data_comma.contains(&value) {
                assert_eq!(full_parse, Ok(()), "{value:?}");
                assert!(header_check.is_err(), "{value:?}");
            } else {
                assert_eq!(header_check, full_parse, "{value:?}");
            }
        }
    }

    #[test]
    fn large_data_uri_is_checked_without_reading_the_payload() {
        let uri = format!("data:image/png;base64,{}", "A".repeat(MAX_INLINE_MM_BYTES));
        validate_media_uri(0, "data_uri", &uri, &["data"]).unwrap();

        let media = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::DataUri(uri.clone())),
            ..Default::default()
        };
        let RawMedia::Unexpanded(parts) = from_proto(vec![media], None).unwrap().raw else {
            panic!("a raw data URI should be unexpanded");
        };
        assert_matches!(
            parts.as_slice(),
            [MediaContentPart::ImageUrl { url, .. }] if **url == uri
        );
    }

    fn video(source: pb::media_item::Source) -> pb::MediaItem {
        pb::MediaItem {
            modality: pb::Modality::Video as i32,
            source: Some(source),
            ..Default::default()
        }
    }

    #[test]
    fn media_io_kwargs_video_fps_sets_the_video_url_sampling_rate() {
        let url = video(pb::media_item::Source::Url(
            "https://example.com/clip.mp4".to_owned(),
        ));
        let kwargs = json_to_proto_struct(&serde_json::json!({"video": {"fps": 1}}));
<<<<<<< HEAD
        let MultimodalInput::Raw(parts) = parse(vec![url], kwargs.as_ref()).unwrap() else {
            unreachable!()
=======
        let RawMedia::Unexpanded(parts) = from_proto(vec![url], kwargs.as_ref()).unwrap().raw
        else {
            panic!("a raw video should be unexpanded");
>>>>>>> origin/main
        };
        expect_test::expect![[r#"
            [
                VideoUrl {
                    url: "https://example.com/clip.mp4",
                    detail: None,
                    uuid: None,
                    fps: Some(
                        1.0,
                    ),
                    max_long_side_pixel: None,
                },
            ]
        "#]]
        .assert_debug_eq(&parts);
    }

    #[test]
    fn media_io_kwargs_that_cannot_apply_are_rejected() {
        let url = video(pb::media_item::Source::Url(
            "https://example.com/clip.mp4".to_owned(),
        ));
        let cases = [
            (url.clone(), serde_json::json!({"video": {"frames": 8}})),
            (url.clone(), serde_json::json!({"image": {}})),
            (url.clone(), serde_json::json!({"video": {"fps": 30}})),
            (url.clone(), serde_json::json!({"video": {"fps": "1"}})),
            (url, serde_json::json!({"video": [1]})),
            (
                video(pb::media_item::Source::RawBytes(vec![1])),
                serde_json::json!({"video": {"fps": 1}}),
            ),
        ];
        let messages = cases
            .into_iter()
            .map(|(item, kwargs)| {
                let kwargs = json_to_proto_struct(&kwargs);
                let error = parse(vec![item], kwargs.as_ref()).unwrap_err();
                assert_eq!(error.code(), tonic::Code::InvalidArgument);
                error.message().to_owned()
            })
            .collect::<Vec<_>>();
        expect_test::expect![[r#"
            [
                "invalid media_io_kwargs: unknown field `frames`, expected `fps` or `num_frames`; only video.fps and video.num_frames are supported",
                "invalid media_io_kwargs: unknown field `image`, expected `video`; only video.fps and video.num_frames are supported",
                "invalid media_io_kwargs.video.fps: 30 is outside [0.2, 5]",
                "invalid media_io_kwargs: invalid type: string \"1\", expected f64; only video.fps and video.num_frames are supported",
                "invalid media_io_kwargs: video must be a map of options",
                "media[0]: fps and max_long_side_pixel are not supported on raw_bytes; base64-encode the bytes and send a data URI (data:video/mp4;base64,<base64>) or an http(s) URL",
            ]
        "#]].assert_debug_eq(&messages);
    }

    /// A payload of only `keep_on_cpu` fields, or none, is metadata-only;
    /// precomputed embeddings are an encoder input.
    #[test]
    fn features_without_gpu_fields_decode_as_metadata_only() {
        let feature = |fields: &[(&str, bool)]| {
            let kwargs: BTreeMap<_, _> = fields
                .iter()
                .map(|&(key, keep_on_cpu)| {
                    let elem = MmFieldElem {
                        data: Some(MmKwargValue::Int(1)),
                        field: MmField::Batched(MmBatchedField { keep_on_cpu }),
                    };
                    (key, elem)
                })
                .collect();
            let mut item = preprocessed();
            let Some(pb::media_item::Source::Features(feature)) = &mut item.source else {
                unreachable!()
            };
            feature.kwargs = Some(rmp_serde::to_vec_named(&kwargs).unwrap());
            feature_from_proto(item).unwrap().is_metadata_only
        };
        assert!(feature(&[]));
        assert!(feature(&[("image_grid_thw", true)]));
        assert!(!feature(&[
            ("image_grid_thw", true),
            ("pixel_values", false)
        ]));
        assert!(!feature(&[
            ("image_embeds", false),
            ("image_grid_thw", true)
        ]));
    }

    #[test]
    fn media_io_kwargs_frame_budget_item_fps_and_features() {
        let kwargs = |value| json_to_proto_struct(&value);
        assert_eq!(
            media_io(kwargs(serde_json::json!({"video": {"num_frames": -1, "fps": 2}})).as_ref())
                .unwrap(),
            MediaIo {
                fps: Some(2.0),
                num_frames: Some(0)
            }
        );
        let mut url = video(pb::media_item::Source::Url(
            "https://example.com/clip.mp4".to_owned(),
        ));
        url.fps = Some(4.0);
        let MultimodalInput::Raw(parts) = from_proto(vec![url], Some(1.0), false).unwrap() else {
            unreachable!()
        };
        assert!(matches!(
            parts[0],
            MediaContentPart::VideoUrl { fps: Some(4.0), .. }
        ));
        // An encoder already applied the options to features; they only reach raw media.
        assert!(from_proto(vec![preprocessed()], Some(1.0), false).is_ok());
    }

    #[test]
    fn protobuf_features_require_modality_inline_kwargs_and_a_matching_mask() {
        let mut missing_modality = preprocessed();
        missing_modality.modality = 99;
        let mut missing_kwargs = preprocessed();
        let Some(pb::media_item::Source::Features(feature)) = &mut missing_kwargs.source else {
            unreachable!()
        };
        feature.kwargs = None;
        let mut invalid_mask = preprocessed();
        let Some(pb::media_item::Source::Features(feature)) = &mut invalid_mask.source else {
            unreachable!()
        };
        feature.is_embed = vec![true, false];
        for media in [missing_modality, missing_kwargs, invalid_mask] {
            let error = from_proto(vec![media], None, false).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert!(error.message().starts_with("media[0]:"));
        }
    }

    #[test]
    fn protobuf_features_reject_reserved_model_argument() {
        let kwargs = BTreeMap::from([(
            "self",
            MmFieldElem {
                data: Some(MmKwargValue::Int(1)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        )]);
        let encoded = rmp_serde::to_vec_named(&kwargs).unwrap();
        for modality in [
            pb::Modality::Image,
            pb::Modality::Video,
            pb::Modality::Audio,
        ] {
            let mut item = preprocessed();
            item.modality = modality as i32;
            let Some(pb::media_item::Source::Features(feature)) = &mut item.source else {
                unreachable!()
            };
            feature.kwargs = Some(encoded.clone());

            let error = from_proto(vec![item], None).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert!(error.message().contains("reserved key 'self'"));
        }
    }

    #[test]
    fn aggregate_payload_limit_is_checked_before_decoding_items() {
        let mut item = preprocessed();
        let Some(pb::media_item::Source::Features(feature)) = &mut item.source else {
            unreachable!()
        };
        feature.kwargs = Some(vec![0; MAX_INLINE_MM_BYTES / 2 + 1]);
        let error = from_proto(vec![item.clone(), item.clone()], None, false).unwrap_err();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);

        let mut tensors = item;
        let Some(pb::media_item::Source::Features(feature)) = &mut tensors.source else {
            unreachable!()
        };
        feature.kwargs = None;
        feature.mm_hash = Some("hash-a".to_owned());
        feature.tensors.insert("embedding".to_owned(), vec![0; MAX_INLINE_MM_BYTES + 1]);
        let error = from_proto(vec![tensors], None, true).unwrap_err();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    }

    #[test]
    fn inline_payload_counts_tensor_bytes_and_serialized_metadata() {
        let metadata = prost_types::Struct {
            fields: std::iter::once((
                "image_grid_thw".to_owned(),
                prost_types::Value {
                    kind: Some(prost_types::value::Kind::NumberValue(1.0)),
                },
            ))
            .collect(),
        };
        let feature = pb::PreprocessedMediaFeatures {
            kwargs: Some(vec![0; 4]),
            tensors: [("pixel".to_owned(), vec![0; 8])].into(),
            metadata: Some(metadata.clone()),
            ..Default::default()
        };
        assert_eq!(
            inline_feature_payload_bytes(&feature),
            4 + 8 + metadata.encoded_len()
        );
    }

    #[test]
    fn raw_bytes_reject_fps_and_max_long_side_pixel() {
        let mut video_item = video(pb::media_item::Source::RawBytes(vec![1]));
        video_item.fps = Some(2.0);
        let image_item = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::RawBytes(vec![1])),
            max_long_side_pixel: Some(512),
            ..Default::default()
        };
        for item in [video_item, image_item] {
            let error = from_proto(vec![item], None, false).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert!(error.message().contains("data:"), "{}", error.message());
        }
        let plain = video(pb::media_item::Source::RawBytes(vec![1]));
        assert!(from_proto(vec![plain], None, false).is_ok());
    }

    #[test]
    fn kwargs_decoder_rejects_trailing_truncated_and_deeply_nested_input() {
        let kwargs = BTreeMap::from([(
            "pixels".to_owned(),
            MmFieldElem {
                data: Some(MmKwargValue::Int(1)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
            },
        )]);
        let valid = rmp_serde::to_vec_named(&kwargs).unwrap();
        assert_eq!(crate::mm_wire::decode_kwargs(&valid).unwrap(), kwargs);
        let mut trailing = valid.clone();
        trailing.push(0);
        let mut nested_kwargs = kwargs.clone();
        let mut value = MmKwargValue::Int(1);
        for _ in 0..64 {
            value = MmKwargValue::List(vec![value]);
        }
        nested_kwargs.get_mut("pixels").unwrap().data = Some(value);
        let nested = rmp_serde::to_vec_named(&nested_kwargs).unwrap();
        // A declared array length must not drive a proportional allocation.
        let huge_array = vec![
            0x81, 0xa1, b'x', 0x81, 0xa4, b'd', b'a', b't', b'a', 0xdd, 0xff, 0xff, 0xff, 0xff,
        ];
        for bytes in [&valid[..valid.len() - 1], &trailing, &nested, &huge_array] {
            crate::mm_wire::decode_kwargs(bytes).unwrap_err();
        }
    }

    #[test]
    fn kwargs_decode_python_encoder_tensor_and_factory_tuple() {
        // MsgpackEncoder(size_threshold=1 << 30), vLLM 6cbb3c154e:
        // pixel_values = tensor([1., 2.]), MultiModalFlatField(slices=[slice(0, 2)]).
        let bytes = b"\x81\xacpixel_values\x82\xa4data\x93\xa7float32\x91\x02\xd7\x03\
            \x00\x00\x80\x3f\x00\x00\x00\x40\
            \xa5field\x92\xa4flat\x83\xabkeep_on_cpu\xc2\
            \xa6slices\x91\x93\x00\x02\xc0\xa3dim\x00";
        let kwargs = crate::mm_wire::decode_kwargs(bytes).unwrap();
        let expected = MmFieldElem {
            data: Some(MmKwargValue::Tensor(
                WireTensor::from_f32(vec![2], vec![1., 2.]).unwrap(),
            )),
            field: MmField::Flat(MmFlatField {
                slices: vec![MmSlice::Slice(SliceSpec {
                    start: Some(0),
                    stop: Some(2),
                    step: None,
                })],
                dim: 0,
                keep_on_cpu: false,
            }),
        };
        assert_eq!(kwargs["pixel_values"], expected);
    }

<<<<<<< HEAD
    #[test]
    fn metadata_only_features_become_keep_on_cpu_kwargs() {
        let item = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Features(
                pb::PreprocessedMediaFeatures {
                    kwargs: None,
                    identifier: String::new(),
                    offset: 4,
                    length: 8,
                    mm_hash: Some("hash-a".to_owned()),
                    is_embed: Vec::new(),
                    metadata: Some(prost_types::Struct {
                        fields: std::iter::once((
                            "image_grid_thw".to_owned(),
                            prost_types::Value {
                                kind: Some(prost_types::value::Kind::ListValue(
                                    prost_types::ListValue {
                                        values: [1.0, 2.0, 2.0]
                                            .into_iter()
                                            .map(|number| prost_types::Value {
                                                kind: Some(prost_types::value::Kind::NumberValue(
                                                    number,
                                                )),
                                            })
                                            .collect(),
                                    },
                                )),
                            },
                        ))
                        .collect(),
                    }),
                    tensors: Default::default(),
                },
            )),
            ..Default::default()
        };
        let MultimodalInput::Preprocessed(features) =
            from_proto(vec![item.clone()], None, true).expect("metadata-only feature")
        else {
            panic!("expected preprocessed features");
        };
        assert_eq!(features[0].identifier, "hash-a");
        assert_eq!(features[0].mm_position.offset, 4);
        assert_eq!(features[0].mm_position.length, 8);
        let data = features[0].data.as_ref().unwrap();
        assert!(data.contains_key("image_grid_thw"));
        assert!(!data.contains_key("pixel_values"));
        let denied = from_proto(vec![item], None, false).unwrap_err();
        assert!(denied.message().contains("EC or KV consumer"));
    }

    fn numbers(values: &[f64]) -> prost_types::Value {
        prost_types::Value {
            kind: Some(prost_types::value::Kind::ListValue(
                prost_types::ListValue {
                    values: values
                        .iter()
                        .map(|number| prost_types::Value {
                            kind: Some(prost_types::value::Kind::NumberValue(*number)),
                        })
                        .collect(),
                },
            )),
=======
    fn expanded(offset: u64, length: u64) -> pb::ExpandedMedia {
        pb::ExpandedMedia {
            source: Some(pb::expanded_media::Source::RawBytes(vec![1, 2, 3])),
            offset,
            length,
            mm_hash: Some("content:deadbeef".to_owned()),
        }
    }

    fn expanded_image(expanded: pb::ExpandedMedia) -> pb::MediaItem {
        pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Expanded(expanded)),
            ..Default::default()
>>>>>>> origin/main
        }
    }

    #[test]
<<<<<<< HEAD
    fn video_metadata_keeps_one_grid_flat_and_timestamps_float() {
        let metadata = prost_types::Struct {
            fields: [
                ("video_grid_thw".to_owned(), numbers(&[2.0, 4.0, 4.0])),
                ("timestamps".to_owned(), numbers(&[0.0, 1.0])),
                (
                    "image_grid_thw".to_owned(),
                    numbers(&[1.0, 2.0, 2.0, 1.0, 4.0, 4.0]),
                ),
            ]
            .into_iter()
            .collect(),
        };
        let kwargs = kwargs_from_metadata(&metadata).unwrap();
        let tensor = |key: &str| match kwargs[key].data.as_ref() {
            Some(MmKwargValue::Tensor(tensor)) => tensor.clone(),
            other => panic!("{key}: {other:?}"),
        };
        assert_eq!(
            tensor("video_grid_thw"),
            WireTensor::from_i64(vec![3], vec![2, 4, 4]).unwrap()
        );
        assert_eq!(
            tensor("timestamps"),
            WireTensor::from_f32(vec![2], vec![0.0, 1.0]).unwrap()
        );
        assert_eq!(tensor("image_grid_thw").shape, vec![2, 3]);
    }

    #[test]
    fn raw_items_carry_per_item_processing_options() {
        let image = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Url("https://x/a.png".into())),
            detail: Some("low".into()),
            max_long_side_pixel: Some(512),
            ..Default::default()
        };
        let video = pb::MediaItem {
            modality: pb::Modality::Video as i32,
            source: Some(pb::media_item::Source::Url("https://x/v.mp4".into())),
            fps: Some(2.0),
            ..Default::default()
        };
        let parts = raw_parts_from_proto(vec![image.clone(), video], None).unwrap();
        assert!(matches!(
            &parts[0],
            MediaContentPart::ImageUrl {
                detail: Some(ImageDetail::Low),
                max_long_side_pixel: Some(512),
                ..
            }
        ));
        assert!(
            matches!(&parts[1], MediaContentPart::VideoUrl { fps: Some(fps), .. } if *fps == 2.0)
        );
        let bad = pb::MediaItem {
            detail: Some("ultra".into()),
            ..image
        };
        let error = raw_parts_from_proto(vec![bad], None).unwrap_err();
        assert!(error.message().contains("auto, low or high"));
=======
    fn expanded_media_can_mix_with_preprocessed_features() {
        let input = from_proto(vec![preprocessed(), expanded_image(expanded(5, 4))], None).unwrap();
        assert_eq!(input.preprocessed.len(), 1);
        let RawMedia::AtPlaceholders(items) = input.raw else {
            panic!("expanded media should keep its placeholder");
        };
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].offset, 5);
        assert_eq!(items[0].length, 4);
        assert_eq!(
            items[0].expected_mm_hash.as_deref(),
            Some("content:deadbeef")
        );
    }

    /// `ExpandedMedia.mm_hash` in `inference.proto` spells out the worker's image
    /// key. These digests were computed from that recipe alone, so a change to
    /// the worker's hasher fails here until the documented recipe follows it.
    #[test]
    fn image_key_follows_the_documented_mm_hash_recipe() {
        use llm_multimodal::TransparencyPolicy;
        let key =
            |policy| llm_multimodal::hasher::hash_image_with_transparency(b"vllm", None, policy);
        assert_eq!(
            key(TransparencyPolicy::KeepAlpha),
            "0cd2f1f13b564715b45c24415da313e551f747055003a4208dddad7d3b2169b1"
        );
        assert_eq!(
            key(TransparencyPolicy::CompositeOverWhite),
            "51a3440ce02116d7465d00955f5da5f5bf89385d8bbb7eb2c7890521d7ff701b"
        );
    }

    #[test]
    fn expanded_media_wire_invariants_are_enforced() {
        let unexpanded = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::RawBytes(vec![1])),
            ..Default::default()
        };
        let missing_source = expanded_image(pb::ExpandedMedia {
            source: None,
            ..expanded(0, 2)
        });
        let empty_hash = expanded_image(pb::ExpandedMedia {
            mm_hash: Some(String::new()),
            ..expanded(0, 2)
        });

        for media in [
            vec![unexpanded.clone(), expanded_image(expanded(2, 2))],
            vec![expanded_image(expanded(2, 2)), unexpanded],
            vec![missing_source],
            vec![empty_hash],
        ] {
            let error = from_proto(media, None).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument, "{error:?}");
        }

        let kwargs = json_to_proto_struct(&serde_json::json!({"video": {"fps": 1}}));
        let error = from_proto(vec![expanded_image(expanded(0, 2))], kwargs.as_ref()).unwrap_err();
        assert_eq!(error.code(), tonic::Code::InvalidArgument);
>>>>>>> origin/main
    }
}
