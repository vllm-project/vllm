// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Protobuf media adaptation into the shared multimodal preparation boundary.

use serde::Deserialize;
use thiserror_ext::AsReport as _;
use tonic::Status;
use url::Url;
use vllm_chat::MediaContentPart;
use vllm_chat::multimodal::{
    MAX_LONG_SIDE_PIXEL_FACTOR, MAX_SAMPLE_FPS, MAX_VIDEO_LONG_SIDE, MIN_SAMPLE_FPS,
    MIN_VIDEO_LONG_SIDE, MultimodalInput, RawMedia, RawMediaAtPlaceholder, VIDEO_LONG_SIDE_FACTOR,
};
use vllm_engine_core_client::protocol::multimodal::{MmFeatureSpec, MmModality, PlaceholderRange};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::convert::proto_struct_to_json;
use super::pb;

/// Maximum total serialized kwargs size accepted in one gRPC request.
const MAX_INLINE_MM_BYTES: usize = 16 * 1024 * 1024;

/// Adapt a request containing raw media, expanded media, preprocessed features,
/// or a mix of preprocessed features and expanded media.
///
/// Raw media whose prompt tokens are not expanded yet cannot be mixed with
/// either of the others, because expanding its markers would shift the prompt
/// positions they declare. Shared media preparation validates features, spans,
/// model support, item limits, and prompt bounds.
pub(super) fn from_proto(
    media: Vec<pb::MediaItem>,
    media_io_kwargs: Option<&prost_types::Struct>,
) -> Result<MultimodalInput, Status> {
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
                if item.max_long_side_pixel.is_some() {
                    return Err(Status::invalid_argument(format!(
                        "media[{index}].max_long_side_pixel cannot change preprocessed media features"
                    )));
                }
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
}

fn feature_from_proto(item: pb::MediaItem) -> Result<MmFeatureSpec, Status> {
    let modality = match item.modality() {
        pb::Modality::Image => MmModality::Image,
        pb::Modality::Video => MmModality::Video,
        pb::Modality::Audio => MmModality::Audio,
        pb::Modality::Unspecified => return Err(Status::invalid_argument("modality is required")),
    };
    let Some(pb::media_item::Source::Features(feature)) = item.source else {
        return Err(mixed_media_error());
    };
    let bytes = feature.kwargs.ok_or_else(|| {
        Status::invalid_argument("features.kwargs is required; cache-only features are unsupported")
    })?;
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
        identifier: feature.identifier,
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
}

fn video_fps(media_io_kwargs: Option<&prost_types::Struct>) -> Result<Option<f64>, Status> {
    let Some(kwargs) = media_io_kwargs else {
        return Ok(None);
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
            "invalid media_io_kwargs: {}; only video.fps is supported",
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
    Ok(fps)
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

fn mixed_media_error() -> Status {
    Status::invalid_argument(
        "unexpanded raw media cannot be mixed with preprocessed features or expanded media",
    )
}

/// Validate `MediaItem.max_long_side_pixel` against the chat tracker bounds.
///
/// Only URL and data-URI image or video items accept this field.
fn validate_max_long_side_pixel(
    index: usize,
    modality: pb::Modality,
    source: &pb::media_item::Source,
    value: Option<u32>,
) -> Result<Option<u32>, Status> {
    let Some(value) = value else {
        return Ok(None);
    };
    match (modality, source) {
        (
            pb::Modality::Image,
            pb::media_item::Source::Url(_) | pb::media_item::Source::DataUri(_),
        ) => {
            if value == 0 || !value.is_multiple_of(MAX_LONG_SIDE_PIXEL_FACTOR) {
                return Err(Status::invalid_argument(format!(
                    "media[{index}].max_long_side_pixel must be a positive multiple of {MAX_LONG_SIDE_PIXEL_FACTOR}, got {value}"
                )));
            }
            Ok(Some(value))
        }
        (
            pb::Modality::Video,
            pb::media_item::Source::Url(_) | pb::media_item::Source::DataUri(_),
        ) => {
            if !(MIN_VIDEO_LONG_SIDE..=MAX_VIDEO_LONG_SIDE).contains(&value)
                || !value.is_multiple_of(VIDEO_LONG_SIDE_FACTOR)
            {
                return Err(Status::invalid_argument(format!(
                    "media[{index}].max_long_side_pixel must be a multiple of {VIDEO_LONG_SIDE_FACTOR} in [{MIN_VIDEO_LONG_SIDE}, {MAX_VIDEO_LONG_SIDE}], got {value}"
                )));
            }
            Ok(Some(value))
        }
        (pb::Modality::Image | pb::Modality::Video, pb::media_item::Source::RawBytes(_)) => {
            Err(Status::invalid_argument(format!(
                "media[{index}].max_long_side_pixel requires a url or data_uri source"
            )))
        }
        (pb::Modality::Audio, _) => Err(Status::invalid_argument(format!(
            "media[{index}].max_long_side_pixel is valid only on image or video media"
        ))),
        (_, pb::media_item::Source::Features(_) | pb::media_item::Source::Expanded(_)) => {
            Err(mixed_media_error())
        }
        (pb::Modality::Unspecified, _) => unreachable!("modality validated above"),
    }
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
    let max_long_side_pixel =
        validate_max_long_side_pixel(index, modality, &source, item.max_long_side_pixel)?;
    match (modality, source) {
        (
            pb::Modality::Image,
            pb::media_item::Source::Url(url) | pb::media_item::Source::DataUri(url),
        ) => Ok(MediaContentPart::ImageUrl {
            url: url.into(),
            detail: None,
            uuid,
            max_long_side_pixel,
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
            max_long_side_pixel,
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
    fn mixed_media_is_rejected_in_both_orders() {
        let raw = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::RawBytes(vec![1])),
            ..Default::default()
        };
        for media in [vec![raw.clone(), preprocessed()], vec![preprocessed(), raw]] {
            assert_eq!(
                from_proto(media, None).unwrap_err().code(),
                tonic::Code::InvalidArgument
            );
        }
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
        let RawMedia::Unexpanded(parts) = from_proto(vec![url], kwargs.as_ref()).unwrap().raw
        else {
            panic!("a raw video should be unexpanded");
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
    fn max_long_side_pixel_is_applied_to_url_and_data_uri_image_and_video() {
        let image_url = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::Url(
                "https://example.com/photo.png".to_owned(),
            )),
            max_long_side_pixel: Some(280),
            ..Default::default()
        };
        let image_data_uri = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::DataUri(
                "data:image/png;base64,AAAA".to_owned(),
            )),
            max_long_side_pixel: Some(56),
            ..Default::default()
        };
        let video_url = pb::MediaItem {
            max_long_side_pixel: Some(280),
            ..video(pb::media_item::Source::Url(
                "https://example.com/clip.mp4".to_owned(),
            ))
        };
        let video_data_uri = pb::MediaItem {
            max_long_side_pixel: Some(3584),
            ..video(pb::media_item::Source::DataUri(
                "data:video/mp4;base64,AAAA".to_owned(),
            ))
        };
        let RawMedia::Unexpanded(parts) = from_proto(
            vec![image_url, image_data_uri, video_url, video_data_uri],
            None,
        )
        .unwrap()
        .raw
        else {
            panic!("raw URL and data-URI media should be unexpanded");
        };
        assert_matches!(
            parts.as_slice(),
            [
                MediaContentPart::ImageUrl {
                    max_long_side_pixel: Some(280),
                    ..
                },
                MediaContentPart::ImageUrl {
                    max_long_side_pixel: Some(56),
                    ..
                },
                MediaContentPart::VideoUrl {
                    max_long_side_pixel: Some(280),
                    ..
                },
                MediaContentPart::VideoUrl {
                    max_long_side_pixel: Some(3584),
                    ..
                },
            ]
        );
    }

    #[test]
    fn max_long_side_pixel_rejects_invalid_bounds() {
        for bad in [0, 29] {
            let image = pb::MediaItem {
                modality: pb::Modality::Image as i32,
                source: Some(pb::media_item::Source::Url(
                    "https://example.com/photo.png".to_owned(),
                )),
                max_long_side_pixel: Some(bad),
                ..Default::default()
            };
            let error = from_proto(vec![image], None).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert_eq!(
                error.message(),
                format!(
                    "media[0].max_long_side_pixel must be a positive multiple of 28, got {bad}"
                )
            );
        }
        for bad in [28, 151, 28_000] {
            let item = pb::MediaItem {
                max_long_side_pixel: Some(bad),
                ..video(pb::media_item::Source::Url(
                    "https://example.com/clip.mp4".to_owned(),
                ))
            };
            let error = from_proto(vec![item], None).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert_eq!(
                error.message(),
                format!(
                    "media[0].max_long_side_pixel must be a multiple of 28 in [150, 3584], got {bad}"
                )
            );
        }
    }

    #[test]
    fn max_long_side_pixel_is_rejected_when_it_cannot_apply() {
        let image_raw = pb::MediaItem {
            modality: pb::Modality::Image as i32,
            source: Some(pb::media_item::Source::RawBytes(vec![1])),
            max_long_side_pixel: Some(280),
            ..Default::default()
        };
        let video_raw = pb::MediaItem {
            max_long_side_pixel: Some(280),
            ..video(pb::media_item::Source::RawBytes(vec![1]))
        };
        let audio_url = pb::MediaItem {
            modality: pb::Modality::Audio as i32,
            source: Some(pb::media_item::Source::Url(
                "https://example.com/clip.wav".to_owned(),
            )),
            max_long_side_pixel: Some(280),
            ..Default::default()
        };
        let mut features = preprocessed();
        features.max_long_side_pixel = Some(280);

        for (item, expected) in [
            (
                image_raw,
                "media[0].max_long_side_pixel requires a url or data_uri source",
            ),
            (
                video_raw,
                "media[0].max_long_side_pixel requires a url or data_uri source",
            ),
            (
                audio_url,
                "media[0].max_long_side_pixel is valid only on image or video media",
            ),
            (
                features,
                "media[0].max_long_side_pixel cannot change preprocessed media features",
            ),
        ] {
            let error = from_proto(vec![item], None).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert_eq!(error.message(), expected);
        }
    }

    #[test]
    fn media_io_kwargs_that_cannot_apply_are_rejected() {
        let url = video(pb::media_item::Source::Url(
            "https://example.com/clip.mp4".to_owned(),
        ));
        let cases = [
            (url.clone(), serde_json::json!({"video": {"num_frames": 8}})),
            (url.clone(), serde_json::json!({"image": {}})),
            (url.clone(), serde_json::json!({"video": {"fps": 30}})),
            (url.clone(), serde_json::json!({"video": {"fps": "1"}})),
            (url, serde_json::json!({"video": [1]})),
            (
                video(pb::media_item::Source::RawBytes(vec![1])),
                serde_json::json!({"video": {"fps": 1}}),
            ),
            (preprocessed(), serde_json::json!({"video": {"fps": 1}})),
        ];
        let messages = cases
            .into_iter()
            .map(|(item, kwargs)| {
                let kwargs = json_to_proto_struct(&kwargs);
                let error = from_proto(vec![item], kwargs.as_ref()).unwrap_err();
                assert_eq!(error.code(), tonic::Code::InvalidArgument);
                error.message().to_owned()
            })
            .collect::<Vec<_>>();
        expect_test::expect![[r#"
            [
                "invalid media_io_kwargs: unknown field `num_frames`, expected `fps`; only video.fps is supported",
                "invalid media_io_kwargs: unknown field `image`, expected `video`; only video.fps is supported",
                "invalid media_io_kwargs.video.fps: 30 is outside [0.2, 5]",
                "invalid media_io_kwargs: invalid type: string \"1\", expected f64; only video.fps is supported",
                "invalid media_io_kwargs: video must be a map of options",
                "media[0]: media_io_kwargs.video.fps requires a url or data_uri source",
                "media_io_kwargs cannot change preprocessed media features",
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
            let error = from_proto(vec![media], None).unwrap_err();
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
        let error = from_proto(vec![item.clone(), item], None).unwrap_err();
        assert_eq!(error.code(), tonic::Code::ResourceExhausted);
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
        }
    }

    #[test]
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
    }
}
