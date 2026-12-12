// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;

use crate::multimodal::MediaAccess;

#[test]
fn dynamo_is_a_builtin_provider() {
    let registry = super::super::models::test_helpers::builtin();
    assert!(registry.provider_names().contains(&"dynamo"));
}

fn policy(access: MediaAccess) -> MediaFetchPolicy {
    MediaFetchPolicy::new(&access)
}

fn exported(modality: &str, index: usize) -> VllmPreparedItem {
    use std::collections::BTreeMap;
    use vllm_engine_core_client::protocol::multimodal::{
        MmBatchedField, MmField, MmFieldElem, MmKwargValue,
    };
    let kwargs: MmKwargsItem = BTreeMap::from([(
        "fixture".into(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(
                WireTensor::from_f32(vec![1, 2], vec![1., 2.]).unwrap(),
            )),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
        },
    )]);
    VllmPreparedItem {
        modality: modality.into(),
        item_index: index,
        offset: 1,
        length: 2,
        is_embed: Some(vec![true, false]),
        kwargs_msgpack: rmp_serde::to_vec(&kwargs).unwrap(),
    }
}

#[test]
fn output_packaging_preserves_modality_and_source_identity_when_reordered() {
    // Wire-contract fixtures, not claims of audio/video processing support.
    let items = vec![
        exported("audio", 0),
        exported("image", 1),
        exported("video", 0),
        exported("image", 0),
    ];
    let identities = [("image", 0), ("video", 0), ("image", 1), ("audio", 0)]
        .into_iter()
        .map(|(m, i)| ((engine_modality(m).unwrap(), i), format!("uuid:{m}-{i}")))
        .collect();
    let result = build_features(items, identities).unwrap();
    assert_eq!(
        result.iter().map(|f| f.identifier.as_str()).collect::<Vec<_>>(),
        [
            "uuid:audio-0",
            "uuid:image-1",
            "uuid:video-0",
            "uuid:image-0"
        ]
    );
    assert_eq!(
        result.iter().map(|f| f.modality).collect::<Vec<_>>(),
        [
            MmModality::Audio,
            MmModality::Image,
            MmModality::Video,
            MmModality::Image
        ]
    );
    assert_eq!(result[0].mm_position.offset, 1);
    assert!(result[0].mm_position.is_embed.is_some());
    let data = result[0].data.as_ref().unwrap();
    assert!(
        matches!(&data["fixture"].field, vllm_engine_core_client::protocol::multimodal::MmField::Batched(f) if f.keep_on_cpu)
    );
}

#[test]
fn missing_duplicate_and_unknown_source_associations_fail() {
    let identities = || HashMap::from([((MmModality::Image, 0), "uuid:first".into())]);
    assert!(build_features(vec![exported("image", 1)], identities()).is_err());
    assert!(
        build_features(
            vec![exported("image", 0), exported("image", 0)],
            identities()
        )
        .is_err()
    );
    assert!(build_features(vec![], identities()).is_err());
    assert!(build_features(vec![exported("vision_chunk", 0)], identities()).is_err());
}

fn source(modality: MmModality, data: Vec<u8>) -> MediaSourceItem {
    MediaSourceItem {
        modality,
        item_index: 0,
        uuid: None,
        source: MediaSource::Bytes {
            data,
            mime_type: None,
        },
        fps: None,
        max_long_side_pixel: None,
    }
}

#[test]
fn transparent_image_decodes_over_white_like_vllm() {
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(
        image::RgbaImage::from_raw(1, 1, vec![200, 200, 200, 128]).unwrap(),
    )
    .write_to(&mut png, image::ImageFormat::Png)
    .unwrap();
    let item = source(MmModality::Image, png.into_inner());
    let bytes = match &item.source {
        MediaSource::Bytes { data, .. } => data.clone(),
        MediaSource::Url(_) => unreachable!(),
    };
    let OwnedMedia::Image {
        width,
        height,
        pixels,
    } = OwnedMedia::decode(&item, bytes).unwrap()
    else {
        panic!("expected image")
    };
    assert_eq!((width, height, pixels), (1, 1, vec![227; 3]));
    assert!(OwnedMedia::decode(&item, vec![0, 1, 2]).is_err());
}

#[test]
fn downmix_averages_each_frame_and_keeps_mono() {
    assert_eq!(downmix(vec![1., 0., 0.5, 0.5], 2), [0.5, 0.5]);
    assert_eq!(downmix(vec![0.25], 1), [0.25]);
}

#[test]
fn content_identity_is_scoped_by_fps() {
    let mut item = source(MmModality::Video, vec![]);
    assert_eq!(scoped("content:1".into(), &item), "content:1");
    item.fps = Some(2.);
    assert_eq!(scoped("content:1".into(), &item), "content:1@fps=2");
}

#[test]
fn fetch_policy_refuses_local_media_and_options_vllm_cannot_serve() {
    let local = policy(MediaAccess {
        allowed_local_media_path: Some("/data".into()),
        ..Default::default()
    });
    assert!(fetchers(&local).is_err());
    assert!(fetchers(&policy(MediaAccess::default())).is_ok());
}

#[test]
fn crate_request_faults_are_client_errors_and_internal_faults_are_not() {
    use crate::error::ErrorKind;
    let is_client = |error: Error| matches!(error.kind(), ErrorKind::InvalidRequest { .. });
    assert!(is_client(classify(
        "image decode",
        MmError::invalid_input("bad")
    )));
    assert!(is_client(classify(
        "video fetch",
        MmError::limit_exceeded("big")
    )));
    assert!(!is_client(classify(
        "audio fetch",
        MmError::internal("timed out")
    )));
    let item = source(MmModality::Image, vec![]);
    let Err(error) = OwnedMedia::decode(&item, b"not an image".to_vec()) else {
        panic!("garbage decoded")
    };
    assert!(is_client(error));
}

#[test]
fn fetch_policy_follows_vllm_rules_not_the_crate_defaults() {
    let fetcher = |access: MediaAccess| {
        MediaFetcher::new(fetch_policy(&policy(access), MmModality::Image)).unwrap()
    };
    let public = fetcher(MediaAccess::default());
    // Public IP literals and explicit ports pass, as in vLLM's shared loader.
    assert!(public.check_url("http://8.8.8.8/a.png").is_ok());
    assert!(public.check_url("https://example.com:8443/a.png").is_ok());
    assert!(public.check_url("http://10.0.0.1/a.png").is_err());
    assert!(public.check_url("file:///etc/passwd").is_err());
    // A listed host may be private, as in Python.
    let listed = fetcher(MediaAccess {
        allowed_domains: Some(vec![" Example.COM ".into(), "10.0.0.1".into(), "".into()]),
        ..Default::default()
    });
    assert!(listed.check_url("https://example.com/a.png").is_ok());
    assert!(listed.check_url("http://10.0.0.1:8080/a.png").is_ok());
    assert!(listed.check_url("https://other.com/a.png").is_err());
    let video = fetch_policy(&policy(MediaAccess::default()), MmModality::Video);
    let image = fetch_policy(&policy(MediaAccess::default()), MmModality::Image);
    assert!(video.timeout > image.timeout);
    assert_eq!(
        (image.max_bytes, video.max_bytes),
        (
            policy(MediaAccess::default()).max_input_bytes(MmModality::Image),
            policy(MediaAccess::default()).max_input_bytes(MmModality::Video)
        )
    );
}
