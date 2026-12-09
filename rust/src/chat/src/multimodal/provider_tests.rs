// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::FutureExt as _;
use futures::future::BoxFuture;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmKwargValue, PlaceholderRange,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::providers::*;
use super::*;

/// A provider for a model no SMG lane knows, steered by its options.
struct CustomFactory {
    calls: Arc<AtomicUsize>,
}

struct CustomProvider {
    metadata: ProviderMetadata,
    calls: Arc<AtomicUsize>,
    options: serde_json::Value,
}

impl CustomProvider {
    fn option(&self, name: &str) -> bool {
        self.options[name] == true
    }
}

impl MultimodalProviderFactory for CustomFactory {
    fn load(
        &self,
        ctx: ProviderLoadContext<'_>,
    ) -> Result<Option<Arc<dyn MultimodalProcessorProvider>>> {
        assert_eq!(ctx.model_type, Some("unregistered_family"));
        if ctx.options["decline"] == true {
            return Ok(None);
        }
        Ok(Some(Arc::new(CustomProvider {
            metadata: ProviderMetadata {
                capabilities: HashMap::from([(MmModality::Image, Some(1))]),
                placeholders: HashMap::from([(MmModality::Image, "<custom>".into())]),
            },
            calls: Arc::clone(&self.calls),
            options: ctx.options.clone(),
        })))
    }
}

impl MultimodalProcessorProvider for CustomProvider {
    fn metadata(&self) -> &ProviderMetadata {
        &self.metadata
    }

    fn media_boundary(&self) -> MediaBoundary {
        if self.option("sources") {
            MediaBoundary::Source
        } else {
            MediaBoundary::Decoded
        }
    }

    fn media_policy(&self) -> MediaLoadingPolicy {
        MediaLoadingPolicy {
            image_transparency: if self.option("keep_alpha") {
                TransparencyPolicy::KeepAlpha
            } else {
                TransparencyPolicy::CompositeOverWhite
            },
            ..Default::default()
        }
    }

    fn prepare<'a>(
        &'a self,
        request: ProviderRequest<'a>,
    ) -> BoxFuture<'a, Result<ProviderOutput>> {
        async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(request.prompt_token_ids, [10]);
            match &request.media {
                // Decoded pixels under the shared loader's identity.
                ProviderMedia::Decoded(media) => {
                    let [item] = media.as_slice() else {
                        panic!("expected one decoded item")
                    };
                    assert_eq!((item.identifier, item.item_index), ("uuid:custom-id", 0));
                    let DecodedMedia::Image(image) = &item.data else {
                        panic!("expected decoded image")
                    };
                    assert_eq!((image.width(), image.height()), (1, 1));
                    assert_eq!(image.color().has_alpha(), self.option("keep_alpha"));
                }
                // The request's URL, untouched: nothing fetched or decoded.
                ProviderMedia::Sources(media) => {
                    let [item] = media.as_slice() else {
                        panic!("expected one source")
                    };
                    assert_eq!((item.modality, item.item_index), (MmModality::Image, 0));
                    assert_eq!(item.uuid.as_deref(), Some("custom-id"));
                    let MediaSource::Url(url) = &item.source else {
                        panic!("expected URL source")
                    };
                    assert!(url.starts_with("data:image/png;base64,"));
                }
            }
            let features = if self.option("drop_features") {
                vec![]
            } else {
                vec![MmFeatureSpec {
                    data: Some(BTreeMap::from([(
                        "custom_pixels".into(),
                        MmFieldElem {
                            data: Some(MmKwargValue::Tensor(
                                WireTensor::from_f32(vec![2], vec![1., 2.]).unwrap(),
                            )),
                            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                        },
                    )])),
                    modality: MmModality::Image,
                    identifier: "uuid:custom-id".into(),
                    mm_hash: None,
                    mm_position: PlaceholderRange {
                        offset: if self.option("bad_range") { 99 } else { 1 },
                        length: 2,
                        is_embed: None,
                    },
                    is_metadata_only: false,
                }]
            };
            Ok(ProviderOutput {
                prompt_token_ids: vec![10, 11, 12],
                features,
            })
        }
        .boxed()
    }
}

const PIXEL_PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

fn image() -> MediaContentPart {
    MediaContentPart::ImageUrl {
        url: Arc::new(PIXEL_PNG.to_owned()),
        detail: None,
        uuid: Some("custom-id".into()),
        max_long_side_pixel: None,
    }
}

fn load(name: &str, options: serde_json::Value) -> Result<(MultimodalModelInfo, Arc<AtomicUsize>)> {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut registry = MultimodalRegistry::default();
    registry.register_provider(
        "custom",
        Arc::new(CustomFactory {
            calls: Arc::clone(&calls),
        }),
    );
    let info = MultimodalModelInfo::from_paths(
        "custom-model".into(),
        Some("unregistered_family".into()),
        MultimodalConfigFiles::default(),
        Arc::new(TestTokenizer::new()),
        HashMap::new(),
        &HashMap::new(),
        &MediaAccess::default(),
        &registry,
        &ProviderSelection {
            name: name.into(),
            options,
        },
    )?
    .expect("a selected provider always yields model info");
    Ok((info, calls))
}

fn custom(options: serde_json::Value) -> (MultimodalModelInfo, Arc<AtomicUsize>) {
    load("custom", options).unwrap()
}

async fn prepare(
    info: &MultimodalModelInfo,
    parts: Vec<MediaContentPart>,
    ids: &mut Vec<u32>,
) -> Result<MmFeatures> {
    info.prepare_multimodal(parts, ids, ModelDtype::Float32, Some(100), None).await
}

#[tokio::test]
async fn provider_replaces_the_smg_lanes_for_an_unregistered_model() {
    let (info, calls) = custom(serde_json::Value::Null);
    assert_eq!(info.placeholder_token(Modality::Image), Some("<custom>"));
    let mut ids = vec![10];
    let features = prepare(&info, vec![image()], &mut ids).await.unwrap();
    assert_eq!(ids, [10, 11, 12]);
    assert_eq!(features[0].identifier, "uuid:custom-id");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn invalid_or_missing_provider_output_leaves_the_prompt_unchanged() {
    for options in [
        serde_json::json!({"bad_range": true}),
        serde_json::json!({"drop_features": true}),
    ] {
        let (info, calls) = custom(options);
        let mut ids = vec![10];
        assert!(prepare(&info, vec![image()], &mut ids).await.is_err());
        assert_eq!(
            (ids.as_slice(), calls.load(Ordering::Relaxed)),
            (&[10][..], 1)
        );
    }
}

#[test]
fn selection_errors_fail_startup_without_fallback() {
    let error = |name, options| load(name, options).err().unwrap().to_string();
    assert!(error("missing", serde_json::Value::Null).contains("available: custom, smg"));
    assert!(error("custom", serde_json::json!({"decline": true})).contains("cannot serve"));
    assert!(error("smg", serde_json::json!({})).contains("takes no options"));
}

#[test]
#[should_panic(expected = "built-in")]
fn smg_cannot_be_registered() {
    MultimodalRegistry::default().register_provider(
        ProviderSelection::SMG,
        Arc::new(CustomFactory {
            calls: Default::default(),
        }),
    );
}

#[tokio::test]
async fn limits_and_unserved_modalities_reject_before_provider_work() {
    let (info, calls) = custom(serde_json::Value::Null);
    let mut ids = vec![10];
    // The provider declares one image per prompt.
    assert!(matches!(
        prepare(&info, vec![image(), image()], &mut ids).await,
        Err(Error::MmLimitExceeded { limit: 1, .. })
    ));
    let video = MediaContentPart::VideoUrl {
        url: Arc::new("https://example.com/a.mp4".into()),
        detail: None,
        uuid: None,
        fps: None,
        max_long_side_pixel: None,
    };
    assert!(prepare(&info, vec![video], &mut ids).await.is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn shared_loader_applies_the_provider_alpha_policy() {
    let (info, calls) = custom(serde_json::json!({"keep_alpha": true}));
    prepare(&info, vec![image()], &mut vec![10]).await.unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn broken_image_rejects_before_the_provider_and_a_valid_request_recovers() {
    let (info, calls) = custom(serde_json::Value::Null);
    let mut bytes = std::io::Cursor::new(Vec::new());
    ::image::DynamicImage::new_rgb8(1, 1)
        .write_to(&mut bytes, ::image::ImageFormat::Png)
        .unwrap();
    let mut data = bytes.into_inner();
    data.truncate(40); // Valid PNG header, truncated compressed pixel data.
    let broken = MediaContentPart::ImageData {
        data,
        mime_type: Some("image/png".into()),
        uuid: Some("custom-id".into()),
        detail: None,
    };
    let mut ids = vec![10];
    assert!(prepare(&info, vec![broken], &mut ids).await.is_err());
    assert_eq!(
        (ids.as_slice(), calls.load(Ordering::Relaxed)),
        (&[10][..], 0)
    );
    prepare(&info, vec![image()], &mut ids).await.unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn source_boundary_skips_shared_fetch_and_decode() {
    // The provider asserts it got the data: URL itself, not decoded pixels.
    let (info, calls) = custom(serde_json::json!({"sources": true}));
    let mut ids = vec![10];
    prepare(&info, vec![image()], &mut ids).await.unwrap();
    assert_eq!(
        (ids.as_slice(), calls.load(Ordering::Relaxed)),
        (&[10, 11, 12][..], 1)
    );
}

#[test]
fn sources_keep_request_order_and_scope_video_uuid_by_fps() {
    let parts = vec![
        MediaContentPart::Text { text: "x".into() },
        MediaContentPart::VideoUrl {
            url: Arc::new("https://example.com/a.mp4".into()),
            detail: None,
            uuid: Some("v".into()),
            fps: Some(2.),
            max_long_side_pixel: Some(448),
        },
        MediaContentPart::ImageData {
            data: vec![1, 2],
            mime_type: None,
            uuid: None,
            detail: None,
        },
        MediaContentPart::VideoData {
            data: vec![3],
            mime_type: Some("video/mp4".into()),
            uuid: None,
        },
    ];
    let items = super::media_sources(parts).unwrap();
    let summary: Vec<_> = items
        .iter()
        .map(|item| {
            (
                item.modality,
                item.item_index,
                item.uuid.as_deref(),
                item.fps,
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            (MmModality::Video, 0, Some("v@fps=2"), Some(2.)),
            (MmModality::Image, 0, None, None),
            (MmModality::Video, 1, None, None),
        ]
    );
    assert_eq!(items[0].max_long_side_pixel, Some(448));
    assert!(matches!(&items[1].source, MediaSource::Bytes { data, .. } if data == &[1, 2]));
    let embeds = MediaContentPart::ImageEmbeds {
        payload: serde_json::Value::Null,
        uuid: None,
    };
    assert!(super::media_sources(vec![embeds]).is_err());
}
