// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! A request's media items: where each item's bytes come from, its cache key,
//! and the fetch of the bytes a cache miss needs.
//!
//! All parts are planned before any fetch starts, so warm UUID hits skip the
//! fetch and a missing UUID-only reference fails before any network I/O.

use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use dynamo_multimodal::MmError;
use dynamo_multimodal::fetch::{FetchPolicy, MediaFetcher};
use indexmap::IndexMap;
use itertools::Itertools as _;
use sha2::{Digest as _, Sha256};
use tokio::io::AsyncReadExt as _;

use super::{MediaAccess, MediaContentPart, MmModality};
use crate::error::{Error, Result, bail_mm_uuid_reference, bail_multimodal};

/// The frame rates a request may sample a video at.
pub const SAMPLE_FPS: RangeInclusive<f64> = 0.2..=5.0;

/// The largest encoded media item a request may carry.
const MAX_MEDIA_BYTES: u64 = 256 << 20;

/// Where an item's encoded bytes come from.
pub(super) enum Source {
    /// An `http(s)` URL.
    Url(String),
    /// A `data:` URL.
    Data(String),
    /// A `file:` URL's path.
    File(PathBuf),
    Base64(Arc<String>),
    Bytes(Vec<u8>),
}

/// One planned media item, in request order.
pub(super) struct MediaItem {
    pub modality: MmModality,
    /// `uuid:<uuid>` or `content:<sha256 of the bytes>`.
    pub key: String,
    pub bytes: Option<Vec<u8>>,
    /// The frame rate the request samples a video at.
    pub fps: Option<f64>,
    /// The frames the request samples from a video.
    pub num_frames: Option<u64>,
    /// The source of a warm UUID reference, fetched only on a cache miss.
    deferred: Option<Source>,
    modality_index: usize,
}

/// Fetches media sources under the frontend's `MediaAccess`.
pub(super) struct Fetcher {
    /// Fetches images and audio.
    pub http: MediaFetcher,
    /// Fetches video, with a longer timeout.
    video_http: MediaFetcher,
    /// The canonical `--allowed-local-media-path`.
    allowed_local_media_path: Option<PathBuf>,
    /// The lowercased `--allowed-media-domains`, `None` for any public host.
    allowed_domains: Option<HashSet<String>>,
}

impl Fetcher {
    pub fn new(access: &MediaAccess) -> Result<Self> {
        let allowed_local_media_path = match &access.allowed_local_media_path {
            Some(path) => match path.canonicalize() {
                Ok(canonical) if canonical.is_dir() => Some(canonical),
                _ => bail_multimodal!(
                    "--allowed-local-media-path {} is not an existing directory",
                    path.display()
                ),
            },
            None => None,
        };
        let domains = (access.allowed_domains.iter().flatten())
            .map(|domain| domain.trim().to_ascii_lowercase())
            .filter(|domain| !domain.is_empty())
            .collect::<HashSet<_>>();
        let mut policy = FetchPolicy::default();
        policy.user_agent = format!("vLLM/{}", vllm_build_info::VERSION);
        // Any public host may be named directly; hosts the operator listed may
        // be private or loopback, as in Python.
        policy.allow_direct_ip = true;
        policy.allow_direct_port = true;
        policy.allow_private_ips = !domains.is_empty();
        let allowed_domains = (!domains.is_empty()).then_some(domains);
        policy.allowed_media_domains = allowed_domains.clone();
        policy.max_bytes = MAX_MEDIA_BYTES;
        policy.max_data_url_bytes = max_base64_len(MAX_MEDIA_BYTES);
        let http = |timeout| {
            let mut policy = policy.clone();
            policy.timeout = Some(Duration::from_secs(timeout));
            MediaFetcher::new(policy)
        };
        Ok(Self {
            http: http(10)?,
            video_http: http(30)?,
            allowed_local_media_path,
            allowed_domains,
        })
    }

    /// Plan `parts` and fetch every source a cache miss needs, concurrently.
    pub async fn fetch_all(
        &self,
        parts: Vec<MediaContentPart>,
        is_cached: impl Fn(&str) -> bool,
    ) -> Result<Vec<MediaItem>> {
        let mut counts = [0usize; 3];
        let mut missing = IndexMap::<MmModality, Vec<usize>>::new();
        let mut planned = Vec::with_capacity(parts.len());
        for part in parts {
            let (fps, num_frames) = match &part {
                MediaContentPart::VideoUrl {
                    fps, num_frames, ..
                } => (*fps, *num_frames),
                _ => (None, None),
            };
            if let Some(fps) = fps.filter(|fps| !SAMPLE_FPS.contains(fps)) {
                let (min, max) = SAMPLE_FPS.into_inner();
                let message = format!("fps must be between {min} and {max}, got {fps}");
                return Err(MmError::invalid_input(message).into());
            }
            let Some((modality, source, uuid)) = part_source(part)? else {
                continue;
            };
            let counter = &mut counts[modality as usize];
            let modality_index = *counter;
            *counter += 1;
            let has_content = match &source {
                Source::Url(url) | Source::Data(url) => !url.is_empty(),
                Source::Base64(data) => !data.is_empty(),
                Source::Bytes(bytes) => !bytes.is_empty(),
                Source::File(_) => true,
            };
            // Frames sampled at a request's rate are not the media alone.
            let key = uuid.map(|uuid| scoped(format!("uuid:{uuid}"), fps, num_frames));
            let warm = key.as_deref().is_some_and(&is_cached);
            if key.is_some() && !warm && !has_content {
                missing.entry(modality).or_default().push(modality_index);
                continue;
            }
            planned.push(async move {
                let (key, bytes, deferred) = match key {
                    Some(key) if warm => (key, None, has_content.then_some(source)),
                    key => {
                        let bytes = self.fetch(modality, source).await?;
                        let key = key.unwrap_or_else(|| {
                            scoped(
                                format!("content:{}", content_hash(modality, &bytes)),
                                fps,
                                num_frames,
                            )
                        });
                        (key, Some(bytes), None)
                    }
                };
                Ok(MediaItem {
                    modality,
                    key,
                    bytes,
                    fps,
                    num_frames,
                    deferred,
                    modality_index,
                })
            });
        }
        if !missing.is_empty() {
            let missing = (missing.iter())
                .map(|(modality, indices)| {
                    format!(
                        "{} at index {}",
                        modality.as_str(),
                        indices.iter().join(", ")
                    )
                })
                .join("; ");
            bail_mm_uuid_reference!("Cache miss for {missing} but data is not provided.");
        }
        futures::future::try_join_all(planned).await
    }

    /// The item's bytes, fetching a warm reference's source on a cache miss.
    pub async fn bytes(&self, item: &mut MediaItem) -> Result<Vec<u8>> {
        if let Some(bytes) = item.bytes.take() {
            return Ok(bytes);
        }
        match item.deferred.take() {
            Some(source) => self.fetch(item.modality, source).await,
            None => bail_mm_uuid_reference!(
                "Cache miss for {} at index {} but data is not provided.",
                item.modality.as_str(),
                item.modality_index
            ),
        }
    }

    /// A URL or path the request may not name is refused as its own error; one
    /// that fails once fetched or read is a fetch error, as in Python.
    async fn fetch(&self, modality: MmModality, source: Source) -> Result<Vec<u8>> {
        let http = match modality {
            MmModality::Video => &self.video_http,
            MmModality::Image | MmModality::Audio => &self.http,
        };
        match source {
            Source::Url(url) => {
                self.check_url(&url)?;
                http.fetch(url).await.map_err(Error::MediaFetch)
            }
            Source::Data(url) => {
                let bytes = http.fetch(url).await.map_err(|error| match error {
                    MmError::LimitExceeded { .. } => Error::MediaFetch(error),
                    error => error.into(),
                })?;
                check_size(bytes.len(), MAX_MEDIA_BYTES).map(|()| bytes)
            }
            Source::File(path) => self.read_local(&path).await,
            Source::Base64(data) => decode_base64(&data, MAX_MEDIA_BYTES),
            Source::Bytes(bytes) => check_size(bytes.len(), MAX_MEDIA_BYTES).map(|()| bytes),
        }
    }

    /// Refuse a URL the request may not name. A listed host must match
    /// exactly, as in Python; dynamo-multimodal's own check ignores a trailing
    /// dot.
    pub(super) fn check_url(&self, url: &str) -> Result<()> {
        let Ok(parsed) = url::Url::parse(url) else {
            return Ok(());
        };
        if let Some(domains) = &self.allowed_domains
            && let Some(host) = parsed.host_str()
            && !domains.contains(host)
        {
            return Err(MmError::invalid_input(format!(
                "Host '{host}' is not in the allowed_media_domains list"
            ))
            .into());
        }
        Ok(self.http.check_url(url)?)
    }

    /// Read a `file:` URL's path, which must lie under
    /// `--allowed-local-media-path`, as in Python.
    async fn read_local(&self, path: &Path) -> Result<Vec<u8>> {
        let Some(allowed) = &self.allowed_local_media_path else {
            return Err(MmError::invalid_input(
                "Cannot load local files without `--allowed-local-media-path`.",
            )
            .into());
        };
        let outside = || {
            MmError::invalid_input(format!(
                "The file path {} must be a subpath of `--allowed-local-media-path {}`.",
                path.display(),
                allowed.display()
            ))
        };
        let unreadable = |error: std::io::Error| {
            Error::MediaFetch(MmError::invalid_input_with_source(
                "cannot read media file",
                error,
            ))
        };
        let canonical = tokio::fs::canonicalize(path).await.map_err(unreadable)?;
        if !canonical.starts_with(allowed) {
            return Err(outside().into());
        }
        let file = tokio::fs::File::open(&canonical).await.map_err(unreadable)?;
        let mut bytes = Vec::new();
        (file.take(MAX_MEDIA_BYTES + 1).read_to_end(&mut bytes).await).map_err(unreadable)?;
        if bytes.len() as u64 > MAX_MEDIA_BYTES {
            return Err(Error::MediaFetch(MmError::limit_exceeded(format!(
                "media file is larger than {MAX_MEDIA_BYTES} bytes"
            ))));
        }
        Ok(bytes)
    }
}

/// Refuse an item of `len` bytes over `max_bytes`, as a fetch over it is
/// refused.
fn check_size(len: usize, max_bytes: u64) -> Result<()> {
    if len as u64 > max_bytes {
        return Err(too_large(max_bytes));
    }
    Ok(())
}

fn too_large(max_bytes: u64) -> Error {
    Error::MediaFetch(MmError::limit_exceeded(format!(
        "media is larger than {max_bytes} bytes"
    )))
}

/// The longest base64 text of at most `max_bytes` bytes.
fn max_base64_len(max_bytes: u64) -> usize {
    (max_bytes.div_ceil(3) * 4) as usize
}

/// Decode base64 media of at most `max_bytes` bytes. Longer text is refused
/// before the decoder allocates, whatever its padding.
fn decode_base64(data: &str, max_bytes: u64) -> Result<Vec<u8>> {
    let data = data.trim();
    if data.len() > max_base64_len(max_bytes) {
        return Err(too_large(max_bytes));
    }
    let decoded = base64::engine::general_purpose::STANDARD.decode(data.as_bytes());
    let decoded = decoded
        .map_err(|error| MmError::invalid_input_with_source("invalid base64 media", error))?;
    check_size(decoded.len(), max_bytes).map(|()| decoded)
}

/// The modality, source and client UUID of a media part, or `None` for text.
fn part_source(part: MediaContentPart) -> Result<Option<(MmModality, Source, Option<String>)>> {
    use MediaContentPart::*;
    Ok(Some(match part {
        Text { .. } => return Ok(None),
        ImageEmbeds { .. } => return Err(Error::UnsupportedMultimodalContent("image_embeds")),
        ImageUrl {
            max_long_side_pixel: Some(_),
            ..
        }
        | ImageBase64 {
            max_long_side_pixel: Some(_),
            ..
        }
        | VideoUrl {
            max_long_side_pixel: Some(_),
            ..
        } => return Err(Error::UnsupportedMultimodalContent("max_long_side_pixel")),
        ImageUrl { url, uuid, .. } => (MmModality::Image, url_source(&url)?, uuid),
        ImageBase64 { data, uuid, .. } => (MmModality::Image, Source::Base64(data), uuid),
        ImageData { data, uuid, .. } => (MmModality::Image, Source::Bytes(data), uuid),
        AudioUrl { url, uuid } => (MmModality::Audio, url_source(&url)?, uuid),
        AudioBase64 { data, uuid, .. } => (MmModality::Audio, Source::Base64(data), uuid),
        AudioData { data, uuid, .. } => (MmModality::Audio, Source::Bytes(data), uuid),
        VideoUrl { url, uuid, .. } => (MmModality::Video, url_source(&url)?, uuid),
        VideoData { data, uuid, .. } => (MmModality::Video, Source::Bytes(data), uuid),
    }))
}

/// The source a URL part names: a `file:` URL is a local path. A `file:` URL
/// with a host other than `localhost` names no local path and is refused as
/// one outside the allowed directory.
fn url_source(url: &str) -> Result<Source> {
    // Python's urlsplit and dynamo-multimodal drop leading C0 controls and spaces.
    let trimmed = url.trim_start_matches(|c: char| c <= ' ');
    let scheme =
        |name: &str| trimmed.get(..name.len()).is_some_and(|s| s.eq_ignore_ascii_case(name));
    if scheme("data:") {
        return Ok(Source::Data(url.to_owned()));
    }
    if !scheme("file:") {
        return Ok(Source::Url(url.to_owned()));
    }
    let path = url::Url::parse(url).ok().and_then(|url| url.to_file_path().ok());
    path.map(Source::File).ok_or_else(|| {
        MmError::invalid_input(format!("local media path is not allowed: {url}")).into()
    })
}

/// `key` scoped by the rate and frame count a request samples a video at.
fn scoped(mut key: String, fps: Option<f64>, num_frames: Option<u64>) -> String {
    if let Some(fps) = fps {
        key = format!("{key}@fps={fps}");
    }
    if let Some(num_frames) = num_frames {
        key = format!("{key}@num_frames={num_frames}");
    }
    key
}

/// The cache identity of encoded media bytes decoded as `modality`.
fn content_hash(modality: MmModality, bytes: &[u8]) -> String {
    let digest = Sha256::new().chain_update(modality.as_str()).chain_update(bytes).finalize();
    format!("{digest:x}")
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use thiserror_ext::AsReport as _;

    use super::*;

    /// Base64 text longer than the base64 of the cap is refused before
    /// decoding, even when a run of padding would leave the decoded bytes under
    /// it. Text within that length is refused once decoded over the cap.
    #[test]
    fn base64_media_over_the_cap_is_refused() {
        let outcomes = [
            ("AAAAAAAAA===", 6),
            ("AAAAAA==", 4),
            ("AAAAAAA=", 4),
            ("AAAAAAAA", 4),
            (" AAAAAA==\n", 4),
            ("AAAAAA=!", 4),
        ]
        .map(|(data, max_bytes)| match decode_base64(data, max_bytes) {
            Ok(bytes) => format!("{data}: {} bytes", bytes.len()),
            Err(error) => format!("{data}: {:?} {}", error.kind(), error.to_report_string()),
        });
        expect![[r#"
            [
                "AAAAAAAAA===: Unprocessable failed to fetch media: media is larger than 6 bytes",
                "AAAAAA==: 4 bytes",
                "AAAAAAA=: Unprocessable failed to fetch media: media is larger than 4 bytes",
                "AAAAAAAA: Unprocessable failed to fetch media: media is larger than 4 bytes",
                " AAAAAA==\n: 4 bytes",
                "AAAAAA=!: InvalidRequest { param: None } invalid base64 media: Invalid symbol 61, offset 6.",
            ]
        "#]]
        .assert_debug_eq(&outcomes);
    }

    #[test]
    fn leading_spaces_select_the_scheme_and_stay_in_the_url() {
        assert!(matches!(url_source(" \tdata:,x"), Ok(Source::Data(url)) if url == " \tdata:,x"));
        assert!(matches!(url_source(" "), Ok(Source::Url(url)) if url == " "));
    }
}
