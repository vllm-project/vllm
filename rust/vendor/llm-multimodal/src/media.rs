use std::{
    collections::HashSet,
    io::Write,
    path::{Path, PathBuf},
    process::{Output, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use bytes::{Bytes, BytesMut};
use image::{
    codecs::{jpeg::JpegDecoder, webp::WebPDecoder},
    ImageDecoder as _,
};
#[cfg(feature = "opencv-video")]
use opencv::{
    core::{Mat, Vector},
    prelude::*,
    videoio,
};
use reqwest::{header::LOCATION, redirect, Client, StatusCode};
use tokio::{fs, io::AsyncReadExt, process::Command, task, time};
use tracing::info;
use url::Url;

use crate::{
    audio::decode_audio_mono_f32,
    fetch_policy::{MediaHostPolicy, MediaHostResolver},
    types::TransparencyPolicy,
    video_seek::{FrameTable, SeekPlan, SeekSegment},
    vision::{orientation::oriented, transforms::resize_catmull_rom_rgb},
};

const DEFAULT_VIDEO_PROCESS_TIMEOUT: Duration = Duration::from_secs(30);
/// Redirects one media URL may lead through before the fetch is refused:
/// reqwest's own default count, followed here hop by hop under the policy.
const MAX_REDIRECTS: usize = 10;
const DEFAULT_IMAGE_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_VIDEO_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_VIDEO_MAX_DECODED_BYTES: usize = 1024 * 1024 * 1024;
/// Pixels one video decode may run through (the source frames it decodes,
/// each of the clip's width and height), by default: a decode past this is
/// refused before any decoder starts (`SMG_VIDEO_MAX_DECODE_PIXELS`). Decode
/// work follows pixels, not frames, so the one cap is ten hours of 1280x720
/// at 30 fps, forty hours of 640x360, four and a half hours of 1920x1080 and
/// an hour of 3840x2160: well past what the default process budget fits on
/// a well-provisioned decoder (about 80 s of decode on sixteen threads at
/// the measured rate), so that only a decode the budget could not have
/// fitted anyway is refused outright; the budget bounds the rest.
const DEFAULT_VIDEO_MAX_DECODE_PIXELS: u64 = 1_000_000_000_000;
/// A clip is decoded by seeking to its picks only when it is at least this
/// long, in frames, and holds at least [`SEEK_PLAN_MIN_FRAMES_PER_PICK`]
/// frames per distinct pick: looking into a plan reads the stream's packet
/// listing, which a short clip or a dense sampling does not repay. A plan
/// pays off only where a pick has about a keyframe interval plus two runs'
/// overhead of frames to itself, so a denser sampling is not looked into.
const SEEK_PLAN_MIN_FRAMES: usize = 1024;
const SEEK_PLAN_MIN_FRAMES_PER_PICK: usize = 128;
const DEFAULT_AUDIO_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const _: () = assert!(DEFAULT_VIDEO_MAX_INPUT_BYTES < DEFAULT_VIDEO_MAX_DECODED_BYTES);
static VIDEO_DECODE_BACKEND: OnceLock<Option<String>> = OnceLock::new();
static LOG_VIDEO_DECODE_TIMING: OnceLock<bool> = OnceLock::new();
static VIDEO_PROCESS_TIMEOUT: OnceLock<Duration> = OnceLock::new();
static IMAGE_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_DECODED_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_DECODE_PIXELS: OnceLock<u64> = OnceLock::new();
static AUDIO_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static FFMPEG_PASSTHROUGH_FLAG: OnceLock<[&'static str; 2]> = OnceLock::new();
static ACTIVE_VIDEO_DECODES: AtomicUsize = AtomicUsize::new(0);
static AVAILABLE_DECODE_CPUS: OnceLock<usize> = OnceLock::new();
const MAX_DECODER_THREADS: usize = 8;
const DECODE_BURST_COALESCE: Duration = Duration::from_millis(5);
const LOW_CONCURRENCY_LIMIT: usize = 8;
const LOW_CONCURRENCY_CPU_MULTIPLIER: usize = 2;
const HIGH_CONCURRENCY_CPU_BUDGET_NUMERATOR: usize = 6;
const HIGH_CONCURRENCY_CPU_BUDGET_DENOMINATOR: usize = 7;

use super::{
    error::MediaConnectorError,
    types::{
        AudioClip, AudioSource, DecodedRgbFrame, DecodedRgbVideo, ImageDetail, ImageFrame,
        ImageSource, VideoClip, VideoSamplingInfo, VideoSource,
    },
};

/// Budget for one image or audio fetch by URL, from connecting to the last
/// byte of the body.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(10);
/// Budget for one video fetch by URL, from connecting to the last byte of
/// the body. A clip is many times the size of an image, and the serving
/// engine's own loader gives a video several times what it gives an image
/// (30 s against 5 s): under an image-sized budget a clip the engine's own
/// server answers times out here.
pub const DEFAULT_VIDEO_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub struct MediaConnectorConfig {
    /// Host names media may be fetched from, every redirect hop included;
    /// `None` is any host the address policy passes.
    pub allowed_domains: Option<Vec<String>>,
    /// Whether media may be fetched from a host that names or resolves to a
    /// loopback, link-local, private or otherwise non-public address. Off,
    /// such a URL is refused before anything is connected: a gateway that
    /// fetches on a client's behalf must not be made to reach what only it
    /// can reach. On, for a deployment whose media origin is internal, a
    /// host is admitted by its name alone (the allow-list still holds) and
    /// resolved by the HTTP client as before, through an egress proxy where
    /// there is one.
    pub allow_private_hosts: bool,
    pub allowed_local_media_path: Option<PathBuf>,
    /// Budget for one image or audio fetch by URL, connect to last byte;
    /// zero leaves only the HTTP client's own timeout.
    pub fetch_timeout: Duration,
    /// Budget for one video fetch by URL, connect to last byte; zero leaves
    /// only the HTTP client's own timeout.
    pub video_fetch_timeout: Duration,
}

impl Default for MediaConnectorConfig {
    fn default() -> Self {
        Self {
            allowed_domains: None,
            allow_private_hosts: false,
            allowed_local_media_path: None,
            fetch_timeout: DEFAULT_FETCH_TIMEOUT,
            video_fetch_timeout: DEFAULT_VIDEO_FETCH_TIMEOUT,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageFetchConfig {
    pub detail: ImageDetail,
    /// MiniMax-M3 extension: cap the decoded image's long side.
    pub max_long_side_pixel: Option<u32>,
    /// The policy the frame decodes an alpha channel under; part of the
    /// frame's hash like the cap, since it changes the decoded pixels.
    pub transparency: TransparencyPolicy,
}

impl Default for ImageFetchConfig {
    fn default() -> Self {
        Self {
            detail: ImageDetail::Auto,
            max_long_side_pixel: None,
            transparency: TransparencyPolicy::KeepAlpha,
        }
    }
}

/// Where the sampled frames sit within a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FrameSampling {
    /// Spread evenly from the first frame to the last.
    #[default]
    Even,
    /// One frame per sampling interval from the start, plus the last frame.
    Interval,
    /// `trunc(duration x rate)` frames, at least `min_frames`, at most
    /// `max_frames` and never more than the clip has, each the nearest frame
    /// of `linspace(0, n - 1, count)` (ties to even, as numpy rounds): the
    /// rule of the Qwen3-VL family's reference video processor, whose prompt
    /// stamps every temporal group with the times of the frames it picked.
    EvenRounded,
    /// Every frame of a clip with at most `max_frames`; a longer clip gives
    /// `max_frames` spread evenly from the first frame to the last
    /// (`numpy.linspace(0, n - 1, max_frames)` truncated to integers), the
    /// way vLLM's default video loader samples. The rate is not a factor.
    UpTo { max_frames: usize },
    /// [`Self::UpTo`], then, when that kept every frame of the clip, the
    /// GLM-5-Next reference video processor's own `sample_frames` at the
    /// configured rate over those frames, at most `rate_max_frames` of them
    /// (`glm5_next_frame_indices`): vLLM hands that processor the loader's
    /// frames and lets it resample exactly when the loader took them all
    /// (`do_sample_frames`), and keeps a longer clip's loader picks as they
    /// are.
    UpToThenRate {
        max_frames: usize,
        rate_max_frames: usize,
    },
    /// `trunc(duration x rate)` frames, at most `max_frames`, by a walk over
    /// the clip that takes one frame each time the stream's clock reaches the
    /// next instant `1 / (temporal_patch_size x rate)` seconds on, up to the
    /// clip's whole seconds, re-spread by `numpy.linspace(0, n - 1, count)`
    /// truncated to integers where the walk took too many (the usual case) or
    /// by `linspace(first, last, count)` where too few; a clip with fewer
    /// frames than the count takes `floor(i x n / count)`; each distinct pick
    /// once, in order (`rate_walk_frame_indices`). The rule of the GLM-5
    /// family's own video loader, which samples a clip before its processor
    /// sees it; the processor pads an odd count by repeating the last frame.
    RateWalk {
        max_frames: usize,
        temporal_patch_size: usize,
    },
    /// `trunc(duration x rate)` frames, at most `max_frames` and never more
    /// than the clip has, aligned down to a multiple of `frame_factor` (and
    /// never below it unless the clip is shorter), at the positions of
    /// `torch.linspace(0, n - 1, count)` in float32 truncated to integers:
    /// the rule of the Muse Spark family's reference video processor, whose
    /// prompt stamps every temporal group of `frame_factor` frames with the
    /// time of the group's first frame.
    TemporalGroups {
        frame_factor: usize,
        max_frames: usize,
    },
}

impl FrameSampling {
    /// This sampling under the engine's own video frame budget (vLLM's
    /// `--media-io-kwargs` `video.num_frames`, else its loader's default): a
    /// spec that samples the way the engine's loader does takes the budget in
    /// place of its own constant, so a clip costs what it costs on the
    /// engine's own server; `0` is every frame, as vLLM reads a non-positive
    /// count. The rate-based samplers are not the loader's and keep their
    /// rule, and the rate walk's loader reads no frame budget; `None` leaves
    /// the spec's choice.
    pub fn with_frame_budget(self, budget: Option<usize>) -> Self {
        match (self, budget) {
            (Self::UpTo { .. }, Some(0)) => Self::UpTo {
                max_frames: usize::MAX,
            },
            (Self::UpTo { .. }, Some(max_frames)) => Self::UpTo { max_frames },
            (
                Self::UpToThenRate {
                    rate_max_frames, ..
                },
                Some(0),
            ) => Self::UpToThenRate {
                max_frames: usize::MAX,
                rate_max_frames,
            },
            (
                Self::UpToThenRate {
                    rate_max_frames, ..
                },
                Some(max_frames),
            ) => Self::UpToThenRate {
                max_frames,
                rate_max_frames,
            },
            (sampling, _) => sampling,
        }
    }

    /// Whether the rule samples the way the engine's loader does, over the
    /// length the container claims (cut to the stream's own where that runs
    /// shorter) rather than over the decoded frame count.
    pub(crate) fn follows_the_loader(self) -> bool {
        matches!(
            self,
            Self::UpTo { .. } | Self::UpToThenRate { .. } | Self::RateWalk { .. }
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VideoFetchConfig {
    pub min_frames: usize,
    pub max_frames: usize,
    /// Frames a second to sample at, the double the model's reference
    /// processor computes with: a rate binary32 cannot hold would move the
    /// picks.
    pub sample_fps: f64,
    /// MiniMax-M3 extension: cap each decoded frame's long side.
    pub max_long_side_pixel: Option<u32>,
    pub sampling: FrameSampling,
}

impl Default for VideoFetchConfig {
    fn default() -> Self {
        Self {
            min_frames: 4,
            max_frames: 768,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MediaSource {
    Url(String),
    DataUrl(String),
    InlineBytes(Vec<u8>),
    File(PathBuf),
}

/// A `MediaSource` as a fetch task holds it. The tracker keeps one `Arc` of
/// it per fetch so later parts of the same request can be compared against
/// it for deduplication, while the task reads it in place; inline bytes
/// become `Bytes` so the frame keeps them without a copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FetchSource {
    Url(String),
    DataUrl(String),
    InlineBytes(Bytes),
    File(PathBuf),
}

impl From<MediaSource> for FetchSource {
    fn from(source: MediaSource) -> Self {
        match source {
            MediaSource::Url(url) => Self::Url(url),
            MediaSource::DataUrl(url) => Self::DataUrl(url),
            MediaSource::InlineBytes(bytes) => Self::InlineBytes(Bytes::from(bytes)),
            MediaSource::File(path) => Self::File(path),
        }
    }
}

impl FetchSource {
    /// Which kind of source this is, as a small tag.
    pub(crate) fn kind(&self) -> u8 {
        match self {
            Self::Url(_) => 0,
            Self::DataUrl(_) => 1,
            Self::InlineBytes(_) => 2,
            Self::File(_) => 3,
        }
    }

    /// Length of the payload a part names (the URL, the data URL, the bytes,
    /// or the path).
    pub(crate) fn len(&self) -> usize {
        self.payload().len()
    }

    /// The payload a part names, as bytes: the URL, the data URL, the bytes,
    /// or the path.
    pub(crate) fn payload(&self) -> &[u8] {
        match self {
            Self::Url(url) | Self::DataUrl(url) => url.as_bytes(),
            Self::InlineBytes(bytes) => bytes,
            Self::File(path) => path.as_os_str().as_encoded_bytes(),
        }
    }
}

#[derive(Clone)]
pub struct MediaConnector {
    client: Client,
    policy: Arc<MediaHostPolicy>,
    resolver: Arc<MediaHostResolver>,
    allowed_local_media_path: Option<PathBuf>,
    fetch_timeout: Duration,
    video_fetch_timeout: Duration,
}

impl MediaConnector {
    /// The connector over the HTTP client `client` builds, finished here: the
    /// client follows no redirect by itself (the connector follows them hop by
    /// hop, each under the host policy) and resolves names through the
    /// connector's resolver, which hands it the addresses the policy checked.
    /// Nothing else about the client changes.
    pub fn new(
        client: reqwest::ClientBuilder,
        config: MediaConnectorConfig,
    ) -> Result<Self, MediaConnectorError> {
        let policy = Arc::new(MediaHostPolicy::new(
            config.allowed_domains,
            config.allow_private_hosts,
        ));
        let resolver = Arc::new(MediaHostResolver::default());
        let client = client
            .redirect(redirect::Policy::none())
            .dns_resolver(Arc::clone(&resolver))
            .build()?;

        let allowed_local_media_path = if let Some(path) = config.allowed_local_media_path {
            Some(std::fs::canonicalize(path).map_err(MediaConnectorError::Io)?)
        } else {
            None
        };

        Ok(Self {
            client,
            policy,
            resolver,
            allowed_local_media_path,
            fetch_timeout: config.fetch_timeout,
            video_fetch_timeout: config.video_fetch_timeout,
        })
    }

    pub async fn fetch_image(
        &self,
        source: MediaSource,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        self.fetch_image_from(&source.into(), cfg).await
    }

    pub(crate) async fn fetch_image_from(
        &self,
        source: &FetchSource,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_image(url, cfg).await,
            FetchSource::DataUrl(data_url) => Self::fetch_data_url(data_url, cfg),
            FetchSource::InlineBytes(bytes) => Self::decode_image(
                bytes.clone(),
                cfg.detail,
                cfg.max_long_side_pixel,
                cfg.transparency,
                ImageSource::InlineBytes,
            ),
            FetchSource::File(path) => self.fetch_file(path, cfg).await,
        }
    }

    pub async fn fetch_video(
        &self,
        source: MediaSource,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        self.fetch_video_from(&source.into(), cfg).await
    }

    pub(crate) async fn fetch_video_from(
        &self,
        source: &FetchSource,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_video(url, cfg).await,
            FetchSource::DataUrl(data_url) => self.fetch_video_data_url(data_url, cfg).await,
            FetchSource::InlineBytes(bytes) => {
                self.decode_video(bytes.clone(), cfg, VideoSource::InlineBytes)
                    .await
            }
            FetchSource::File(path) => self.fetch_video_file(path, cfg).await,
        }
    }

    pub async fn fetch_audio(
        &self,
        source: MediaSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        self.fetch_audio_from(&source.into()).await
    }

    pub(crate) async fn fetch_audio_from(
        &self,
        source: &FetchSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_audio(url).await,
            FetchSource::DataUrl(data_url) => self.fetch_audio_data_url(data_url).await,
            FetchSource::InlineBytes(bytes) => {
                self.decode_audio(bytes.clone(), AudioSource::InlineBytes)
                    .await
            }
            FetchSource::File(path) => self.fetch_audio_file(path).await,
        }
    }

    async fn fetch_http_image(
        &self,
        url: &str,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.fetch_timeout,
                image_max_input_bytes(),
                "image",
            )
            .await?;
        Self::decode_image(
            bytes,
            cfg.detail,
            cfg.max_long_side_pixel,
            cfg.transparency,
            ImageSource::Url {
                url: parsed.to_string(),
            },
        )
    }

    fn fetch_data_url(
        data_url: &str,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let (metadata, data) = data_url
            .split_once(',')
            .ok_or_else(|| MediaConnectorError::DataUrl("missing comma in data url".into()))?;

        if !metadata.ends_with(";base64") {
            return Err(MediaConnectorError::DataUrl(
                "only base64 encoded data URLs are supported".into(),
            ));
        }

        let data = data.trim();
        let decoded = decode_base64_with_limit(data, image_max_input_bytes(), "image")?;
        Self::decode_image(
            decoded.into(),
            cfg.detail,
            cfg.max_long_side_pixel,
            cfg.transparency,
            ImageSource::DataUrl,
        )
    }

    async fn fetch_video_data_url(
        &self,
        data_url: &str,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let (metadata, data) = data_url
            .split_once(',')
            .ok_or_else(|| MediaConnectorError::DataUrl("missing comma in data url".into()))?;

        if !metadata.ends_with(";base64") {
            return Err(MediaConnectorError::DataUrl(
                "only base64 encoded data URLs are supported".into(),
            ));
        }

        let data = data.trim();
        let decoded = decode_base64_with_limit(data, video_max_input_bytes(), "video")?;
        self.decode_video(decoded.into(), cfg, VideoSource::DataUrl)
            .await
    }

    async fn fetch_audio_data_url(
        &self,
        data_url: &str,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let (metadata, data) = data_url
            .split_once(',')
            .ok_or_else(|| MediaConnectorError::DataUrl("missing comma in data url".into()))?;

        if !metadata.ends_with(";base64") {
            return Err(MediaConnectorError::DataUrl(
                "only base64 encoded data URLs are supported".into(),
            ));
        }

        let data = data.trim();
        let decoded = decode_base64_with_limit(data, audio_max_input_bytes(), "audio")?;
        self.decode_audio(decoded.into(), AudioSource::DataUrl)
            .await
    }

    async fn fetch_file(
        &self,
        path: &Path,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let allowed_root = self
            .allowed_local_media_path
            .as_ref()
            .ok_or_else(|| MediaConnectorError::DisallowedLocalPath(path.display().to_string()))?;

        let canonical = fs::canonicalize(path)
            .await
            .map_err(MediaConnectorError::Io)?;
        if !canonical.starts_with(allowed_root) {
            return Err(MediaConnectorError::DisallowedLocalPath(
                path.display().to_string(),
            ));
        }

        let bytes = read_file_with_limit(&canonical, image_max_input_bytes(), "image").await?;
        Self::decode_image(
            bytes,
            cfg.detail,
            cfg.max_long_side_pixel,
            cfg.transparency,
            ImageSource::File { path: canonical },
        )
    }

    async fn fetch_http_video(
        &self,
        url: &str,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.video_fetch_timeout,
                video_max_input_bytes(),
                "video",
            )
            .await?;
        self.decode_video(
            bytes,
            cfg,
            VideoSource::Url {
                url: parsed.to_string(),
            },
        )
        .await
    }

    async fn fetch_http_audio(&self, url: &str) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.fetch_timeout,
                audio_max_input_bytes(),
                "audio",
            )
            .await?;
        self.decode_audio(
            bytes,
            AudioSource::Url {
                url: parsed.to_string(),
            },
        )
        .await
    }

    /// `GET` `url` under `budget`, from connecting to the last byte of the
    /// body, with the body held to `limit` bytes. Running out of the budget
    /// in either phase (before the headers, or while the body arrives) is
    /// reported as the timeout it is, with the URL and the budget.
    ///
    /// Every hop is admitted under the host policy before it is connected:
    /// the URL the request named and each redirect target, by name against
    /// the allow-list and by address against the address policy, with the
    /// checked addresses pinned for the client's resolver while the hop
    /// connects. A redirect the policy refuses is reported with its target;
    /// the chain is followed at most [`MAX_REDIRECTS`] times, under the one
    /// budget.
    async fn fetch_http_bytes(
        &self,
        url: &Url,
        budget: Duration,
        limit: usize,
        media: &'static str,
    ) -> Result<Bytes, MediaConnectorError> {
        let started = Instant::now();
        let timed_out = || MediaConnectorError::Timeout {
            url: url.to_string(),
            budget,
        };
        // What is left of the budget (`None` without one), or its end.
        let remaining = || -> Result<Option<Duration>, MediaConnectorError> {
            if budget.is_zero() {
                return Ok(None);
            }
            budget
                .checked_sub(started.elapsed())
                .filter(|remaining| !remaining.is_zero())
                .map(Some)
                .ok_or_else(timed_out)
        };
        let mut current = url.clone();
        let mut redirects = 0;
        loop {
            // The admission spends the budget too: the lookup it makes for a
            // name is part of "connect to last byte", and a lookup that
            // stalls past the budget's end is the timeout it is.
            let _hop = within_budget(remaining()?, self.resolver.admit(&self.policy, &current))
                .await
                .ok_or_else(timed_out)?
                .map_err(|reason| {
                    if redirects == 0 {
                        reason
                    } else {
                        MediaConnectorError::DisallowedRedirect {
                            url: url.to_string(),
                            target: current.to_string(),
                            reason: reason.to_string(),
                        }
                    }
                })?;
            let mut req = self.client.get(current.as_str());
            if let Some(remaining) = remaining()? {
                req = req.timeout(remaining);
            }

            let resp = req.send().await.map_err(|err| {
                if err.is_timeout() {
                    timed_out()
                } else {
                    MediaConnectorError::Http(err)
                }
            })?;

            if let Some(target) = redirect_target(&resp) {
                redirects += 1;
                if redirects > MAX_REDIRECTS {
                    return Err(MediaConnectorError::TooManyRedirects {
                        url: url.to_string(),
                        limit: MAX_REDIRECTS,
                    });
                }
                current = target.map_err(|reason| MediaConnectorError::DisallowedRedirect {
                    url: url.to_string(),
                    target: reason.target,
                    reason: reason.reason,
                })?;
                continue;
            }

            let resp = resp.error_for_status()?;
            return collect_http_body_with_limit(resp, limit, media)
                .await
                .map_err(|err| match err {
                    MediaConnectorError::Http(http) if http.is_timeout() => timed_out(),
                    other => other,
                });
        }
    }

    async fn fetch_video_file(
        &self,
        path: &Path,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let allowed_root = self
            .allowed_local_media_path
            .as_ref()
            .ok_or_else(|| MediaConnectorError::DisallowedLocalPath(path.display().to_string()))?;

        let canonical = fs::canonicalize(path)
            .await
            .map_err(MediaConnectorError::Io)?;
        if !canonical.starts_with(allowed_root) {
            return Err(MediaConnectorError::DisallowedLocalPath(
                path.display().to_string(),
            ));
        }

        let bytes = read_file_with_limit(&canonical, video_max_input_bytes(), "video").await?;
        self.decode_video(bytes, cfg, VideoSource::File { path: canonical })
            .await
    }

    async fn fetch_audio_file(&self, path: &Path) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let allowed_root = self
            .allowed_local_media_path
            .as_ref()
            .ok_or_else(|| MediaConnectorError::DisallowedLocalPath(path.display().to_string()))?;

        let canonical = fs::canonicalize(path)
            .await
            .map_err(MediaConnectorError::Io)?;
        if !canonical.starts_with(allowed_root) {
            return Err(MediaConnectorError::DisallowedLocalPath(
                path.display().to_string(),
            ));
        }

        let bytes = read_file_with_limit(&canonical, audio_max_input_bytes(), "audio").await?;
        self.decode_audio(bytes, AudioSource::File { path: canonical })
            .await
    }

    fn decode_image(
        bytes: Bytes,
        detail: ImageDetail,
        max_long_side_pixel: Option<u32>,
        transparency: TransparencyPolicy,
        source: ImageSource,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        validate_max_long_side_pixel(max_long_side_pixel)?;
        ensure_input_byte_limit(bytes.len(), image_max_input_bytes(), "image")?;
        // The cap and the transparency policy change the decoded pixels, so
        // both are part of the identity the pixel cache and the backend's mm
        // cache key off.
        let hash =
            crate::hasher::hash_image_with_transparency(&bytes, max_long_side_pixel, transparency);
        // The header is enough to plan the request by; the pixels are decoded
        // when preprocessing first asks for them, which a pixel-cache hit
        // never does.
        let size = encoded_image_size(&bytes, max_long_side_pixel)?;

        Ok(Arc::new(
            ImageFrame::encoded(bytes, detail, source, hash, size, max_long_side_pixel)
                .with_transparency(transparency),
        ))
    }

    async fn decode_audio(
        &self,
        bytes: Bytes,
        source: AudioSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        ensure_input_byte_limit(bytes.len(), audio_max_input_bytes(), "audio")?;
        let hash = crate::hasher::hash_audio(&bytes);
        let decoded = decode_audio_mono_f32(&bytes).await?;
        Ok(Arc::new(AudioClip::new(bytes, decoded, source, hash)))
    }

    async fn decode_video(
        &self,
        bytes: Bytes,
        cfg: VideoFetchConfig,
        source: VideoSource,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        validate_max_long_side_pixel(cfg.max_long_side_pixel)?;
        ensure_input_byte_limit(bytes.len(), video_max_input_bytes(), "video")?;
        if cfg.max_frames == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "max_frames must be greater than 0".to_string(),
            ));
        }
        if cfg.min_frames == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "min_frames must be greater than 0".to_string(),
            ));
        }
        if cfg.min_frames > cfg.max_frames {
            return Err(MediaConnectorError::VideoDecode(
                "min_frames must be less than or equal to max_frames".to_string(),
            ));
        }
        if !cfg.sample_fps.is_finite() || cfg.sample_fps <= 0.0 {
            return Err(MediaConnectorError::VideoDecode(
                "sample_fps must be finite and greater than 0".to_string(),
            ));
        }

        // The sampling rate and the per-frame cap both change the decoded
        // frames, so they belong in the identity the caches key off.
        let hash = crate::hasher::hash_video_with_sampling(
            &bytes,
            cfg.sample_fps,
            cfg.max_long_side_pixel,
            cfg.sampling,
        );
        let decoded = decode_video_frames(bytes.clone(), cfg).await?;
        // Cap here rather than in the ffmpeg filter chain: the rawvideo decoder
        // frames stdout using ffprobe's *pre-scale* dimensions and has no
        // per-frame header, so rescaling inside ffmpeg would desynchronise the
        // slicing; and the OpenCV backend never sees the filter chain at all.
        // Capping the decoded frames keeps every backend on one geometry.
        let decoded = cap_decoded_frames(decoded, cfg.max_long_side_pixel);

        let clip = match decoded {
            DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            } => VideoClip::new_with_sample_fps(frames, bytes, source, hash, sample_fps)
                .with_sampling(sampling),
            DecodedVideoFrames::Rgb {
                video,
                sample_fps,
                sampling,
            } => VideoClip::new_rgb_with_sample_fps(video, bytes, source, hash, sample_fps)
                .with_sampling(sampling),
        }
        .with_max_long_side_pixel(cfg.max_long_side_pixel);
        Ok(Arc::new(clip))
    }
}

/// A redirect the client cannot follow: where to, and why.
struct RefusedRedirect {
    target: String,
    reason: String,
}

/// Where a redirect response sends the fetch next, resolved against the URL
/// that was fetched: `None` for a response that is no redirect (a status
/// other than 301, 302, 303, 307 or 308, or one without a `Location`),
/// which is then read as the media itself, as a client that follows no
/// redirects reads it. A target that is not a URL, or not an `http`/`https`
/// one, is a refused redirect.
fn redirect_target(response: &reqwest::Response) -> Option<Result<Url, RefusedRedirect>> {
    if !matches!(
        response.status(),
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    ) {
        return None;
    }
    let location = response.headers().get(LOCATION)?;
    let Ok(location) = location.to_str() else {
        return Some(Err(RefusedRedirect {
            target: String::from_utf8_lossy(location.as_bytes()).into_owned(),
            reason: "the redirect location is not text".to_string(),
        }));
    };
    let Ok(target) = response.url().join(location) else {
        return Some(Err(RefusedRedirect {
            target: location.to_string(),
            reason: "the redirect location is not a URL".to_string(),
        }));
    };
    if !matches!(target.scheme(), "http" | "https") {
        return Some(Err(RefusedRedirect {
            reason: format!("unsupported media scheme: {}", target.scheme()),
            target: target.to_string(),
        }));
    }
    Some(Ok(target))
}

/// `future` under what is left of the fetch budget: its output, or `None`
/// when the budget ran out first. Without a budget, its output.
async fn within_budget<T>(
    remaining: Option<Duration>,
    future: impl std::future::Future<Output = T>,
) -> Option<T> {
    match remaining {
        Some(remaining) => time::timeout(remaining, future).await.ok(),
        None => Some(future.await),
    }
}

#[cfg(test)]
mod hop_budget_tests {
    use super::*;

    /// The admission of a hop is held to the fetch budget: an answer in time
    /// is the answer, one that stalls past the budget's end is the budget's
    /// end, and without a budget the answer is waited for.
    #[tokio::test]
    async fn an_admission_is_held_to_the_fetch_budget() {
        assert_eq!(within_budget(None, async { 7 }).await, Some(7));
        assert_eq!(
            within_budget(Some(Duration::from_secs(5)), async { 7 }).await,
            Some(7)
        );
        assert_eq!(
            within_budget(
                Some(Duration::from_millis(10)),
                std::future::pending::<i32>()
            )
            .await,
            None
        );
    }
}

/// The local file the request names, up to `limit` bytes. Its I/O is the
/// request's own ([`MediaConnectorError::Io`]).
async fn read_file_with_limit(
    path: &Path,
    limit: usize,
    media: &'static str,
) -> Result<Bytes, MediaConnectorError> {
    let file = fs::File::open(path)
        .await
        .map_err(MediaConnectorError::Io)?;
    let limit_u64 = u64::try_from(limit).unwrap_or(u64::MAX);
    let len = file
        .metadata()
        .await
        .map_err(MediaConnectorError::Io)?
        .len();
    if len > limit_u64 {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }

    // Read at most one byte beyond the limit. The post-read exact check also
    // covers a file growing after the metadata check.
    let mut reader = file.take(limit_u64.saturating_add(1));
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .await
        .map_err(MediaConnectorError::Io)?;
    ensure_input_byte_limit(bytes.len(), limit, media)?;
    Ok(Bytes::from(bytes))
}

fn ensure_input_byte_limit(
    input_bytes: usize,
    limit: usize,
    media: &'static str,
) -> Result<(), MediaConnectorError> {
    checked_payload_length(0, input_bytes, limit, media).map(|_| ())
}

async fn collect_http_body_with_limit(
    mut response: reqwest::Response,
    limit: usize,
    media: &'static str,
) -> Result<Bytes, MediaConnectorError> {
    if response
        .content_length()
        .is_some_and(|length| length > limit as u64)
    {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }

    // A declared length is within the cap (checked above), so the body fits
    // one allocation; without it the buffer grows as chunks arrive.
    let mut body = match response.content_length() {
        Some(length) => BytesMut::with_capacity(length as usize),
        None => BytesMut::new(),
    };
    while let Some(chunk) = response.chunk().await? {
        checked_payload_length(body.len(), chunk.len(), limit, media)?;
        body.extend_from_slice(&chunk);
    }
    Ok(body.freeze())
}

fn checked_payload_length(
    current: usize,
    additional: usize,
    limit: usize,
    media: &'static str,
) -> Result<usize, MediaConnectorError> {
    current
        .checked_add(additional)
        .filter(|length| *length <= limit)
        .ok_or(MediaConnectorError::PayloadTooLarge { media, limit })
}

fn decode_base64_with_limit(
    encoded: &str,
    limit: usize,
    media: &'static str,
) -> Result<Vec<u8>, MediaConnectorError> {
    // A padded base64 encoding of at most `limit` bytes needs no more than
    // ceil(limit / 3) * 4 input bytes. Reject longer strings before the base64
    // decoder allocates; the exact decoded-length check below handles the up
    // to two-byte slack at the boundary.
    let max_encoded_len = (limit as u128).div_ceil(3) * 4;
    if encoded.len() as u128 > max_encoded_len {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }

    let decoded = BASE64_STANDARD.decode(encoded)?;
    checked_payload_length(0, decoded.len(), limit, media)?;
    Ok(decoded)
}

fn env_byte_limit(cache: &'static OnceLock<usize>, env_var: &str, default: usize) -> usize {
    *cache.get_or_init(|| {
        std::env::var(env_var)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|bytes| *bytes > 0)
            .unwrap_or(default)
    })
}

/// Byte cap for one decoded image input (`SMG_IMAGE_MAX_INPUT_BYTES`).
pub fn image_max_input_bytes() -> usize {
    env_byte_limit(
        &IMAGE_MAX_INPUT_BYTES,
        "SMG_IMAGE_MAX_INPUT_BYTES",
        DEFAULT_IMAGE_MAX_INPUT_BYTES,
    )
}

/// Byte cap for one decoded video input (`SMG_VIDEO_MAX_INPUT_BYTES`).
pub fn video_max_input_bytes() -> usize {
    env_byte_limit(
        &VIDEO_MAX_INPUT_BYTES,
        "SMG_VIDEO_MAX_INPUT_BYTES",
        DEFAULT_VIDEO_MAX_INPUT_BYTES,
    )
}

/// Byte cap for one decoded audio input (`SMG_AUDIO_MAX_INPUT_BYTES`).
pub fn audio_max_input_bytes() -> usize {
    env_byte_limit(
        &AUDIO_MAX_INPUT_BYTES,
        "SMG_AUDIO_MAX_INPUT_BYTES",
        DEFAULT_AUDIO_MAX_INPUT_BYTES,
    )
}

enum DecodedVideoFrames {
    Images {
        frames: Vec<image::DynamicImage>,
        sample_fps: f64,
        sampling: Option<VideoSamplingInfo>,
    },
    Rgb {
        video: DecodedRgbVideo,
        sample_fps: f64,
        sampling: Option<VideoSamplingInfo>,
    },
}

async fn decode_video_frames(
    bytes: Bytes,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    #[cfg(feature = "opencv-video")]
    let input_bytes = bytes.len();
    match video_decode_backend_override() {
        Some("ffmpeg") => decode_video_bytes_with_ffmpeg(bytes, cfg).await,
        Some("opencv") => {
            #[cfg(feature = "opencv-video")]
            {
                let opencv_bytes = bytes.clone();
                let result = task::spawn_blocking(move || {
                    decode_video_with_opencv_bytes_logged(opencv_bytes, input_bytes, cfg)
                })
                .await
                .map_err(MediaConnectorError::Blocking)?;
                match result {
                    Ok(frames) => Ok(frames),
                    Err(error) => {
                        if log_video_decode_timing_enabled() {
                            info!(
                                error = %error,
                                "smg_mm_timing video_decode_opencv_buffer_fallback"
                            );
                        }
                        decode_video_bytes_with_tempfile(bytes, cfg)
                            .await
                            .map_err(|fallback_error| {
                                let message = format!(
                                    "buffered OpenCV decode failed: {error}; tempfile OpenCV fallback failed: {fallback_error}"
                                );
                                fallback_failed(error, fallback_error, message)
                            })
                    }
                }
            }
            #[cfg(not(feature = "opencv-video"))]
            {
                Err(decoder_unavailable(
                    "SMG_VIDEO_DECODE_BACKEND=opencv requires the opencv-video feature".to_string(),
                ))
            }
        }
        Some(backend) => Err(decoder_unavailable(format!(
            "unsupported SMG_VIDEO_DECODE_BACKEND={backend}; expected auto, opencv, or ffmpeg"
        ))),
        None => {
            #[cfg(feature = "opencv-video")]
            {
                let opencv_bytes = bytes.clone();
                let opencv_result = task::spawn_blocking(move || {
                    decode_video_with_opencv_bytes_logged(opencv_bytes, input_bytes, cfg)
                })
                .await
                .map_err(MediaConnectorError::Blocking)?;
                match opencv_result {
                    Ok(frames) => Ok(frames),
                    Err(opencv_error) => {
                        if log_video_decode_timing_enabled() {
                            info!(
                                error = %opencv_error,
                                "smg_mm_timing video_decode_auto_opencv_fallback"
                            );
                        }
                        decode_video_bytes_with_tempfile(bytes, cfg)
                            .await
                            .map_err(|fallback_error| {
                                let message = format!(
                                    "buffered OpenCV decode failed: {opencv_error}; tempfile fallback failed: {fallback_error}"
                                );
                                fallback_failed(opencv_error, fallback_error, message)
                            })
                    }
                }
            }
            #[cfg(not(feature = "opencv-video"))]
            {
                decode_video_bytes_with_ffmpeg(bytes, cfg).await
            }
        }
    }
}

#[cfg(feature = "opencv-video")]
async fn decode_video_bytes_with_tempfile(
    bytes: Bytes,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input_bytes = bytes.len();
    let input_file = {
        let bytes = bytes.clone();
        task::spawn_blocking(move || write_temp_video_file(&std::env::temp_dir(), &bytes))
            .await
            .map_err(MediaConnectorError::Blocking)??
    };
    decode_video_frames_from_path(input_file.path(), input_bytes, cfg).await
}

/// The error of a video decode whose fallback failed too, with both
/// decoders' words in `message`: the decoder that judged the clip last
/// decides whose fault it is, and a fallback that could not start leaves the
/// first decoder's verdict standing (see
/// [`MediaConnectorError::fallback_failed`]).
fn fallback_failed(
    first: MediaConnectorError,
    fallback: MediaConnectorError,
    message: String,
) -> MediaConnectorError {
    MediaConnectorError::fallback_failed(first, fallback, message, MediaConnectorError::VideoDecode)
}

/// The error of a video decoder this process cannot run, in the operator's
/// words: not installed, not executable, or a backend this build does not
/// have ([`MediaConnectorError::DecoderUnavailable`]).
fn decoder_unavailable(message: String) -> MediaConnectorError {
    MediaConnectorError::decoder_unavailable(message)
}

async fn decode_video_bytes_with_ffmpeg(
    bytes: Bytes,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input_bytes = bytes.len();
    let input_file = {
        let bytes = bytes.clone();
        task::spawn_blocking(move || write_temp_video_file(&std::env::temp_dir(), &bytes))
            .await
            .map_err(MediaConnectorError::Blocking)??
    };
    let input_path = input_file.path().to_path_buf();
    decode_video_with_ffmpeg(&input_path, input_bytes, cfg).await
}

#[cfg(feature = "opencv-video")]
async fn decode_video_frames_from_path(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    match video_decode_backend_override() {
        Some("ffmpeg") => decode_video_with_ffmpeg(input_path, input_bytes, cfg).await,
        Some("opencv") => {
            #[cfg(feature = "opencv-video")]
            {
                let input_path = input_path.to_path_buf();
                task::spawn_blocking(move || {
                    decode_video_with_opencv_logged(&input_path, input_bytes, cfg)
                })
                .await
                .map_err(MediaConnectorError::Blocking)?
            }
            #[cfg(not(feature = "opencv-video"))]
            {
                Err(decoder_unavailable(
                    "SMG_VIDEO_DECODE_BACKEND=opencv requires the opencv-video feature".to_string(),
                ))
            }
        }
        Some(backend) => Err(decoder_unavailable(format!(
            "unsupported SMG_VIDEO_DECODE_BACKEND={backend}; expected auto, opencv, or ffmpeg"
        ))),
        None => {
            #[cfg(feature = "opencv-video")]
            {
                // Given a probed frame rate and count, the FFmpeg fallback samples the same indices.
                let opencv_input_path = input_path.to_path_buf();
                let opencv_result = task::spawn_blocking(move || {
                    decode_video_with_opencv_logged(&opencv_input_path, input_bytes, cfg)
                })
                .await
                .map_err(MediaConnectorError::Blocking)?;

                match opencv_result {
                    Ok(frames) => Ok(frames),
                    Err(opencv_error) => {
                        if log_video_decode_timing_enabled() {
                            info!(
                                error = %opencv_error,
                                "smg_mm_timing video_decode_auto_opencv_fallback"
                            );
                        }

                        match decode_video_with_ffmpeg(input_path, input_bytes, cfg).await {
                            Ok(frames) => Ok(frames),
                            Err(ffmpeg_error) => {
                                let message = format!(
                                    "OpenCV decode failed: {opencv_error}; ffmpeg fallback failed: {ffmpeg_error}"
                                );
                                Err(fallback_failed(opencv_error, ffmpeg_error, message))
                            }
                        }
                    }
                }
            }

            #[cfg(not(feature = "opencv-video"))]
            {
                decode_video_with_ffmpeg(input_path, input_bytes, cfg).await
            }
        }
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_logged(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    let result = decode_video_with_opencv_file(input_path, cfg);
    match &result {
        Ok(_) => log_video_decode_backend_timing("opencv", started, input_bytes, cfg, None),
        Err(error) => {
            log_video_decode_backend_timing("opencv", started, input_bytes, cfg, Some(error));
        }
    }
    result
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_bytes_logged(
    bytes: Bytes,
    input_bytes: usize,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    let result = decode_video_with_opencv_bytes(bytes, cfg);
    match &result {
        Ok(_) => log_video_decode_backend_timing("opencv_buffer", started, input_bytes, cfg, None),
        Err(error) => {
            log_video_decode_backend_timing(
                "opencv_buffer",
                started,
                input_bytes,
                cfg,
                Some(error),
            );
        }
    }
    result
}

fn video_decode_backend_override() -> Option<&'static str> {
    VIDEO_DECODE_BACKEND
        .get_or_init(|| {
            let backend = std::env::var("SMG_VIDEO_DECODE_BACKEND")
                .ok()?
                .trim()
                .to_ascii_lowercase();
            match backend.as_str() {
                "" | "auto" => None,
                _ => Some(backend),
            }
        })
        .as_deref()
}

/// Switch video-decode timing logs on or off before the first decode; a
/// later call, or one after `SMG_LOG_MM_TIMING` was already read, is a no-op.
pub fn init_log_video_decode_timing(enabled: bool) {
    let _ = LOG_VIDEO_DECODE_TIMING.set(enabled);
}

fn log_video_decode_timing_enabled() -> bool {
    *LOG_VIDEO_DECODE_TIMING.get_or_init(|| {
        std::env::var("SMG_LOG_MM_TIMING")
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

fn log_video_decode_backend_timing(
    backend: &str,
    started: Instant,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    error: Option<&MediaConnectorError>,
) {
    if !log_video_decode_timing_enabled() {
        return;
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    match error {
        Some(error) => info!(
            backend,
            ok = false,
            input_bytes,
            min_frames = cfg.min_frames,
            max_frames = cfg.max_frames,
            sample_fps = cfg.sample_fps,
            elapsed_ms,
            error = %error,
            "smg_mm_timing video_decode_backend"
        ),
        None => info!(
            backend,
            ok = true,
            input_bytes,
            min_frames = cfg.min_frames,
            max_frames = cfg.max_frames,
            sample_fps = cfg.sample_fps,
            elapsed_ms,
            "smg_mm_timing video_decode_backend"
        ),
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_file(
    input_path: &Path,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input = input_path.to_str().ok_or_else(|| {
        MediaConnectorError::VideoDecode(format!(
            "OpenCV video path is not valid UTF-8: {}",
            input_path.display()
        ))
    })?;

    let active_decode = ActiveVideoDecode::enter();
    let decoder_threads = decoder_threads(active_decode.count());
    let capture = open_opencv_video_capture(input, decoder_threads)?;
    decode_video_from_opencv_capture(capture, cfg)
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_bytes(
    bytes: Bytes,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let active_decode = ActiveVideoDecode::enter();
    let decoder_threads = decoder_threads(active_decode.count());
    let capture = open_opencv_video_capture_from_buffer(bytes, decoder_threads)?;
    decode_video_from_opencv_capture(capture, cfg)
}

#[cfg(feature = "opencv-video")]
trait OpenCvCaptureOwner {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture;
}

#[cfg(feature = "opencv-video")]
impl OpenCvCaptureOwner for videoio::VideoCapture {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture {
        self
    }
}

#[cfg(feature = "opencv-video")]
impl OpenCvCaptureOwner for crate::opencv_buffer::BufferedCapture {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture {
        self.capture_mut()
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_from_opencv_capture<C>(
    mut capture: C,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError>
where
    C: OpenCvCaptureOwner,
{
    let capture = capture.capture_mut();
    let total_frames = capture
        .get(videoio::CAP_PROP_FRAME_COUNT)
        .map_err(opencv_decode_error)?
        .round()
        .max(0.0) as usize;
    if total_frames == 0 {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV reported zero video frames".to_string(),
        ));
    }

    let fps = capture
        .get(videoio::CAP_PROP_FPS)
        .map_err(opencv_decode_error)?;
    let frame_indices = sampled_frame_indices(total_frames, fps, cfg);
    if frame_indices.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV video sampling produced no frame indices".to_string(),
        ));
    }

    let sampled_frame_counts = counted_frame_indices(&frame_indices);
    let unique_frame_count = sampled_frame_counts.len();
    let mut rgb_output = None;
    let mut frames = Vec::new();
    frames.try_reserve(frame_indices.len()).map_err(|e| {
        MediaConnectorError::VideoDecode(format!(
            "failed to reserve {} decoded video frame records: {e}",
            frame_indices.len()
        ))
    })?;
    let mut bgr_frame = Mat::default();

    let timeout = video_process_timeout();
    let started = Instant::now();
    // Advance to each sampled frame by SEQUENTIALLY grabbing the intervening frames
    // (cheap decode-without-retrieve) and `read`ing only the sampled ones, instead of
    // calling `set(CAP_PROP_POS_FRAMES)` per frame. OpenCV's POS_FRAMES set flushes/
    // re-seeks the decoder on every call (~10 ms/frame even for adjacent frames);
    // sequential grab is ~1-2 ms/frame. This matches vLLM's OpenCV video backend and is
    // verified bit-exact vs the old per-frame seek on both dense and sparse (non-keyframe)
    // sampling, so accuracy is unchanged. `sampled_frame_counts` is monotonic.
    // Index of the most recently decoded frame (-1 = nothing read yet).
    let mut decoded_pos: i64 = -1;
    for (idx, repeat_count) in sampled_frame_counts {
        if started.elapsed() >= timeout {
            return Err(MediaConnectorError::VideoDecode(format!(
                "OpenCV timed out after {:.3} seconds",
                timeout.as_secs_f64()
            )));
        }

        // Skip-decode the frames between the current position and `idx` so the
        // following `read` lands on `idx` without a decoder flush/seek.
        while decoded_pos + 1 < idx as i64 {
            if started.elapsed() >= timeout {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "OpenCV timed out after {:.3} seconds",
                    timeout.as_secs_f64()
                )));
            }
            if !capture.grab().map_err(opencv_decode_error)? {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "OpenCV could not grab intervening frame to reach sampled frame {idx}"
                )));
            }
            decoded_pos += 1;
        }

        let read_successful = capture.read(&mut bgr_frame).map_err(opencv_decode_error)?;
        decoded_pos = idx as i64;
        if !read_successful || bgr_frame.empty() {
            continue;
        }

        let decoded_width = u32::try_from(bgr_frame.cols()).map_err(|_| {
            MediaConnectorError::VideoDecode(format!(
                "OpenCV produced invalid RGB frame width: {}",
                bgr_frame.cols()
            ))
        })?;
        let decoded_height = u32::try_from(bgr_frame.rows()).map_err(|_| {
            MediaConnectorError::VideoDecode(format!(
                "OpenCV produced invalid RGB frame height: {}",
                bgr_frame.rows()
            ))
        })?;
        if rgb_output.is_none() {
            let frame_size = rawvideo_frame_size(decoded_width, decoded_height)?;
            let decoded_bytes = frame_size.checked_mul(unique_frame_count).ok_or_else(|| {
                MediaConnectorError::VideoDecode(
                    "decoded video byte size overflow while reserving RGB frames".to_string(),
                )
            })?;
            ensure_decoded_byte_limit(decoded_bytes)?;
            rgb_output = Some(
                crate::opencv_buffer::RgbOutputBuffer::with_capacity(decoded_bytes)
                    .map_err(MediaConnectorError::VideoDecode)?,
            );
        }
        let output = rgb_output.as_mut().ok_or_else(|| {
            MediaConnectorError::VideoDecode("missing OpenCV RGB output buffer".to_string())
        })?;
        let frame_size = rawvideo_frame_size(decoded_width, decoded_height)?;
        let new_len = output.len().checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode(
                "decoded video byte size overflow while appending RGB frame".to_string(),
            )
        })?;
        ensure_decoded_byte_limit(new_len)?;
        let (offset, len) = output
            .push_bgr(&bgr_frame, decoded_width, decoded_height)
            .map_err(MediaConnectorError::VideoDecode)?;
        let frame = DecodedRgbFrame {
            width: decoded_width,
            height: decoded_height,
            offset,
            len,
        };
        for _ in 0..repeat_count {
            frames.push(frame.clone());
        }
    }

    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV produced no readable sampled frames".to_string(),
        ));
    }
    if frames.len() != frame_indices.len() {
        return Err(MediaConnectorError::VideoDecode(format!(
            "OpenCV produced {} sampled frames, expected {}",
            frames.len(),
            frame_indices.len()
        )));
    }

    let data = rgb_output
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode("OpenCV produced no RGB output".to_string())
        })?
        .into_bytes();
    let source_fps = (fps.is_finite() && fps > 0.0).then_some(fps);
    let sample_fps = effective_sample_fps(source_fps.map(|fps| total_frames as f64 / fps), cfg);
    // `frame_indices` keeps its duplicates, so it lines up with `frames` one to one.
    let sampling = source_fps.map(|source_fps| VideoSamplingInfo {
        source_fps,
        frame_indices,
    });
    Ok(DecodedVideoFrames::Rgb {
        video: DecodedRgbVideo::new(data, frames),
        sample_fps,
        sampling,
    })
}

#[cfg(feature = "opencv-video")]
fn open_opencv_video_capture_from_buffer(
    bytes: Bytes,
    decoder_threads: i32,
) -> Result<crate::opencv_buffer::BufferedCapture, MediaConnectorError> {
    crate::opencv_buffer::open_capture(bytes, decoder_threads).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("OpenCV could not open video buffer: {error}"))
    })
}

#[cfg(feature = "opencv-video")]
fn open_opencv_video_capture(
    input: &str,
    decoder_threads: i32,
) -> Result<videoio::VideoCapture, MediaConnectorError> {
    // CAP_PROP_N_THREADS has ID 70. Referencing the numeric ID keeps builds
    // compatible with pre-4.8 headers; unsupported backends reject it and use
    // the parameter-free fallback below.
    const CAP_PROP_N_THREADS: i32 = 70;
    let params = Vector::from_slice(&[CAP_PROP_N_THREADS, decoder_threads]);
    if let Ok(capture) =
        videoio::VideoCapture::from_file_with_params(input, videoio::CAP_FFMPEG, &params)
    {
        if capture.is_opened().map_err(opencv_decode_error)? {
            return Ok(capture);
        }
    }

    for backend in [videoio::CAP_FFMPEG, videoio::CAP_ANY] {
        let Ok(capture) = videoio::VideoCapture::from_file(input, backend) else {
            continue;
        };
        if capture.is_opened().map_err(opencv_decode_error)? {
            return Ok(capture);
        }
    }

    Err(MediaConnectorError::VideoDecode(format!(
        "OpenCV could not open video: {input}"
    )))
}

struct ActiveVideoDecode {
    count: usize,
}

impl ActiveVideoDecode {
    #[cfg(feature = "opencv-video")]
    fn enter() -> Self {
        ACTIVE_VIDEO_DECODES.fetch_add(1, Ordering::AcqRel);
        // Let a burst of decode tasks become visible before dividing the CPU
        // budget. The fixed window also covers blocking-pool ramp-up, where
        // arrivals may briefly appear stable before the full burst.
        std::thread::sleep(DECODE_BURST_COALESCE);
        Self {
            count: ACTIVE_VIDEO_DECODES.load(Ordering::Acquire),
        }
    }

    async fn enter_async() -> Self {
        ACTIVE_VIDEO_DECODES.fetch_add(1, Ordering::AcqRel);
        time::sleep(DECODE_BURST_COALESCE).await;
        Self {
            count: ACTIVE_VIDEO_DECODES.load(Ordering::Acquire),
        }
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Drop for ActiveVideoDecode {
    fn drop(&mut self) {
        ACTIVE_VIDEO_DECODES.fetch_sub(1, Ordering::AcqRel);
    }
}

fn decoder_threads(active_decodes: usize) -> i32 {
    let available = *AVAILABLE_DECODE_CPUS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|parallelism| parallelism.get())
            .unwrap_or(1)
    });
    adaptive_decoder_threads(available, active_decodes)
}

fn adaptive_decoder_threads(available_cpus: usize, active_decodes: usize) -> i32 {
    let available_cpus = available_cpus.max(1);
    let active_decodes = active_decodes.max(1);

    // Once eight or more independent decoders fill the CPU quota, codec-level
    // threading only adds scheduler contention.
    if active_decodes >= LOW_CONCURRENCY_LIMIT && active_decodes >= available_cpus {
        return 1;
    }

    let (decoder_budget, max_threads) = if active_decodes <= LOW_CONCURRENCY_LIMIT {
        let max_threads = if active_decodes <= 2 { 16 } else { 8 };
        (
            available_cpus.saturating_mul(LOW_CONCURRENCY_CPU_MULTIPLIER),
            max_threads,
        )
    } else {
        // Independent decoders supply request-level parallelism at high
        // concurrency. Reserve roughly one seventh of the CPU quota for frame
        // copies, request handling, and other non-decoder work.
        (
            available_cpus
                .saturating_mul(HIGH_CONCURRENCY_CPU_BUDGET_NUMERATOR)
                .div_ceil(HIGH_CONCURRENCY_CPU_BUDGET_DENOMINATOR),
            MAX_DECODER_THREADS,
        )
    };

    (decoder_budget.max(1) / active_decodes).clamp(1, max_threads) as i32
}

/// Source index per output frame of a clip of `total_frames` at `fps` under
/// `cfg`, in order, duplicates kept; the `Even` and `Interval` rules repeat
/// frames up to `min_frames` on short clips.
pub fn sampled_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    match cfg.sampling {
        FrameSampling::UpTo { max_frames } => up_to_frame_indices(total_frames, max_frames),
        FrameSampling::UpToThenRate { max_frames, .. } => resampled_after_loader(
            up_to_frame_indices(total_frames, max_frames),
            total_frames,
            fps,
            cfg,
        ),
        FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size,
        } => rate_walk_frame_indices(
            total_frames,
            fps,
            cfg.sample_fps,
            max_frames,
            temporal_patch_size,
        ),
        _ if total_frames == 0 => Vec::new(),
        FrameSampling::Even => even_frame_indices(total_frames, fps, cfg),
        FrameSampling::EvenRounded => even_rounded_frame_indices(total_frames, fps, cfg),
        FrameSampling::Interval => interval_frame_indices(total_frames, fps, cfg),
        FrameSampling::TemporalGroups {
            frame_factor,
            max_frames,
        } => temporal_group_frame_indices(
            total_frames,
            fps,
            cfg.sample_fps,
            frame_factor,
            max_frames,
        ),
    }
}

/// The Muse Spark family's reference video processor sampling at `sample_fps`:
/// `trunc(total x rate / fps)` frames (the reference's `int(total * fps /
/// video_fps)`, evaluated in that order), at most `max_frames` and the clip's
/// length, aligned down to a multiple of `frame_factor` and never below it
/// unless the clip is shorter; a clip whose rate is unknown is taken at 24
/// fps, as the reference assumes. The positions are torch's float32
/// `linspace` truncated to integers ([`torch_linspace_indices`]).
fn temporal_group_frame_indices(
    total_frames: usize,
    fps: f64,
    sample_fps: f64,
    frame_factor: usize,
    max_frames: usize,
) -> Vec<usize> {
    const ASSUMED_FPS: f64 = 24.0;
    let factor = frame_factor.max(1);
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        ASSUMED_FPS
    };
    let by_rate = (total_frames as f64 * sample_fps / fps) as usize;
    let count = by_rate.min(max_frames).min(total_frames);
    let count = (count / factor * factor).max(factor).min(total_frames);
    torch_linspace_indices(total_frames, count)
}

/// `torch.linspace(0, total_frames - 1, count).long()` as torch's CPU kernel
/// computes it in float32: `step = (n - 1) / (count - 1)`, the first half of
/// the positions `start + step * i` and the second half `end - step * (count
/// - 1 - i)`, each a fused multiply-add, truncated toward zero.
fn torch_linspace_indices(total_frames: usize, count: usize) -> Vec<usize> {
    if total_frames == 0 || count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0];
    }
    let start = 0.0_f32;
    let end = (total_frames - 1) as f32;
    let step = (end - start) / (count - 1) as f32;
    let halfway = count / 2;
    (0..count)
        .map(|index| {
            let position = if index < halfway {
                step.mul_add(index as f32, start)
            } else {
                (-step).mul_add((count - 1 - index) as f32, end)
            };
            position as usize
        })
        .collect()
}

/// `max(1, min(max_frames, total_frames))` frames spread from the first to the
/// last, the engine loader's rule; a clip whose frame count is unknown (0)
/// yields its first frame, as the loader's `max(1, ..)` makes it do.
fn up_to_frame_indices(total_frames: usize, max_frames: usize) -> Vec<usize> {
    spread_evenly(total_frames, total_frames.min(max_frames.max(1)))
}

/// The length the engine's loader works with for a container claiming
/// `claimed` frames of which `visible` can be read: a claim at least two
/// frames too long gives way to the visible count (vLLM's end-of-stream
/// check), any other claim stands.
fn loader_frame_total(claimed: usize, visible: usize) -> usize {
    if visible > 0 && visible < claimed.saturating_sub(1) {
        visible
    } else {
        claimed
    }
}

/// The loader's picks for such a container: its rule over the length it
/// works with, less the frames past the end its sequential read never gets.
fn loader_frame_indices(claimed: usize, visible: usize, max_frames: usize) -> Vec<usize> {
    read_before_the_end(
        up_to_frame_indices(loader_frame_total(claimed, visible), max_frames),
        claimed,
        visible,
    )
}

/// `picks` less the frames past the end a loader's read never gets, for a
/// container claiming `claimed` frames of which `visible` can be read.
fn read_before_the_end(picks: Vec<usize>, claimed: usize, visible: usize) -> Vec<usize> {
    if visible >= claimed {
        return picks;
    }
    picks.into_iter().filter(|index| *index < visible).collect()
}

/// The frames the engine's loader hands its processor for such a container
/// under `cfg`'s rule ([`FrameSampling::follows_the_loader`]): the length the
/// loader works with and the rule's picks over it, less the frames past the
/// end; any other rule's picks over that length.
fn loader_frames(
    claimed: usize,
    visible: usize,
    fps: f64,
    cfg: VideoFetchConfig,
) -> (usize, Vec<usize>) {
    let total_frames = loader_frame_total(claimed, visible);
    let picks = match cfg.sampling {
        FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size,
        } => read_before_the_end(
            rate_walk_frame_indices(
                total_frames,
                fps,
                cfg.sample_fps,
                max_frames,
                temporal_patch_size,
            ),
            claimed,
            visible,
        ),
        FrameSampling::UpTo { max_frames } | FrameSampling::UpToThenRate { max_frames, .. } => {
            resampled_after_loader(
                loader_frame_indices(claimed, visible, max_frames),
                total_frames,
                fps,
                cfg,
            )
        }
        FrameSampling::Even
        | FrameSampling::EvenRounded
        | FrameSampling::Interval
        | FrameSampling::TemporalGroups { .. } => sampled_frame_indices(total_frames, fps, cfg),
    };
    (total_frames, picks)
}

/// The loader's `picks` of a clip of `total_frames` at `fps`, resampled by
/// [`glm5_next_frame_indices`] at `cfg.sample_fps` when the sampling is
/// [`FrameSampling::UpToThenRate`] and the loader kept every frame; the
/// picks as they are otherwise, and for a clip whose rate is unknown.
fn resampled_after_loader(
    picks: Vec<usize>,
    total_frames: usize,
    fps: f64,
    cfg: VideoFetchConfig,
) -> Vec<usize> {
    let FrameSampling::UpToThenRate {
        rate_max_frames, ..
    } = cfg.sampling
    else {
        return picks;
    };
    if picks.len() != total_frames {
        return picks;
    }
    glm5_next_frame_indices(total_frames, fps, cfg.sample_fps, rate_max_frames).unwrap_or(picks)
}

/// `Glm5NextVideoProcessor.sample_frames` (transformers) over a clip of
/// `total_frames` at `fps`, at `target_fps`, at most `max_frames`, with the
/// clip's duration taken as `total_frames / fps` as vLLM's loader reports
/// it: one frame each time the stream's clock reaches the next sampling
/// instant, up to the clip's whole seconds, else numpy's `linspace`
/// truncated to integers where that gives too few or too many; duplicates
/// dropped, and the last frame repeated to an even count. `None` when the
/// clip's rate is unknown or the rule picks nothing (a clip shorter than one
/// sampling interval), both of which the reference refuses.
fn glm5_next_frame_indices(
    total_frames: usize,
    fps: f64,
    target_fps: f64,
    max_frames: usize,
) -> Option<Vec<usize>> {
    if total_frames == 0 || !(fps.is_finite() && fps > 0.0) {
        return None;
    }
    let duration = total_frames as f64 / fps;
    let max_seconds = duration.trunc();
    let extract = ((duration * target_fps) as usize).min(max_frames);
    let last = (total_frames - 1) as f64;
    let mut picks = if total_frames < extract {
        numpy_linspace_indices(0.0, last, extract)
    } else {
        let duration_per_frame = 1.0 / fps;
        let interval = 1.0 / target_fps;
        let mut current_second = 0.0;
        let mut picks = Vec::new();
        for index in 0..total_frames {
            if index as f64 * duration_per_frame >= current_second {
                current_second += interval;
                picks.push(index);
                if current_second >= max_seconds {
                    break;
                }
            }
        }
        picks
    };
    if picks.len() < extract {
        let (start, end) = match (picks.first(), picks.last()) {
            (Some(&start), Some(&end)) => (start as f64, end as f64),
            _ => (0.0, last),
        };
        picks = numpy_linspace_indices(start, end, extract);
    } else if picks.len() > extract {
        picks = numpy_linspace_indices(0.0, last, extract);
    }
    let mut seen = HashSet::new();
    picks.retain(|index| seen.insert(*index));
    let last_pick = *picks.last()?;
    if picks.len() % 2 == 1 {
        picks.push(last_pick);
    }
    Some(picks)
}

/// The GLM-5 family's own video loader rule over a clip of `total_frames` at
/// `fps`, at `rate` frames a second, at most `max_frames`, with the clip's
/// duration taken as `total_frames / fps` as the loader reports it (a clip
/// claiming no frames is given `round(-1 / fps) + 1` seconds, ties to even,
/// as the reference falls back): `trunc(duration x rate)` frames; a walk that
/// takes one frame each time the stream's clock, `index x (1 / fps)`, reaches
/// the next instant `1 / (temporal_patch_size x rate)` seconds on, until the
/// instant reaches the clip's whole seconds; then numpy's `linspace(0, n - 1,
/// count)` truncated to integers where the walk took too many (the usual
/// case: it runs at a multiple of the rate), `linspace(first, last, count)`
/// where too few; a clip with fewer frames than the count takes `floor(i x n
/// / count)`. Each distinct pick once, ascending: the loader reads a frame
/// once however often the rule names it (the reference's repeat of an odd
/// last pick included), and the processor pads an odd count itself. Empty
/// when the rule picks nothing (a clip shorter than one sampling interval,
/// `1 / rate` s: `trunc(duration x rate)` is then 0)
/// or the clip's rate is unusable.
fn rate_walk_frame_indices(
    total_frames: usize,
    fps: f64,
    rate: f64,
    max_frames: usize,
    temporal_patch_size: usize,
) -> Vec<usize> {
    if !(fps.is_finite() && fps > 0.0)
        || !(rate.is_finite() && rate > 0.0)
        || temporal_patch_size == 0
    {
        return Vec::new();
    }
    let last = total_frames.saturating_sub(1) as f64;
    let mut duration = total_frames as f64 / fps;
    if duration == 0.0 {
        duration = ((total_frames as f64 - 1.0) / fps).round_ties_even() + 1.0;
    }
    let count = ((duration * rate) as usize).min(max_frames);
    let duration_per_frame = 1.0 / fps;
    let max_second = duration.trunc();
    let mut picks: Vec<usize> = if total_frames < count {
        (0..count)
            .map(|index| index * total_frames / count)
            .collect()
    } else {
        let interval = 1.0 / (temporal_patch_size as f64 * rate);
        let mut current_second = 0.0;
        let mut picks = Vec::new();
        // The reference scans every frame for the first whose clock reads
        // `current_second` or later. The clock, `index x duration_per_frame`,
        // is monotone in the index, so that frame is found from the index the
        // division names, stepped to the exact predicate, and the walk costs
        // its picks rather than the frames a container claims (billions, for
        // a forged header). Once it holds more picks than the count the
        // outcome is decided (the re-spread below), so it ends there too.
        let mut index = 0;
        while index < total_frames {
            let mut pick = ((current_second / duration_per_frame) as usize).max(index);
            while pick > index && (pick - 1) as f64 * duration_per_frame >= current_second {
                pick -= 1;
            }
            while pick < total_frames && (pick as f64) * duration_per_frame < current_second {
                pick += 1;
            }
            if pick >= total_frames {
                break;
            }
            current_second += interval;
            picks.push(pick);
            if current_second >= max_second || picks.len() > count {
                break;
            }
            index = pick + 1;
        }
        picks
    };
    if picks.len() < count {
        let (start, end) = match (picks.first(), picks.last()) {
            (Some(&start), Some(&end)) => (start as f64, end as f64),
            _ => (0.0, last),
        };
        picks = numpy_linspace_indices(start, end, count);
    } else if picks.len() > count {
        picks = numpy_linspace_indices(0.0, last, count);
    }
    picks.sort_unstable();
    picks.dedup();
    picks
}

/// `numpy.linspace(start, end, count, dtype=int)`: `i * step`, then `+ start`
/// (two roundings, as numpy computes it), in float64 for `step = (end -
/// start) / (count - 1)`, the last position `end` itself, each truncated
/// toward zero.
fn numpy_linspace_indices(start: f64, end: f64, count: usize) -> Vec<usize> {
    match count {
        0 => Vec::new(),
        1 => vec![start as usize],
        _ => {
            let step = (end - start) / (count - 1) as f64;
            (0..count)
                .map(|index| {
                    if index + 1 == count {
                        end as usize
                    } else {
                        (index as f64 * step + start) as usize
                    }
                })
                .collect()
        }
    }
}

fn even_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    let mut target_frames = if fps.is_finite() && fps > 0.0 {
        let duration = total_frames as f64 / fps;
        (duration * cfg.sample_fps).round() as usize
    } else {
        cfg.max_frames
    };
    target_frames = target_frames.clamp(cfg.min_frames, cfg.max_frames);
    spread_evenly(total_frames, target_frames)
}

fn spread_evenly(total_frames: usize, count: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0];
    }
    let last = (total_frames - 1) as f64;
    let denom = (count - 1) as f64;
    (0..count)
        .map(|idx| ((idx as f64 * last) / denom).floor() as usize)
        .collect()
}

/// The Qwen3-VL family's reference video processor sampling at `cfg.sample_fps`:
/// `trunc(duration x rate)` frames, at least `min_frames`, at most `max_frames`
/// and never more than the clip has; a clip whose rate is unknown gets
/// `max_frames`. The reference then repeats its last pick up to a whole
/// temporal group, which the processor's own temporal padding does here.
fn even_rounded_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    let target_frames = if fps.is_finite() && fps > 0.0 {
        (total_frames as f64 / fps * cfg.sample_fps).trunc() as usize
    } else {
        cfg.max_frames
    };
    let count = target_frames
        .max(cfg.min_frames)
        .min(cfg.max_frames)
        .min(total_frames);
    spread_evenly_rounded(total_frames, count)
}

/// `count` frames from the first to the last, each the nearest frame of
/// `numpy.linspace(0, total_frames - 1, count)`: `i * step` for
/// `step = (total_frames - 1) / (count - 1)` rounded with ties to even, as
/// numpy rounds, and the last one the last frame itself.
fn spread_evenly_rounded(total_frames: usize, count: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0];
    }
    let step = (total_frames - 1) as f64 / (count - 1) as f64;
    (0..count)
        .map(|idx| {
            if idx + 1 == count {
                total_frames - 1
            } else {
                (idx as f64 * step).round_ties_even() as usize
            }
        })
        .collect()
}

/// One frame per sampling interval from the start, the last frame always
/// included, thinned evenly when over `max_frames`.
fn interval_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    if !(fps.is_finite() && fps > 0.0) || cfg.sample_fps <= 0.0 {
        return even_frame_indices(total_frames, fps, cfg);
    }
    const EPS: f64 = 1e-4;
    let interval = 1.0 / cfg.sample_fps;
    let last_index = total_frames - 1;

    let mut indices: Vec<usize> = Vec::new();
    let mut previous_seconds = f64::NEG_INFINITY;
    loop {
        let next = match indices.last() {
            None => 0,
            Some(&last) => {
                let target = ((previous_seconds + interval - EPS) * fps).ceil();
                let target = if target.is_finite() && target > 0.0 {
                    target as usize
                } else {
                    0
                };
                target.max(last + 1)
            }
        };
        if next >= total_frames {
            break;
        }
        indices.push(next);
        previous_seconds = next as f64 / fps;
    }
    if indices.last().is_some_and(|&last| last != last_index)
        && last_index as f64 / fps - previous_seconds > EPS
    {
        indices.push(last_index);
    }
    if indices.is_empty() {
        indices.push(0);
    }

    if cfg.max_frames > 0 && indices.len() > cfg.max_frames {
        let last = indices[indices.len() - 1];
        indices = if cfg.max_frames == 1 {
            vec![last]
        } else {
            let step = indices.len() as f64 / (cfg.max_frames - 1) as f64;
            let mut thinned: Vec<usize> = (0..cfg.max_frames - 1)
                .map(|i| indices[(i as f64 * step) as usize])
                .collect();
            thinned.push(last);
            thinned
        };
    }
    if indices.len() < cfg.min_frames {
        return spread_evenly(total_frames, cfg.min_frames);
    }
    indices
}

/// Distinct indices in order, each with its repeat count.
fn counted_frame_indices(frame_indices: &[usize]) -> Vec<(usize, usize)> {
    let mut counts = Vec::new();
    for &idx in frame_indices {
        if let Some((last_idx, count)) = counts.last_mut() {
            if *last_idx == idx {
                *count += 1;
                continue;
            }
        }
        counts.push((idx, 1));
    }
    counts
}

#[cfg(feature = "opencv-video")]
fn opencv_decode_error(err: opencv::Error) -> MediaConnectorError {
    MediaConnectorError::VideoDecode(format!("OpenCV video decode failed: {err}"))
}

/// Why a probed clip is refused before any decode: the rate walk picks no
/// frame of a clip shorter than one sampling interval, `1 / rate` s (nor of
/// a container claiming no frames at a low rate), and the engine's own
/// loader hands its processor no frame of such a clip either, so the generic
/// resampler must not stand in for the family's rule. `None` under any other
/// rule, when the probe stated no rate, and whenever the rule picks a frame.
fn refused_by_the_familys_rule(metadata: VideoMetadata, cfg: VideoFetchConfig) -> Option<String> {
    if !matches!(cfg.sampling, FrameSampling::RateWalk { .. }) {
        return None;
    }
    let source_fps = metadata.source_fps?;
    let claimed = metadata.container_frames.unwrap_or(0);
    let visible = metadata.total_frames.unwrap_or(claimed);
    let (total_frames, picks) = loader_frames(claimed, visible, source_fps, cfg);
    picks
        .is_empty()
        .then(|| the_familys_rule_picks_nothing(total_frames, source_fps, cfg))
}

/// The refusal's text: the clip, and the length the rule needs, `1 / rate` s
/// at the rule's rate, so the client can see how long a clip has to be.
fn the_familys_rule_picks_nothing(
    total_frames: usize,
    source_fps: f64,
    cfg: VideoFetchConfig,
) -> String {
    let rate = cfg.sample_fps;
    format!(
        "the model's video sampling picks no frame of a clip of {total_frames} frames at \
         {source_fps} fps: shorter than one sampling interval at {rate} frames a second ({:.3} s)",
        1.0 / rate
    )
}

async fn decode_video_with_ffmpeg(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    // A probe that fails leaves the clip to the metadata-less runner, which
    // reads the stream as it comes.
    let metadata = probe_video_metadata(input_path).await.ok();
    if let Some(reason) = metadata.and_then(|probed| refused_by_the_familys_rule(probed, cfg)) {
        return Err(MediaConnectorError::VideoDecode(reason));
    }
    let Some((mut probed, selection)) = metadata.and_then(|probed| {
        FrameSelection::from_metadata(probed, cfg).map(|selection| (probed, selection))
    }) else {
        return decode_video_with_ffmpeg_runners(input_path, input_bytes, cfg, metadata, None)
            .await;
    };
    // A long clip sampled sparsely is decoded by seeking to its picks where
    // that is a clear win over running the stream to the last pick. Each run
    // ends right after its last pick, so a seek that lands elsewhere costs
    // its own segment and comes back short at once. The sequential decode
    // answers that, and anything else that goes wrong with the seeks, but a
    // run past the process budget: the plan is at most half the sequential
    // decode's work, so that would run past it as well. A probe that states
    // no size (ffprobe's `0x0` for a stream whose codec parameters it could
    // not find) frames nothing for the seek runner, as for the headed and
    // raw ones: such a clip takes the sequential route, where the runner
    // pass hands it to the PNG runner (`decode_video_with_ffmpeg_runners`),
    // and the recoveries after it as a sized clip does; the work cap counts
    // no pixels for it, and the process budget bounds it.
    if probed.is_unsized() {
        // No seeks.
    } else if let Some(plan) = seek_plan_for(input_path, &selection).await {
        probed = decode_work_limit_on_the_decoders_size(
            plan.decoded_frames(),
            &selection,
            probed,
            input_path,
        )
        .await?;
        let started = Instant::now();
        match decode_video_with_ffmpeg_seek(input_path, probed, &selection, &plan).await {
            Ok(video) => {
                log_video_decode_backend_timing(
                    "ffmpeg_seek_file",
                    started,
                    input_bytes,
                    cfg,
                    None,
                );
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps: effective_sample_fps(probed.duration_seconds, cfg),
                    sampling: Some(selection.sampling_info()),
                });
            }
            Err(error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_seek_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                if is_video_command_timeout(&error) {
                    return Err(decode_budget_exceeded(
                        error,
                        &selection,
                        probed,
                        plan.decoded_frames(),
                    ));
                }
            }
        }
    }
    probed = decode_work_limit_on_the_decoders_size(
        selection.sequential_frames(),
        &selection,
        probed,
        input_path,
    )
    .await?;
    let selected_error = match decode_video_with_ffmpeg_runners(
        input_path,
        input_bytes,
        cfg,
        Some(probed),
        Some(&selection),
    )
    .await
    {
        Ok(decoded) => return Ok(decoded),
        Err(error) => error,
    };
    // A decode refused for its size or ended for its time ends here: the
    // resampling fallback decodes the same stream to as many frames.
    if is_video_command_timeout(&selected_error) {
        return Err(decode_budget_exceeded(
            selected_error,
            &selection,
            probed,
            selection.sequential_frames(),
        ));
    }
    if is_video_budget_error(&selected_error) {
        return Err(selected_error);
    }
    // A container claiming more frames than its stream holds leaves the
    // selection short. The engine's loader then sizes the clip by the frames
    // it can see; the rate-based samplings resample instead.
    if cfg.sampling.follows_the_loader() {
        let resized = match probe_decoded_frame_count(input_path).await {
            Ok(visible) => selection.sized_to_visible(visible, cfg),
            Err(_) => Resized::Unchanged,
        };
        match resized {
            // The visible clip is one the family's rule picks nothing of: the
            // engine's loader hands its processor no frame, so the refusal a
            // probe of the true length gives stands here too, and no generic
            // resampler takes the clip instead.
            Resized::Empty { total_frames } => {
                return Err(MediaConnectorError::VideoDecode(
                    the_familys_rule_picks_nothing(total_frames, selection.source_fps, cfg),
                ));
            }
            Resized::Selection(resized) => {
                match decode_video_with_ffmpeg_runners(
                    input_path,
                    input_bytes,
                    cfg,
                    Some(probed),
                    Some(&resized),
                )
                .await
                {
                    Ok(decoded) => return Ok(decoded),
                    Err(error) => {
                        if log_video_decode_timing_enabled() {
                            info!(
                                error = %error,
                                "smg_mm_timing video_decode_ffmpeg_resize_fallback"
                            );
                        }
                    }
                }
            }
            Resized::Unchanged => {}
        }
    }
    // A probed frame count past the stream's end leaves the selection short; resample by rate.
    if log_video_decode_timing_enabled() {
        info!(
            error = %selected_error,
            "smg_mm_timing video_decode_ffmpeg_select_fallback"
        );
    }
    decode_video_with_ffmpeg_runners(input_path, input_bytes, cfg, Some(probed), None)
        .await
        .map_err(|fallback_error| {
            let message = format!(
                "ffmpeg frame selection failed: {selected_error}; fps resampling fallback failed: {fallback_error}"
            );
            fallback_failed(selected_error, fallback_error, message)
        })
}

/// One pass over the ppm, raw and png runners; `selection` pins the exact source frames.
async fn decode_video_with_ffmpeg_runners(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let sampling = selection.map(FrameSelection::sampling_info);
    if let Some(mut metadata) = metadata {
        // A probe that states no size frames nothing for the headed and raw
        // runners: straight to the PNG runner, whose frames carry their own
        // size, with the selection when there is one (the decoder still
        // decodes such a stream, its filter graph set up from the first
        // frame); the caller's recoveries after a short selection apply as
        // for a sized clip.
        if metadata.is_unsized() {
            return decode_video_png_frames(
                input_path,
                input_bytes,
                cfg,
                Some(metadata),
                selection,
                sampling,
            )
            .await;
        }
        let sample_fps = effective_sample_fps(metadata.duration_seconds, cfg);
        let mut started = Instant::now();
        let mut headed = decode_video_with_ffmpeg_ppm(input_path, cfg, metadata, selection).await;
        if metadata.from_container && headed.as_ref().is_err_and(is_frame_size_mismatch) {
            // The container's size is the muxer's; the probe's is the
            // decoder's. A headed decode whose frames were neither the
            // container's size nor its transpose is retried once on the
            // probe's metadata before anything frames raw output by a size
            // the decoder may not produce; a probe that cannot run leaves the
            // mismatch standing, which the headed PNG runner takes straight
            // away. The first decode's entry is logged before the probe runs,
            // so it carries the decode's own duration; the retry is timed apart.
            log_video_decode_backend_timing(
                "ffmpeg_ppm_file",
                started,
                input_bytes,
                cfg,
                headed.as_ref().err(),
            );
            match probe_video_info(input_path)
                .await
                .and_then(|info| video_metadata_from(info, false))
            {
                Ok(probed) if !probed.is_unsized() => {
                    // The cap was judged on the container's stated size; the
                    // probe's is the decoder's, so it is judged again before a
                    // second decoder starts on it.
                    if let Some(selection) = selection {
                        ensure_decode_work_limit(selection.sequential_frames(), selection, probed)?;
                    }
                    metadata = probed;
                    started = Instant::now();
                    headed =
                        decode_video_with_ffmpeg_ppm(input_path, cfg, metadata, selection).await;
                }
                probed => {
                    // A probe that cannot run, or states no size, leaves the
                    // container's metadata standing.
                    if let Err(error) = probed {
                        info!(
                            error = %error,
                            "video probe after a frame size mismatch failed; the container's metadata stands"
                        );
                    }
                    return decode_video_png_frames(
                        input_path,
                        input_bytes,
                        cfg,
                        Some(metadata),
                        selection,
                        sampling,
                    )
                    .await;
                }
            }
        }
        match headed {
            Ok(video) => {
                log_video_decode_backend_timing("ffmpeg_ppm_file", started, input_bytes, cfg, None);
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                });
            }
            Err(error) if is_frame_size_mismatch(&error) => {
                // The frames are not the metadata's size: the raw runner would
                // frame them wrongly; the headed PNG runner carries its own.
                log_video_decode_backend_timing(
                    "ffmpeg_ppm_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                return decode_video_png_frames(
                    input_path,
                    input_bytes,
                    cfg,
                    Some(metadata),
                    selection,
                    sampling,
                )
                .await;
            }
            Err(error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_ppm_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                // A decode refused for its size or ended for its time is
                // final: the raw and PNG runners decode the same stream.
                if is_video_budget_error(&error) {
                    return Err(error);
                }
            }
        }

        let started = Instant::now();
        match decode_video_with_ffmpeg_raw(input_path, cfg, metadata, selection).await {
            Ok(video) => {
                log_video_decode_backend_timing("ffmpeg_raw_file", started, input_bytes, cfg, None);
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                });
            }
            Err(error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_raw_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                if is_video_budget_error(&error) {
                    return Err(error);
                }
            }
        }
    }

    decode_video_png_frames(input_path, input_bytes, cfg, metadata, selection, sampling).await
}

/// The headed PNG runner, the last of the chain: every frame carries its own size.
async fn decode_video_png_frames(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
    sampling: Option<VideoSamplingInfo>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    match decode_video_with_ffmpeg_png(input_path, cfg, metadata, selection).await {
        Ok((frames, sample_fps)) => {
            log_video_decode_backend_timing("ffmpeg_png_file", started, input_bytes, cfg, None);
            Ok(DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            })
        }
        Err(error) => {
            log_video_decode_backend_timing(
                "ffmpeg_png_file",
                started,
                input_bytes,
                cfg,
                Some(&error),
            );
            Err(error)
        }
    }
}

/// The scratch file a decoder reads `bytes` from, in `dir`. Its I/O is this
/// process's own ([`MediaConnectorError::DecodeIo`]): the bytes have arrived
/// by now, and a directory that is full or not writable is not the media's
/// fault.
fn write_temp_video_file(
    dir: &Path,
    bytes: &[u8],
) -> Result<tempfile::NamedTempFile, MediaConnectorError> {
    let started = Instant::now();
    let mut input_file = tempfile::Builder::new()
        .prefix("smg-video-")
        .suffix(video_temp_suffix(bytes))
        .tempfile_in(dir)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file
        .write_all(bytes)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file.flush().map_err(MediaConnectorError::DecodeIo)?;
    if log_video_decode_timing_enabled() {
        info!(
            nbytes = bytes.len(),
            elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
            suffix = video_temp_suffix(bytes),
            "smg_mm_timing video_tempfile_write"
        );
    }
    Ok(input_file)
}

fn video_temp_suffix(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && bytes.get(4..8) == Some(b"ftyp") {
        return ".mp4";
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return ".webm";
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"AVI ") {
        return ".avi";
    }
    if bytes.starts_with(b"OggS") {
        return ".ogv";
    }
    if bytes.starts_with(&[0x00, 0x00, 0x01, 0xba]) {
        return ".mpg";
    }
    ".video"
}

fn video_process_timeout() -> Duration {
    *VIDEO_PROCESS_TIMEOUT.get_or_init(|| {
        std::env::var("SMG_VIDEO_PROCESS_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or(DEFAULT_VIDEO_PROCESS_TIMEOUT)
    })
}

fn video_max_decoded_bytes() -> usize {
    env_byte_limit(
        &VIDEO_MAX_DECODED_BYTES,
        "SMG_VIDEO_MAX_DECODED_BYTES",
        DEFAULT_VIDEO_MAX_DECODED_BYTES,
    )
}

/// Pixels one video decode may run through (`SMG_VIDEO_MAX_DECODE_PIXELS`).
fn video_max_decode_pixels() -> u64 {
    *VIDEO_MAX_DECODE_PIXELS.get_or_init(|| {
        std::env::var("SMG_VIDEO_MAX_DECODE_PIXELS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|pixels| *pixels > 0)
            .unwrap_or(DEFAULT_VIDEO_MAX_DECODE_PIXELS)
    })
}

/// The clip's length as its errors state it.
fn clip_length(metadata: VideoMetadata) -> String {
    metadata
        .duration_seconds
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .map_or_else(
            || "a clip of unknown length".to_string(),
            |seconds| format!("a clip of {seconds:.0} s"),
        )
}

/// Refuses, before any decoder starts, a decode that would run through more
/// pixels than the cap allows (`frames` source frames, each of the clip's
/// width and height): the clip is the client's, and so is the answer (a
/// shorter or smaller clip, or a smaller frame budget).
fn ensure_decode_work_limit(
    frames: usize,
    selection: &FrameSelection,
    metadata: VideoMetadata,
) -> Result<(), MediaConnectorError> {
    let limit = video_max_decode_pixels();
    let pixels = (frames as u64)
        .saturating_mul(u64::from(metadata.width))
        .saturating_mul(u64::from(metadata.height));
    if pixels <= limit {
        return Ok(());
    }
    Err(MediaConnectorError::VideoDecode(format!(
        "sampling {} frames of {} means decoding {frames} of its {} source frames of {}x{}, {pixels} pixels, over {VIDEO_MAX_DECODE_PIXELS_KNOB}={limit}; a shorter or smaller clip or a smaller frame budget fits it",
        selection.frame_indices.len(),
        clip_length(metadata),
        selection.total_frames,
        metadata.width,
        metadata.height
    )))
}

/// The work cap judged on `metadata`'s size ([`ensure_decode_work_limit`])
/// and, where that size is the container's and the cap refuses, judged again
/// on the probe's size, the decoder's, read once for it: a sample entry that
/// overstates the stream's size does not refuse a decode the budget fits. A
/// probe that cannot run, or states no size, leaves the container's refusal
/// standing (the `0x0` clip keeps its own route, and its cap counts no
/// pixels). Returns the metadata the decode goes on with.
async fn decode_work_limit_on_the_decoders_size(
    frames: usize,
    selection: &FrameSelection,
    metadata: VideoMetadata,
    input_path: &Path,
) -> Result<VideoMetadata, MediaConnectorError> {
    let refusal = match ensure_decode_work_limit(frames, selection, metadata) {
        Ok(()) => return Ok(metadata),
        Err(refusal) if metadata.from_container => refusal,
        Err(refusal) => return Err(refusal),
    };
    match probe_video_info(input_path)
        .await
        .and_then(|info| video_metadata_from(info, false))
    {
        Ok(probed) if !probed.is_unsized() => {
            ensure_decode_work_limit(frames, selection, probed)?;
            Ok(probed)
        }
        probed => {
            if let Err(error) = probed {
                info!(
                    error = %error,
                    "video probe after a work-cap refusal on the container's size failed; the container's size stands"
                );
            }
            Err(refusal)
        }
    }
}

/// The error of a decode that ran past the process budget, in the clip's
/// terms: what had to be decoded, for how many picks, and what to do about it.
fn decode_budget_exceeded(
    error: MediaConnectorError,
    selection: &FrameSelection,
    metadata: VideoMetadata,
    decoded_frames: usize,
) -> MediaConnectorError {
    let MediaConnectorError::VideoDecode(message) = error else {
        return error;
    };
    MediaConnectorError::VideoDecode(format!(
        "{message} while decoding {decoded_frames} source frames of {} to sample {} (SMG_VIDEO_PROCESS_TIMEOUT_SECS sets the budget; a shorter clip or a smaller frame budget fits it)",
        clip_length(metadata),
        selection.frame_indices.len()
    ))
}

fn ensure_decoded_byte_limit(bytes: usize) -> Result<(), MediaConnectorError> {
    let limit = video_max_decoded_bytes();
    if bytes > limit {
        return Err(MediaConnectorError::DecodedTooLarge {
            media: "video RGB",
            bytes,
            limit,
            knob: VIDEO_DECODED_BYTES_KNOB,
        });
    }
    Ok(())
}

fn checked_decoded_rgb_bytes(
    frame_count: usize,
    frame_size: usize,
) -> Result<usize, MediaConnectorError> {
    let bytes = frame_count.checked_mul(frame_size).ok_or_else(|| {
        MediaConnectorError::VideoDecode(format!(
            "decoded video byte size overflow for {frame_count} frames of {frame_size} bytes"
        ))
    })?;
    ensure_decoded_byte_limit(bytes)?;
    Ok(bytes)
}

/// What `run_video_command_output` writes into the error of a command that ran past the timeout.
const VIDEO_COMMAND_TIMED_OUT: &str = "timed out after";

/// `true` for the error of a command that ran past the timeout.
fn is_video_command_timeout(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::VideoDecode(message) if message.contains(VIDEO_COMMAND_TIMED_OUT))
}

/// What `ensure_decoded_byte_limit` names in the error of a decode refused for its size.
const VIDEO_DECODED_BYTES_KNOB: &str = "SMG_VIDEO_MAX_DECODED_BYTES";

/// What `ensure_decode_work_limit` names in the error of a decode refused for its work.
const VIDEO_MAX_DECODE_PIXELS_KNOB: &str = "SMG_VIDEO_MAX_DECODE_PIXELS";

/// `true` for the error of a decode refused for its size (the typed
/// refusal) or its work (named in the decoder's message), or ended for its
/// time: a budget no other runner over the same stream, and no resampling of
/// it, can answer, so it ends the decode instead of starting the next runner.
fn is_video_budget_error(error: &MediaConnectorError) -> bool {
    is_video_command_timeout(error)
        || matches!(error, MediaConnectorError::DecodedTooLarge { .. })
        || matches!(error, MediaConnectorError::VideoDecode(message) if message.contains(VIDEO_MAX_DECODE_PIXELS_KNOB))
}

/// Runs a decoder command to completion under the video process timeout. A
/// decoder this process cannot start (not installed, not executable) is this
/// process's ([`MediaConnectorError::DecoderUnavailable`]), reported in the
/// operator's terms, and so is the command's own I/O (a pipe that breaks:
/// [`MediaConnectorError::DecodeIo`]); only what the decoder says about the
/// clip is the media's.
async fn run_video_command_output(
    mut command: Command,
    program: &'static str,
) -> Result<Output, MediaConnectorError> {
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = command.spawn().map_err(|e| {
        let message = if e.kind() == std::io::ErrorKind::NotFound {
            format!("{program} executable not found; install {program} to decode video_url inputs")
        } else {
            format!("{program} could not be started: {e}")
        };
        MediaConnectorError::DecoderUnavailable(std::io::Error::new(e.kind(), message))
    })?;

    let timeout = video_process_timeout();
    match time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) => Err(MediaConnectorError::DecodeIo(error)),
        Err(_) => Err(MediaConnectorError::VideoDecode(format!(
            "{program} {VIDEO_COMMAND_TIMED_OUT} {:.3} seconds",
            timeout.as_secs_f64()
        ))),
    }
}

async fn decode_video_with_ffmpeg_ppm(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_args = FfmpegFrameArgs::for_metadata(selection, metadata, cfg).await;
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let target_frames = selection.map_or_else(
        || expected_sampled_frame_count(metadata, cfg),
        FrameSelection::unique_count,
    );
    let decoded_bytes = checked_decoded_rgb_bytes(target_frames, frame_size)?;
    let output_limit = decoded_bytes
        .checked_add(target_frames.saturating_mul(64))
        .unwrap_or_else(video_max_decoded_bytes)
        .min(video_max_decoded_bytes())
        .to_string();
    let active_decode = ActiveVideoDecode::enter_async().await;
    let mut command = ffmpeg_decode_command(decoder_threads(active_decode.count()), true);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        &output_limit,
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    let output = run_video_command_output(command, "ffmpeg").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffmpeg failed: {stderr}"
        )));
    }

    let mut video = parse_ppm_rgb_video(Bytes::from(output.stdout))?;
    if let Some(frame) = video.frames.first() {
        // The frames carry their own size; the metadata states the coded one.
        // This decode autorotates, so a clip stored with a 90 or 270 degree
        // display rotation comes out transposed: both are the decoder's size.
        let size = (frame.width, frame.height);
        if size != (metadata.width, metadata.height) && size != (metadata.height, metadata.width) {
            return Err(MediaConnectorError::VideoDecode(format!(
                "{FRAME_SIZE_MISMATCH} {}x{} differs from the stated {}x{} and its transpose",
                frame.width, frame.height, metadata.width, metadata.height
            )));
        }
    }
    if let Some(selection) = selection {
        video.frames = selection.expand(video.frames)?;
    }
    Ok(video)
}

async fn decode_video_with_ffmpeg_raw(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_args = FfmpegFrameArgs::for_metadata(selection, metadata, cfg).await;
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let target_frames = selection.map_or_else(
        || expected_sampled_frame_count(metadata, cfg),
        FrameSelection::unique_count,
    );
    let decoded_bytes = checked_decoded_rgb_bytes(target_frames, frame_size)?;
    let output_limit = decoded_bytes.to_string();
    // Rawvideo has no per-frame header, so stdout is framed by the metadata's
    // size. That size is the probe's, or the container's sample entry size
    // when the tables were read directly; the headed runner before this one
    // has checked the decoded frames against it (and container metadata the
    // decoder disagreed with was re-read from the probe), so the check below
    // only guards a stream that is not a whole number of frames. Disable
    // FFmpeg autorotation here; otherwise a
    // display-matrix rotation can swap output width/height and corrupt framing.
    let active_decode = ActiveVideoDecode::enter_async().await;
    let mut command = ffmpeg_decode_command(decoder_threads(active_decode.count()), false);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        &output_limit,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    let output = run_video_command_output(command, "ffmpeg").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffmpeg failed: {stderr}"
        )));
    }

    let frame_count = output.stdout.len() / frame_size;
    checked_decoded_rgb_bytes(frame_count, frame_size)?;
    let mut frames = Vec::new();
    frames.try_reserve(frame_count).map_err(|e| {
        MediaConnectorError::VideoDecode(format!(
            "failed to reserve {frame_count} decoded video frame records: {e}"
        ))
    })?;
    for idx in 0..frame_count {
        frames.push(DecodedRgbFrame {
            width: metadata.width,
            height: metadata.height,
            offset: idx * frame_size,
            len: frame_size,
        });
    }
    let remainder = output.stdout.len() % frame_size;
    if remainder != 0 {
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffmpeg rawvideo output has trailing partial frame: {remainder} bytes"
        )));
    }
    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }
    if let Some(selection) = selection {
        frames = selection.expand(frames)?;
    }
    Ok(DecodedRgbVideo::new(Bytes::from(output.stdout), frames))
}

async fn decode_video_with_ffmpeg_png(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
) -> Result<(Vec<image::DynamicImage>, f64), MediaConnectorError> {
    let (frame_args, sample_fps) = match selection.zip(metadata) {
        Some((selection, metadata)) => (
            FfmpegFrameArgs::selected(selection).await,
            effective_sample_fps(metadata.duration_seconds, cfg),
        ),
        None => {
            let (fps_filter, sample_fps) = sampling_filter_for_video(input_path, cfg).await;
            (FfmpegFrameArgs::resampled(fps_filter, cfg), sample_fps)
        }
    };
    let output_limit = video_max_decoded_bytes().to_string();
    let active_decode = ActiveVideoDecode::enter_async().await;
    let mut command = ffmpeg_decode_command(decoder_threads(active_decode.count()), true);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        &output_limit,
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]);
    let output = run_video_command_output(command, "ffmpeg").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffmpeg failed: {stderr}"
        )));
    }

    let pngs = split_png_stream(&output.stdout)?;
    let mut frames = Vec::with_capacity(pngs.len());
    let mut decoded_bytes = 0usize;
    let mut max_frame_size = 0usize;
    for png in pngs {
        let image = image::load_from_memory(png)?;
        let frame_size = rawvideo_frame_size(image.width(), image.height())?;
        decoded_bytes = decoded_bytes.checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PNG decoded byte size overflow".to_string())
        })?;
        ensure_decoded_byte_limit(decoded_bytes)?;
        max_frame_size = max_frame_size.max(frame_size);
        frames.push(image);
    }
    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }
    if let Some(selection) = selection {
        // Repeats are pixel copies here, so bound the expanded set before cloning.
        checked_decoded_rgb_bytes(selection.frame_indices.len(), max_frame_size)?;
        frames = selection.expand(frames)?;
    }
    Ok((frames, sample_fps))
}

#[derive(Debug, Clone, Copy)]
struct VideoMetadata {
    width: u32,
    height: u32,
    duration_seconds: Option<f64>,
    source_fps: Option<f64>,
    total_frames: Option<usize>,
    /// The frame count the engine's loader reads off the container: `nb_frames`,
    /// else the container's duration (the format's before the stream's) at the
    /// frame rate; `None` when the container states neither.
    container_frames: Option<usize>,
    /// The values were read from the container's own tables, not from the
    /// probe tool: the size is then the muxer's stated size, which the probe
    /// replaces with the decoder's; a headed decode that disagrees with it
    /// sends the file back to the probe before any raw framing.
    from_container: bool,
}

impl VideoMetadata {
    /// Whether the probe stated no size (ffprobe's `0x0` for a stream whose
    /// codec parameters it could not find): nothing frames such a stream by
    /// its size, and the work cap would count no pixels for it.
    fn is_unsized(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ProbedVideoInfo {
    width: Option<u32>,
    height: Option<u32>,
    duration_seconds: Option<f64>,
    source_fps: Option<f64>,
    total_frames: Option<usize>,
    container_frames: Option<usize>,
}

async fn probe_video_metadata(input_path: &Path) -> Result<VideoMetadata, MediaConnectorError> {
    // The container's own tables first (an MP4 / MOV of the common shape, no
    // process); the probe tool for every other file.
    let path = input_path.to_path_buf();
    let from_container = task::spawn_blocking(move || crate::mp4_metadata::read(&path))
        .await
        .map_err(MediaConnectorError::Blocking)?;
    let (info, from_container) = match from_container {
        Ok(Some(container)) => (probed_from_container(&container), true),
        _ => (probe_video_info(input_path).await?, false),
    };
    video_metadata_from(info, from_container)
}

fn video_metadata_from(
    info: ProbedVideoInfo,
    from_container: bool,
) -> Result<VideoMetadata, MediaConnectorError> {
    let width = info.width.ok_or_else(|| {
        MediaConnectorError::VideoDecode("ffprobe did not return video width".to_string())
    })?;
    let height = info.height.ok_or_else(|| {
        MediaConnectorError::VideoDecode("ffprobe did not return video height".to_string())
    })?;
    // ffprobe states `0x0` for a stream whose codec parameters it could not
    // find; the size is kept as stated ([`VideoMetadata::is_unsized`]) and
    // `decode_video_with_ffmpeg` sends such a clip to the headed PNG runner,
    // whose frames carry their own size, with the frames and duration the
    // probe did state (the container's tables refuse a zero size already).
    Ok(VideoMetadata {
        width,
        height,
        duration_seconds: info.duration_seconds,
        source_fps: info.source_fps,
        total_frames: info.total_frames,
        container_frames: info.container_frames,
        from_container,
    })
}

/// The start of the error a headed decode returns when its frames are not
/// the metadata's size: the raw runner, which frames its output by that size,
/// must not run on such metadata.
const FRAME_SIZE_MISMATCH: &str = "decoded frame size";

fn is_frame_size_mismatch(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::VideoDecode(message) if message.starts_with(FRAME_SIZE_MISMATCH))
}

/// The probe's fields from the container's tables: the stream duration (the
/// probe's first choice), the average frame rate, the sample count as the
/// frame count the stream and the container both state.
fn probed_from_container(container: &crate::mp4_metadata::ContainerVideoInfo) -> ProbedVideoInfo {
    let frames = Some(container.frame_count as usize).filter(|frames| *frames > 0);
    ProbedVideoInfo {
        width: Some(container.width),
        height: Some(container.height),
        duration_seconds: container
            .stream_duration_seconds()
            .or_else(|| container.movie_duration_seconds()),
        source_fps: container.frames_per_second(),
        total_frames: frames,
        container_frames: frames,
    }
}

/// Test switches: on this thread the probe tool is treated as unable to run,
/// or answers with a stated probe instead of running.
#[cfg(test)]
mod probe_switch {
    use std::cell::Cell;

    use super::ProbedVideoInfo;

    thread_local! {
        pub(super) static UNAVAILABLE: Cell<bool> = const { Cell::new(false) };
        /// The probe's answer on this thread, in place of running the tool.
        pub(super) static ANSWER: Cell<Option<ProbedVideoInfo>> = const { Cell::new(None) };
    }
}

async fn probe_video_info(input_path: &Path) -> Result<ProbedVideoInfo, MediaConnectorError> {
    #[cfg(test)]
    {
        if probe_switch::UNAVAILABLE.with(|off| off.get()) {
            return Err(MediaConnectorError::VideoDecode(
                "the probe tool is switched off for this test".to_string(),
            ));
        }
        if let Some(answer) = probe_switch::ANSWER.with(|answer| answer.get()) {
            return Ok(answer);
        }
    }
    let mut command = Command::new("ffprobe");
    command
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,duration_ts,time_base,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
        ])
        .arg(input_path);
    let output = run_video_command_output(command, "ffprobe").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffprobe failed: {stderr}"
        )));
    }

    parse_ffprobe_video_info(&output.stdout)
}

/// The frames the video stream decodes to, counted by decoding it: what the
/// engine's loader finds when it reads a stream to its end.
async fn probe_decoded_frame_count(input_path: &Path) -> Result<usize, MediaConnectorError> {
    let mut command = Command::new("ffprobe");
    command
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "json",
        ])
        .arg(input_path);
    let output = run_video_command_output(command, "ffprobe").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffprobe failed: {stderr}"
        )));
    }

    let probe: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("failed to parse ffprobe output: {error}"))
    })?;
    probe
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .and_then(|streams| streams.first())
        .and_then(|stream| stream.get("nb_read_frames"))
        .and_then(json_uint::<usize>)
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode("ffprobe did not count the video frames".to_string())
        })
}

/// The stream's frames in presentation order, listed by the probe tool
/// without decoding anything; `None` when the listing is not one a seek plan
/// can be built on.
async fn probe_frame_table(input_path: &Path) -> Result<Option<FrameTable>, MediaConnectorError> {
    let mut command = Command::new("ffprobe");
    command
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,flags:stream=time_base:format=start_time",
            "-of",
            "csv",
        ])
        .arg(input_path);
    let output = run_video_command_output(command, "ffprobe").await?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffprobe failed: {stderr}"
        )));
    }

    Ok(FrameTable::parse(&output.stdout))
}

/// The seek plan for `selection`, when the clip is long enough and the
/// sampling sparse enough for one to be worth looking into, the stream's
/// packet listing can be read, and the plan is a clear win over the
/// sequential decode.
async fn seek_plan_for(input_path: &Path, selection: &FrameSelection) -> Option<SeekPlan> {
    let picks = selection.unique_count();
    if selection.total_frames < SEEK_PLAN_MIN_FRAMES
        || selection.total_frames < picks.saturating_mul(SEEK_PLAN_MIN_FRAMES_PER_PICK)
    {
        return None;
    }
    let table = match probe_frame_table(input_path).await {
        Ok(table) => table?,
        Err(error) => {
            if log_video_decode_timing_enabled() {
                info!(error = %error, "smg_mm_timing video_frame_table_probe_failed");
            }
            return None;
        }
    };
    SeekPlan::build(&table, selection.total_frames, &selection.unique_indices())
        .filter(SeekPlan::pays_off)
}

/// The selection's distinct frames decoded by seeking: one decoder run per
/// segment of the plan, as many at a time as the decode's thread budget
/// allows and one thread each, their frames in order and then repeated as
/// the selection repeats them. Each run ends right after its last pick. A
/// run that comes back short (a seek that did not land where the plan says)
/// or with frames of another size than the metadata's ends the decode at
/// once, the other runs with it: errors the caller answers with the
/// sequential decode.
async fn decode_video_with_ffmpeg_seek(
    input_path: &Path,
    metadata: VideoMetadata,
    selection: &FrameSelection,
    plan: &SeekPlan,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let expected_bytes = checked_decoded_rgb_bytes(selection.unique_count(), frame_size)?;
    let active_decode = ActiveVideoDecode::enter_async().await;
    let parallel = usize::try_from(decoder_threads(active_decode.count()))
        .unwrap_or(1)
        .max(1);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(parallel));
    let passthrough = ffmpeg_passthrough_flag().await;
    let runs = plan.segments.iter().map(|segment| {
        let semaphore = Arc::clone(&semaphore);
        async move {
            let _permit = semaphore.acquire().await.map_err(|_| {
                MediaConnectorError::VideoDecode("the seek decode's run limit closed".to_string())
            })?;
            let picks = segment.pts.len();
            let output_limit = checked_decoded_rgb_bytes(picks, frame_size)?
                .saturating_add(picks.saturating_mul(64))
                .min(video_max_decoded_bytes());
            let command = ffmpeg_seek_run_command(input_path, segment, output_limit, passthrough);
            let output = run_video_command_output(command, "ffmpeg").await?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(MediaConnectorError::VideoDecode(format!(
                    "ffmpeg failed: {stderr}"
                )));
            }
            // A run that comes back short ends the decode here, before the
            // other runs finish: its seek did not land where the plan says.
            let frames = if output.stdout.is_empty() {
                Vec::new()
            } else {
                parse_ppm_frame_layout(&output.stdout)?
            };
            if frames.len() != picks {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "the seek run from {} s produced {} of its {picks} picks: the seek did not land where the plan says",
                    segment.seek_seconds,
                    frames.len()
                )));
            }
            // As the headed sequential runner checks: the decoder's size, or
            // its transpose for a clip stored with a display rotation.
            if let Some(frame) = frames.first() {
                let size = (frame.width, frame.height);
                if size != (metadata.width, metadata.height)
                    && size != (metadata.height, metadata.width)
                {
                    return Err(MediaConnectorError::VideoDecode(format!(
                        "{FRAME_SIZE_MISMATCH} {}x{} differs from the stated {}x{} and its transpose",
                        frame.width, frame.height, metadata.width, metadata.height
                    )));
                }
            }
            Ok::<_, MediaConnectorError>((output.stdout, frames))
        }
    });
    // The runs together are held to the one process budget a sequential
    // decode gets; each is held to it on its own as well.
    let timeout = video_process_timeout();
    let outputs = match time::timeout(timeout, futures::future::try_join_all(runs)).await {
        Ok(outputs) => outputs?,
        Err(_) => {
            return Err(MediaConnectorError::VideoDecode(format!(
                "ffmpeg {VIDEO_COMMAND_TIMED_OUT} {:.3} seconds",
                timeout.as_secs_f64()
            )))
        }
    };
    drop(active_decode);

    let mut data = Vec::new();
    data.try_reserve(expected_bytes.saturating_add(selection.unique_count().saturating_mul(64)))
        .map_err(|e| {
            MediaConnectorError::VideoDecode(format!(
                "failed to reserve {expected_bytes} bytes for the decoded video frames: {e}"
            ))
        })?;
    let mut frames = Vec::with_capacity(selection.unique_count());
    for (stdout, run_frames) in outputs {
        let base = data.len();
        for mut frame in run_frames {
            frame.offset = frame.offset.checked_add(base).ok_or_else(|| {
                MediaConnectorError::VideoDecode("PPM frame offset overflow".to_string())
            })?;
            frames.push(frame);
        }
        data.extend_from_slice(&stdout);
    }
    let decoded_bytes = frames.iter().try_fold(0usize, |total, frame| {
        total.checked_add(frame.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM decoded byte size overflow".to_string())
        })
    })?;
    ensure_decoded_byte_limit(decoded_bytes)?;
    let frames = selection.expand(frames)?;
    Ok(DecodedRgbVideo::new(Bytes::from(data), frames))
}

fn parse_ffprobe_video_info(stdout: &[u8]) -> Result<ProbedVideoInfo, MediaConnectorError> {
    let probe: serde_json::Value = serde_json::from_slice(stdout).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("failed to parse ffprobe output: {error}"))
    })?;
    let video_stream = probe
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .and_then(|streams| streams.first());

    let width = video_stream
        .and_then(|stream| stream.get("width"))
        .and_then(json_uint::<u32>);
    let height = video_stream
        .and_then(|stream| stream.get("height"))
        .and_then(json_uint::<u32>);
    let stream_duration = video_stream
        .and_then(|stream| stream.get("duration"))
        .and_then(json_positive_f64);
    let stream_time_base_duration = video_stream.and_then(|stream| {
        let duration_ts = stream.get("duration_ts").and_then(json_positive_f64)?;
        let time_base = stream
            .get("time_base")
            .and_then(serde_json::Value::as_str)
            .and_then(parse_rational)?;
        let duration = duration_ts * time_base;
        (duration.is_finite() && duration > 0.0).then_some(duration)
    });
    let format_duration = probe
        .get("format")
        .and_then(|format| format.get("duration"))
        .and_then(json_positive_f64);
    let duration_seconds = stream_duration
        .or(stream_time_base_duration)
        .or(format_duration);

    // ffprobe reports an unknown rate as `0/0`, which parse_rational rejects.
    let frame_rate = |key: &str| {
        video_stream
            .and_then(|stream| stream.get(key))
            .and_then(serde_json::Value::as_str)
            .and_then(parse_rational)
    };
    let source_fps = frame_rate("avg_frame_rate").or_else(|| frame_rate("r_frame_rate"));
    // nb_frames is absent or `N/A` for many containers; the duration then sizes the stream.
    let nb_frames = video_stream
        .and_then(|stream| stream.get("nb_frames"))
        .and_then(json_uint::<usize>)
        .filter(|frames| *frames > 0);
    let frames_in = |duration: Option<f64>| {
        let frames = (duration? * source_fps?).round();
        (frames.is_finite() && frames >= 1.0).then_some(frames as usize)
    };
    let total_frames = nb_frames.or_else(|| frames_in(duration_seconds));
    // The engine's loader takes the container's duration before the stream's own.
    let container_frames = nb_frames.or_else(|| {
        frames_in(
            format_duration
                .or(stream_duration)
                .or(stream_time_base_duration),
        )
    });

    Ok(ProbedVideoInfo {
        width,
        height,
        duration_seconds,
        source_fps,
        total_frames,
        container_frames,
    })
}

fn json_uint<T: TryFrom<u64> + std::str::FromStr>(value: &serde_json::Value) -> Option<T> {
    value
        .as_u64()
        .and_then(|value| T::try_from(value).ok())
        .or_else(|| value.as_str()?.parse::<T>().ok())
}

fn json_positive_f64(value: &serde_json::Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
}

/// Parse an ffprobe `num/den` string (time base or frame rate) into a positive finite ratio.
fn parse_rational(value: &str) -> Option<f64> {
    let (numerator, denominator) = value.split_once('/')?;
    let numerator = numerator.parse::<f64>().ok()?;
    let denominator = denominator.parse::<f64>().ok()?;
    let ratio = numerator / denominator;
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

fn fps_filter_for_metadata(metadata: VideoMetadata, cfg: VideoFetchConfig) -> String {
    metadata
        .duration_seconds
        .and_then(|duration| fps_filter_for_duration(duration, cfg))
        .unwrap_or_else(|| format!("fps={}", cfg.sample_fps))
}

fn expected_sampled_frame_count(metadata: VideoMetadata, cfg: VideoFetchConfig) -> usize {
    if let Some(duration) = metadata.duration_seconds {
        if duration.is_finite() && duration > 0.0 {
            return (duration * cfg.sample_fps)
                .round()
                .clamp(cfg.min_frames as f64, cfg.max_frames as f64) as usize;
        }
    }
    cfg.max_frames
}

fn effective_sample_fps(duration_seconds: Option<f64>, cfg: VideoFetchConfig) -> f64 {
    duration_seconds
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .map(|duration| {
            let target_frames = (duration * cfg.sample_fps)
                .round()
                .clamp(cfg.min_frames as f64, cfg.max_frames as f64);
            target_frames / duration
        })
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .unwrap_or(cfg.sample_fps)
}

/// Past this many distinct frames the selection is described by a fixed-size
/// spread expression (plus at most [`FFMPEG_SPREAD_EXTRA_TERMS`] explicit
/// frames) when one reproduces it, instead of a list that grows with the clip:
/// ffmpeg 5.1 refuses a list of hundreds of terms (a 451-term list fails to
/// parse on 5.1.9; 8.0 takes it). A selection no spread describes stays a
/// list past the cutoff and depends on the ffmpeg build.
const FFMPEG_MAX_SELECT_TERMS: usize = 100;
/// Explicit frames a described selection may add to its spread formula (a
/// rate-based selection ends on the clip's last frame, one past its spread).
const FFMPEG_SPREAD_EXTRA_TERMS: usize = 8;

/// What the stream's visible frame count makes of a loader-following
/// selection ([`FrameSelection::sized_to_visible`]).
#[derive(Debug, PartialEq)]
enum Resized {
    /// Nothing changes: the picks stand, or the sampling is rate-based.
    Unchanged,
    /// The family's rule picks no frame of the visible clip of `total_frames`.
    Empty { total_frames: usize },
    /// The selection over the visible frames.
    Selection(FrameSelection),
}

/// Exact source frames for an ffmpeg decode, sampled the way the OpenCV path samples.
#[derive(Debug, Clone, PartialEq)]
struct FrameSelection {
    source_fps: f64,
    /// Frames in the source, needed to state the selection as a formula.
    total_frames: usize,
    /// Source index per output frame, duplicates included.
    frame_indices: Vec<usize>,
    /// Distinct indices in stream order, each with its repeat count.
    unique_frames: Vec<(usize, usize)>,
}

impl FrameSelection {
    /// `None` unless ffprobe reported a frame rate and, for the rate-based
    /// samplings, a frame count. A rule that follows the engine's loader reads
    /// the container instead: the frames it claims, cut down to the stream's
    /// own length where the container runs longer, and, for the generic
    /// loader, the first frame alone when the container claims none; `None`
    /// as well when the rate walk picks nothing, which its decode refuses
    /// beforehand ([`refused_by_the_familys_rule`]).
    fn from_metadata(metadata: VideoMetadata, cfg: VideoFetchConfig) -> Option<Self> {
        let source_fps = metadata.source_fps?;
        let (total_frames, frame_indices) = if cfg.sampling.follows_the_loader() {
            let claimed = metadata.container_frames.unwrap_or(0);
            let visible = metadata.total_frames.unwrap_or(claimed);
            loader_frames(claimed, visible, source_fps, cfg)
        } else {
            let total_frames = metadata.total_frames.filter(|total| *total > 0)?;
            (
                total_frames,
                sampled_frame_indices(total_frames, source_fps, cfg),
            )
        };
        if frame_indices.is_empty() {
            return None;
        }
        Some(Self::new(source_fps, total_frames, frame_indices))
    }

    fn new(source_fps: f64, total_frames: usize, frame_indices: Vec<usize>) -> Self {
        let unique_frames = counted_frame_indices(&frame_indices);
        Self {
            source_fps,
            total_frames,
            frame_indices,
            unique_frames,
        }
    }

    /// The selection once the stream turns out to hold `visible` frames:
    /// unchanged when that changes nothing or the sampling is rate-based;
    /// empty when the rate walk picks no frame of the visible clip (the
    /// engine's loader hands its processor none either, so the caller refuses
    /// as it would have before any decode instead of resampling by rate).
    fn sized_to_visible(&self, visible: usize, cfg: VideoFetchConfig) -> Resized {
        if !cfg.sampling.follows_the_loader() {
            return Resized::Unchanged;
        }
        let (total_frames, frame_indices) =
            loader_frames(self.total_frames, visible, self.source_fps, cfg);
        if frame_indices.is_empty() {
            // A probe that decoded no frame at all says nothing about the clip's length: the
            // decode goes on as before and reports its own errors; only a visible clip the
            // rate walk picks nothing of is empty.
            return if visible > 0 && matches!(cfg.sampling, FrameSampling::RateWalk { .. }) {
                Resized::Empty { total_frames }
            } else {
                Resized::Unchanged
            };
        }
        if frame_indices == self.frame_indices {
            return Resized::Unchanged;
        }
        Resized::Selection(Self::new(self.source_fps, total_frames, frame_indices))
    }

    fn unique_count(&self) -> usize {
        self.unique_frames.len()
    }

    /// Source frames the sequential decode runs through: the first frame to
    /// the last pick.
    fn sequential_frames(&self) -> usize {
        self.unique_frames
            .last()
            .map_or(0, |(index, _)| index.saturating_add(1))
    }

    /// The distinct source indices, ascending.
    fn unique_indices(&self) -> Vec<usize> {
        self.unique_frames.iter().map(|(index, _)| *index).collect()
    }

    /// `select` over the distinct indices; `\,` keeps the filtergraph parser from splitting.
    ///
    /// Anything over a minute or two would be a list of hundreds of terms, so
    /// those are described instead of enumerated where a spread formula
    /// reproduces them exactly.
    fn select_filter(&self) -> String {
        if self.unique_frames.len() > FFMPEG_MAX_SELECT_TERMS {
            if let Some(filter) = self.spread_select_filter() {
                return filter;
            }
        }
        let terms: Vec<String> = self
            .unique_frames
            .iter()
            .map(|(idx, _)| format!("eq(n\\,{idx})"))
            .collect();
        format!("select='{}'", terms.join("+"))
    }

    /// The same frames as a fixed-size expression.
    ///
    /// `None` unless it picks out exactly the selection it is standing in for,
    /// so a selection it cannot describe still gets the explicit list and the
    /// caller's existing fallback. Two spreads are described: the floored one
    /// (`Even`) and the nearest-frame one (`EvenRounded`). The connector
    /// rounds the nearest frame's ties to even, as the reference does, where
    /// ffmpeg's `round` is half away from zero, and a tie whose floor is even
    /// is common (about one clip in five between 101 and 767 picks), so the
    /// nearest-frame expression spells ties-to-even out of `floor`, `gt`, `eq`
    /// and `mod`: `floor(x) + (frac > 0.5) + (frac == 0.5 and floor(x) odd)`.
    /// Its position is `step * (last / denom)`, the picker's own arithmetic
    /// (`i * step` with the stride rounded once, as the reference's linspace
    /// computes it): `(step * last) / denom` lands on the other side of a tie
    /// for some steps, and ffmpeg evaluates in the same doubles.
    fn spread_select_filter(&self) -> Option<String> {
        let unique: Vec<usize> = self.unique_frames.iter().map(|(index, _)| *index).collect();
        // The picker's own spread (its steps over the whole stream), exact or
        // with a few explicit frames beyond it.
        let last = self.total_frames.checked_sub(1).filter(|last| *last > 0)?;
        let denom = self
            .frame_indices
            .len()
            .checked_sub(1)
            .filter(|denom| *denom > 0)?;
        let floored = |step: f64| (step * last as f64 / denom as f64).floor() as usize;
        let stride = last as f64 / denom as f64;
        let nearest_to_even = |step: f64| (step * stride).round_ties_even() as usize;
        let floored_expr = format!("eq(n\\,floor(round(n*{denom}/{last})*{last}/{denom}))");
        let x = format!("round(n*{denom}/{last})*({last}/{denom})");
        let nearest_expr = format!(
            "eq(n\\,floor({x})+gt({x}-floor({x})\\,0.5)+eq({x}-floor({x})\\,0.5)*mod(floor({x})\\,2))"
        );
        let floored_extra = spread_misses(&unique, last, denom, floored);
        let nearest_extra = spread_misses(&unique, last, denom, nearest_to_even);
        let described = match (floored_extra, nearest_extra) {
            (Some(extra), _) if extra.is_empty() => Some((floored_expr, extra)),
            (_, Some(extra)) if extra.is_empty() => Some((nearest_expr, extra)),
            (Some(extra), _) => Some((floored_expr, extra)),
            (_, Some(extra)) => Some((nearest_expr, extra)),
            (None, None) => None,
        };
        // Else a selection that is an even spread of its own distinct frames
        // plus a few trailing frames: a rate-based selection ends on the
        // clip's last frame, one stride short of its spread. The spread is
        // bounded to its own last frame, so no frame between it and the
        // trailing ones is picked up.
        let described = described.or_else(|| {
            (1..=FFMPEG_SPREAD_EXTRA_TERMS).find_map(|drop| {
                let kept = unique.len().checked_sub(drop).filter(|kept| *kept > 2)?;
                let (own_last, own_denom) = (unique[kept - 1], kept - 1);
                let own_floored =
                    |step: f64| (step * own_last as f64 / own_denom as f64).floor() as usize;
                let extra = spread_misses(&unique[..kept], own_last, own_denom, own_floored)?;
                extra.is_empty().then(|| {
                    (
                        format!(
                            "eq(n\\,floor(round(n*{own_denom}/{own_last})*{own_last}/{own_denom}))*lte(n\\,{own_last})"
                        ),
                        unique[kept..].to_vec(),
                    )
                })
            })
        });
        let (expr, extra) = described?;
        let mut filter = format!("select='{expr}");
        for index in extra {
            filter.push_str(&format!("+eq(n\\,{index})"));
        }
        filter.push('\'');
        Some(filter)
    }

    /// Repeat each distinct decoded frame so the result lines up with `frame_indices`.
    fn expand<T: Clone>(&self, frames: Vec<T>) -> Result<Vec<T>, MediaConnectorError> {
        if frames.len() != self.unique_frames.len() {
            return Err(MediaConnectorError::VideoDecode(format!(
                "ffmpeg produced {} selected frames, expected {}",
                frames.len(),
                self.unique_frames.len()
            )));
        }
        let mut expanded = Vec::with_capacity(self.frame_indices.len());
        for (frame, &(_, repeat)) in frames.into_iter().zip(&self.unique_frames) {
            expanded.extend(std::iter::repeat_n(frame, repeat));
        }
        Ok(expanded)
    }

    fn sampling_info(&self) -> VideoSamplingInfo {
        VideoSamplingInfo {
            source_fps: self.source_fps,
            frame_indices: self.frame_indices.clone(),
        }
    }
}

/// The frames of `selected` (ascending) that the spread
/// `eq(n, frame_at(round(n * denom / last)))` over the stream misses, when it
/// misses at most [`FFMPEG_SPREAD_EXTRA_TERMS`] of them and picks no frame
/// outside `selected`; `None` otherwise. Empty when the spread is the selection.
fn spread_misses(
    selected: &[usize],
    last: usize,
    denom: usize,
    frame_at: impl Fn(f64) -> usize,
) -> Option<Vec<usize>> {
    let step_of = |index: usize| (index as f64 * denom as f64 / last as f64).round();
    // A fixed point is by definition something the formula produces, and the
    // formula produces one frame per step, so the candidates are counted by
    // the frames asked for rather than by the frames the file claims to hold.
    // Ascending, so the last one kept is enough to skip a repeat.
    let mut described: Vec<usize> = Vec::with_capacity(selected.len());
    for step in 0..=denom {
        let index = frame_at(step as f64);
        if described.last() != Some(&index) && frame_at(step_of(index)) == index {
            described.push(index);
        }
    }
    // Every described frame must be selected; the selected frames the spread
    // misses (both lists ascending) become the explicit terms.
    let mut extra = Vec::new();
    let mut described = described.iter().peekable();
    for index in selected {
        match described.peek() {
            Some(next) if *next == index => {
                described.next();
            }
            Some(next) if *next < index => return None,
            _ => extra.push(*index),
        }
    }
    if described.next().is_some() || extra.len() > FFMPEG_SPREAD_EXTRA_TERMS {
        return None;
    }
    Some(extra)
}

/// How the decoded frames become RGB, appended to every frame filter.
///
/// libswscale converts 4:2:0 video to 24-bit RGB with its generic table
/// converter but to 32-bit RGB with its SIMD kernels, and the two round
/// differently: up to three levels apart on most pixels of every frame. The
/// engine's own video loader (OpenCV) gets the SIMD kernel, so the frames
/// are converted to RGBA first and the padding byte is dropped afterwards,
/// which is exact. Asking for rgb24 outright would hand the pipeline the
/// other converter, and the model would see every clip slightly differently
/// from the way the engine's loader shows it.
const RGB_CONVERSION: &str = "format=rgba,format=rgb24";

/// Output-side ffmpeg arguments choosing which decoded frames to emit.
struct FfmpegFrameArgs {
    filter: String,
    frames: String,
    /// Keeps the selected frames' timestamps instead of padding to a constant rate.
    sync: Option<[&'static str; 2]>,
}

impl FfmpegFrameArgs {
    async fn selected(selection: &FrameSelection) -> Self {
        Self {
            filter: selection.select_filter(),
            frames: selection.unique_count().to_string(),
            sync: Some(ffmpeg_passthrough_flag().await),
        }
    }

    fn resampled(fps_filter: String, cfg: VideoFetchConfig) -> Self {
        Self {
            filter: fps_filter,
            frames: cfg.max_frames.to_string(),
            sync: None,
        }
    }

    async fn for_metadata(
        selection: Option<&FrameSelection>,
        metadata: VideoMetadata,
        cfg: VideoFetchConfig,
    ) -> Self {
        match selection {
            Some(selection) => Self::selected(selection).await,
            None => Self::resampled(fps_filter_for_metadata(metadata, cfg), cfg),
        }
    }

    fn apply(&self, command: &mut Command) {
        let filter = format!("{},{RGB_CONVERSION}", self.filter);
        command.args(["-vf", &filter, "-frames:v", &self.frames]);
        if let Some(sync) = self.sync {
            command.args(sync);
        }
    }
}

/// An ffmpeg decode command whose decoder threads stay within the shared
/// budget; the caller appends the input path.
fn ffmpeg_decode_command(threads: i32, autorotate: bool) -> Command {
    ffmpeg_decode_command_from(threads, autorotate, None)
}

/// An ffmpeg decode command that enters the input at `seek` seconds from the
/// container's start (an input seek: the stream is entered at the keyframe
/// before that position and decoded from there) and keeps the stream's own
/// timestamps, so the frames can be named by them; the caller appends the
/// input path.
fn ffmpeg_seek_decode_command(threads: i32, seek: &str) -> Command {
    ffmpeg_decode_command_from(threads, true, Some(seek))
}

/// One run of a seek plan: the stream entered at the segment's keyframe,
/// trimmed right after its last pick and the picks named by timestamp, as
/// PPM frames on standard output under `output_limit` bytes.
fn ffmpeg_seek_run_command(
    input_path: &Path,
    segment: &SeekSegment,
    output_limit: usize,
    passthrough: [&'static str; 2],
) -> Command {
    let mut command = ffmpeg_seek_decode_command(1, &segment.seek_seconds);
    command.arg(input_path);
    let filter = format!("{},{RGB_CONVERSION}", segment.frame_filter());
    command.args(["-vf", &filter, "-frames:v", &segment.pts.len().to_string()]);
    command.args(passthrough);
    command.args([
        "-fs",
        &output_limit.to_string(),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    command
}

fn ffmpeg_decode_command_from(threads: i32, autorotate: bool, seek: Option<&str>) -> Command {
    let threads = threads.to_string();
    let mut command = Command::new("ffmpeg");
    command.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        &threads,
    ]);
    if !autorotate {
        command.arg("-noautorotate");
    }
    if let Some(seek) = seek {
        command.args(["-ss", seek, "-copyts"]);
    }
    command.arg("-i");
    command
}

const FPS_MODE_PASSTHROUGH: [&str; 2] = ["-fps_mode", "passthrough"];
const VSYNC_PASSTHROUGH: [&str; 2] = ["-vsync", "0"];

/// Probe `ffmpeg -version` once per process; the binary on PATH does not change underneath.
async fn ffmpeg_passthrough_flag() -> [&'static str; 2] {
    if let Some(flag) = FFMPEG_PASSTHROUGH_FLAG.get() {
        return *flag;
    }
    let mut command = Command::new("ffmpeg");
    command.arg("-version");
    let flag = match run_video_command_output(command, "ffmpeg").await {
        Ok(output) => passthrough_flag_for_version(&String::from_utf8_lossy(&output.stdout)),
        Err(_) => VSYNC_PASSTHROUGH,
    };
    *FFMPEG_PASSTHROUGH_FLAG.get_or_init(|| flag)
}

/// ffmpeg 5.1 replaced `-vsync 0` with `-fps_mode passthrough`, which older builds reject.
fn passthrough_flag_for_version(version_output: &str) -> [&'static str; 2] {
    match ffmpeg_version(version_output) {
        Some(version) if version >= (5, 1) => FPS_MODE_PASSTHROUGH,
        _ => VSYNC_PASSTHROUGH,
    }
}

/// `major.minor` from the first line of `ffmpeg -version`; git snapshots carry no such number.
fn ffmpeg_version(version_output: &str) -> Option<(u32, u32)> {
    let (_, version) = version_output.lines().next()?.split_once("version ")?;
    let (major, rest) = version.trim_start_matches('n').split_once('.')?;
    let minor = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn fps_filter_for_duration(duration: f64, cfg: VideoFetchConfig) -> Option<String> {
    if !duration.is_finite() || duration <= 0.0 {
        return None;
    }
    let target_frames = (duration * cfg.sample_fps)
        .round()
        .clamp(cfg.min_frames as f64, cfg.max_frames as f64);
    let fps = (target_frames / duration).max(f64::EPSILON);
    Some(format!("fps={fps:.6}"))
}

async fn sampling_filter_for_video(input_path: &Path, cfg: VideoFetchConfig) -> (String, f64) {
    if let Ok(duration) = probe_video_duration_seconds(input_path).await {
        if let Some(filter) = fps_filter_for_duration(duration, cfg) {
            return (filter, effective_sample_fps(Some(duration), cfg));
        }
    }

    (format!("fps={}", cfg.sample_fps), cfg.sample_fps)
}

async fn probe_video_duration_seconds(input_path: &Path) -> Result<f64, MediaConnectorError> {
    match probe_video_info(input_path).await {
        Ok(ProbedVideoInfo {
            duration_seconds: Some(duration),
            ..
        }) => Ok(duration),
        Ok(_) | Err(_) => probe_video_duration_seconds_with_ffmpeg(input_path).await,
    }
}

async fn probe_video_duration_seconds_with_ffmpeg(
    input_path: &Path,
) -> Result<f64, MediaConnectorError> {
    let mut command = Command::new("ffmpeg");
    command
        .args(["-hide_banner", "-nostdin", "-i"])
        .arg(input_path);
    let output = run_video_command_output(command, "ffmpeg").await?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_ffmpeg_duration_seconds(&stderr).ok_or_else(|| {
        MediaConnectorError::VideoDecode("failed to parse ffmpeg duration".to_string())
    })
}

fn parse_ffmpeg_duration_seconds(stderr: &str) -> Option<f64> {
    let marker = "Duration:";
    let start = stderr.find(marker)? + marker.len();
    let duration = stderr[start..].trim_start().split(',').next()?.trim();
    let mut parts = duration.split(':');
    let hours = parts.next()?.parse::<f64>().ok()?;
    let minutes = parts.next()?.parse::<f64>().ok()?;
    let seconds = parts.next()?.parse::<f64>().ok()?;
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

fn split_png_stream(bytes: &[u8]) -> Result<Vec<&[u8]>, MediaConnectorError> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const IEND: &[u8; 4] = b"IEND";

    let mut frames = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(rel_start) = bytes[pos..]
            .windows(PNG_SIG.len())
            .position(|w| w == PNG_SIG)
        else {
            break;
        };
        let start = pos + rel_start;
        let mut cursor = start + PNG_SIG.len();

        loop {
            let remaining = bytes.len() - cursor;
            if remaining < 12 {
                return Err(MediaConnectorError::VideoDecode(
                    "truncated PNG frame in ffmpeg output".to_string(),
                ));
            }
            let mut len_bytes = [0_u8; 4];
            len_bytes.copy_from_slice(&bytes[cursor..cursor + 4]);
            let len = u32::from_be_bytes(len_bytes) as usize;
            let chunk_type = &bytes[cursor + 4..cursor + 8];
            if remaining - 12 < len {
                return Err(MediaConnectorError::VideoDecode(
                    "truncated PNG chunk in ffmpeg output".to_string(),
                ));
            }
            cursor += 12 + len;
            if chunk_type == IEND {
                frames.push(&bytes[start..cursor]);
                pos = cursor;
                break;
            }
        }
    }

    Ok(frames)
}

#[cfg(test)]
fn parse_ppm_stream(bytes: &[u8]) -> Result<Vec<image::DynamicImage>, MediaConnectorError> {
    let layouts = parse_ppm_frame_layout(bytes)?;
    let mut frames = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let end = layout.offset.checked_add(layout.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM frame size overflow".to_string())
        })?;
        let image = image::RgbImage::from_raw(
            layout.width,
            layout.height,
            bytes[layout.offset..end].to_vec(),
        )
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "failed to build RGB frame from {} bytes for {}x{} video",
                layout.len, layout.width, layout.height
            ))
        })?;
        frames.push(image::DynamicImage::ImageRgb8(image));
    }
    Ok(frames)
}

fn parse_ppm_rgb_video(bytes: Bytes) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let layouts = parse_ppm_frame_layout(&bytes)?;
    let decoded_bytes = layouts.iter().try_fold(0usize, |total, frame| {
        total.checked_add(frame.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM decoded byte size overflow".to_string())
        })
    })?;
    ensure_decoded_byte_limit(decoded_bytes)?;
    Ok(DecodedRgbVideo::new(bytes, layouts))
}

fn parse_ppm_frame_layout(bytes: &[u8]) -> Result<Vec<DecodedRgbFrame>, MediaConnectorError> {
    let mut frames = Vec::new();
    let mut pos = 0;

    while pos < bytes.len() {
        skip_ppm_whitespace_and_comments(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }

        let magic = read_ppm_token(bytes, &mut pos)?.ok_or_else(|| {
            MediaConnectorError::VideoDecode("truncated PPM frame header".to_string())
        })?;
        if magic != b"P6" {
            return Err(MediaConnectorError::VideoDecode(format!(
                "unsupported PPM magic: {}",
                String::from_utf8_lossy(magic)
            )));
        }
        let width = parse_ppm_u32(bytes, &mut pos, "width")?;
        let height = parse_ppm_u32(bytes, &mut pos, "height")?;
        let max_value = parse_ppm_u32(bytes, &mut pos, "max value")?;
        if width == 0 || height == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "PPM frame dimensions must be non-zero".to_string(),
            ));
        }
        if max_value != 255 {
            return Err(MediaConnectorError::VideoDecode(format!(
                "unsupported PPM max value: {max_value}"
            )));
        }
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err(MediaConnectorError::VideoDecode(
                "PPM header is not followed by pixel data".to_string(),
            ));
        }
        pos += 1;

        let frame_size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| {
                MediaConnectorError::VideoDecode(format!(
                    "PPM frame dimensions are too large: {width}x{height}"
                ))
            })?;
        let end = pos.checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM frame size overflow".to_string())
        })?;
        if end > bytes.len() {
            return Err(MediaConnectorError::VideoDecode(
                "truncated PPM frame pixel data".to_string(),
            ));
        }
        frames.push(DecodedRgbFrame {
            width,
            height,
            offset: pos,
            len: frame_size,
        });
        pos = end;
    }

    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }

    Ok(frames)
}

fn rawvideo_frame_size(width: u32, height: u32) -> Result<usize, MediaConnectorError> {
    let frame_size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "video frame dimensions are too large: {width}x{height}"
            ))
        })?;
    if frame_size == 0 {
        return Err(MediaConnectorError::VideoDecode(
            "video frame dimensions must be non-zero".to_string(),
        ));
    }
    Ok(frame_size)
}

fn parse_ppm_u32(bytes: &[u8], pos: &mut usize, field: &str) -> Result<u32, MediaConnectorError> {
    let token = read_ppm_token(bytes, pos)?
        .ok_or_else(|| MediaConnectorError::VideoDecode(format!("truncated PPM {field} header")))?;
    std::str::from_utf8(token)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "invalid PPM {field}: {}",
                String::from_utf8_lossy(token)
            ))
        })
}

fn read_ppm_token<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
) -> Result<Option<&'a [u8]>, MediaConnectorError> {
    skip_ppm_whitespace_and_comments(bytes, pos);
    if *pos >= bytes.len() {
        return Ok(None);
    }

    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        if bytes[*pos] == b'#' {
            return Err(MediaConnectorError::VideoDecode(
                "unexpected PPM comment inside token".to_string(),
            ));
        }
        *pos += 1;
    }
    Ok(Some(&bytes[start..*pos]))
}

fn skip_ppm_whitespace_and_comments(bytes: &[u8], pos: &mut usize) {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    /// Where the tools are installed: clips written by the encoder at several
    /// frame rates and lengths, read through the container tables, equal the
    /// probe tool's own report field by field (the numbers the frame
    /// selection and the clip's sample rate are built from).
    #[test]
    fn container_tables_agree_with_the_probe_tool() {
        use std::process::Command;
        let have = |tool: &str| {
            Command::new(tool)
                .arg("-version")
                .output()
                .map(|out| out.status.success())
                .unwrap_or(false)
        };
        if !have("ffmpeg") || !have("ffprobe") {
            // Without the tools there is nothing to agree with; the unit tests
            // on synthetic containers still run.
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let cases = [
            ("24", "1", "mp4"),
            ("30000/1001", "2", "mp4"),
            ("25", "3", "mov"),
            ("60", "1", "mp4"),
            ("24000/1001", "2", "mp4"),
        ];
        for (rate, seconds, container) in cases {
            let path = dir.path().join(format!(
                "clip_{}_{seconds}.{container}",
                rate.replace('/', "_")
            ));
            // A codec every ffmpeg build carries; the tables under test are
            // the container's, whichever codec fills them.
            let encoded = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                ])
                .arg(format!("testsrc=size=64x48:rate={rate}:duration={seconds}"))
                .args(["-pix_fmt", "yuv420p", "-c:v", "mpeg4"])
                .arg(&path)
                .output()
                .expect("ffmpeg runs");
            assert!(
                encoded.status.success(),
                "ffmpeg wrote {path:?}: {}",
                String::from_utf8_lossy(&encoded.stderr)
            );
            let container_info = crate::mp4_metadata::read(&path)
                .expect("readable")
                .unwrap_or_else(|| panic!("{path:?} not accepted by the container reader"));
            let output = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,duration,duration_ts,time_base,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
                    "-of",
                    "json",
                ])
                .arg(&path)
                .output()
                .expect("ffprobe runs");
            assert!(output.status.success());
            let probed = parse_ffprobe_video_info(&output.stdout).expect("probe parses");
            assert_eq!(
                super::probed_from_container(&container_info),
                probed,
                "{rate} fps, {seconds} s, {container}"
            );
        }
    }

    /// The engine's frame budget replaces only the loader-style budget: the
    /// rate-based samplers keep their rule, `0` means every frame, `None`
    /// changes nothing.
    #[test]
    fn frame_budget_applies_to_the_loader_style_sampler_only() {
        let loader = FrameSampling::UpTo { max_frames: 32 };
        assert_eq!(
            loader.with_frame_budget(Some(16)),
            FrameSampling::UpTo { max_frames: 16 }
        );
        assert_eq!(
            loader.with_frame_budget(Some(0)),
            FrameSampling::UpTo {
                max_frames: usize::MAX
            }
        );
        assert_eq!(loader.with_frame_budget(None), loader);
        assert_eq!(
            FrameSampling::Even.with_frame_budget(Some(16)),
            FrameSampling::Even
        );
        assert_eq!(
            FrameSampling::Interval.with_frame_budget(Some(16)),
            FrameSampling::Interval
        );
        // A 50-frame clip under a budget of 16 is sampled like the loader does.
        let cfg = VideoFetchConfig {
            sampling: loader.with_frame_budget(Some(16)),
            ..VideoFetchConfig::default()
        };
        assert_eq!(super::sampled_frame_indices(50, 10.0, cfg).len(), 16);
        let cfg = VideoFetchConfig {
            sampling: loader.with_frame_budget(Some(0)),
            ..VideoFetchConfig::default()
        };
        assert_eq!(super::sampled_frame_indices(50, 10.0, cfg).len(), 50);
    }

    use bytes::Bytes;
    use futures::stream;

    use super::{
        checked_payload_length, collect_http_body_with_limit, decode_base64_with_limit,
        decoder_unavailable, effective_sample_fps, ensure_input_byte_limit,
        expected_sampled_frame_count, fallback_failed, fps_filter_for_metadata,
        parse_ffmpeg_duration_seconds, parse_ffprobe_video_info, parse_ppm_stream,
        read_file_with_limit, run_video_command_output, split_png_stream, video_metadata_from,
        video_temp_suffix, write_temp_video_file, FrameSampling, MediaConnector,
        MediaConnectorConfig, MediaConnectorError, MediaSource, ProbedVideoInfo, VideoFetchConfig,
        VideoMetadata,
    };
    use crate::error::MediaFault;

    const TINY_PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 4,
        0, 0, 0, 181, 28, 12, 2, 0, 0, 0, 11, 73, 68, 65, 84, 120, 218, 99, 96, 96, 0, 0, 0, 3, 0,
        1, 43, 9, 141, 84, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];

    #[test]
    fn splits_concatenated_png_stream() {
        let mut stream = Vec::new();
        stream.extend_from_slice(TINY_PNG);
        stream.extend_from_slice(TINY_PNG);

        let frames = match split_png_stream(&stream) {
            Ok(frames) => frames,
            Err(err) => panic!("split png stream failed: {err}"),
        };
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], TINY_PNG);
        assert_eq!(frames[1], TINY_PNG);
    }

    #[test]
    fn parses_ffmpeg_duration() {
        let stderr = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':\n  Duration: 00:01:23.45, start: 0.000000, bitrate: 123 kb/s";
        assert_eq!(parse_ffmpeg_duration_seconds(stderr), Some(83.45));
    }

    /// A probe that states no size (ffprobe's `0x0` for a stream whose codec
    /// parameters it could not find) is kept as stated, unsized, with the
    /// frames and duration it did state; a sized probe is not unsized.
    #[test]
    fn ffprobe_metadata_keeps_a_zero_size_as_unsized() {
        let probed = |width, height| ProbedVideoInfo {
            width: Some(width),
            height: Some(height),
            duration_seconds: Some(1.0),
            source_fps: Some(30.0),
            total_frames: Some(30),
            container_frames: Some(30),
        };
        for (width, height) in [(0, 48), (64, 0), (0, 0)] {
            let metadata =
                video_metadata_from(probed(width, height), false).expect("a zero size is kept");
            assert!(metadata.is_unsized(), "{width}x{height}");
            assert_eq!((metadata.width, metadata.height), (width, height));
            assert_eq!(metadata.total_frames, Some(30));
            assert_eq!(metadata.duration_seconds, Some(1.0));
        }
        let sized = video_metadata_from(probed(64, 48), false).expect("a sized probe");
        assert!(!sized.is_unsized());
    }

    #[test]
    fn ffprobe_metadata_prefers_short_video_stream_over_long_container() {
        let output = br#"{
            "streams": [{
                "width": 320,
                "height": 240,
                "duration": "1.000000",
                "duration_ts": 30,
                "time_base": "1/30"
            }],
            "format": {"duration": "120.000000"}
        }"#;
        let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
        assert_eq!(info.duration_seconds, Some(1.0));

        let cfg = VideoFetchConfig {
            min_frames: 4,
            max_frames: 8,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
        };
        let metadata = VideoMetadata {
            width: info.width.expect("video width"),
            height: info.height.expect("video height"),
            duration_seconds: info.duration_seconds,
            source_fps: info.source_fps,
            total_frames: info.total_frames,
            container_frames: info.container_frames,
            from_container: false,
        };
        assert_eq!(expected_sampled_frame_count(metadata, cfg), 4);
        assert_eq!(fps_filter_for_metadata(metadata, cfg), "fps=4.000000");
    }

    #[test]
    fn ffprobe_metadata_uses_stream_time_base_before_container_duration() {
        let output = br#"{
            "streams": [{
                "width": "640",
                "height": "360",
                "duration": "N/A",
                "duration_ts": 45,
                "time_base": "1/30"
            }],
            "format": {"duration": "90.000000"}
        }"#;
        let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
        assert_eq!(info.width, Some(640));
        assert_eq!(info.height, Some(360));
        assert_eq!(info.duration_seconds, Some(1.5));
    }

    #[test]
    fn detects_video_temp_suffix_from_container_header() {
        let mut mp4 = vec![0; 12];
        mp4[4..8].copy_from_slice(b"ftyp");
        assert_eq!(video_temp_suffix(&mp4), ".mp4");
        assert_eq!(video_temp_suffix(&[0x1a, 0x45, 0xdf, 0xa3]), ".webm");
        assert_eq!(video_temp_suffix(b"RIFF....AVI "), ".avi");
        assert_eq!(video_temp_suffix(b"OggS"), ".ogv");
        assert_eq!(video_temp_suffix(&[0x00, 0x00, 0x01, 0xba]), ".mpg");
        assert_eq!(video_temp_suffix(b"unknown"), ".video");
    }

    /// The scratch file a decoder reads from is this process's own: in a
    /// directory that is not there (or not writable) the error is this
    /// process's fault, whatever bytes the request sent; the same bytes in a
    /// writable directory are written as they are.
    #[test]
    fn a_scratch_file_that_cannot_be_written_is_our_fault() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let bytes = b"not a video, never decoded";
        let written = write_temp_video_file(dir.path(), bytes).expect("a writable dir");
        assert_eq!(
            std::fs::read(written.path()).expect("the scratch file"),
            bytes
        );
        let missing = dir.path().join("missing");
        let error = write_temp_video_file(&missing, bytes).expect_err("a dir that is not there");
        assert!(matches!(error, MediaConnectorError::DecodeIo(_)), "{error}");
        assert_eq!(error.fault(), MediaFault::Internal);
    }

    /// A decode whose fallback failed too is judged by the fallback: on this
    /// process's own I/O it stays this process's fault, with both decoders'
    /// words kept; on the media it is the media's; a fallback that could not
    /// start judged nothing, so the first decoder's verdict on the clip
    /// stands and a corrupt clip stays the request's fault on a worker
    /// without the fallback decoder.
    #[test]
    fn a_failed_fallback_keeps_an_internal_origin() {
        let message = "first decoder failed: bad frame; fallback failed: no space left on device";
        let bad_frame = || MediaConnectorError::VideoDecode("bad frame".to_string());
        let ours = fallback_failed(
            bad_frame(),
            MediaConnectorError::DecodeIo(std::io::Error::other("no space left on device")),
            message.to_string(),
        );
        assert_eq!(ours.fault(), MediaFault::Internal);
        assert!(ours.to_string().contains(message), "{ours}");
        let theirs = fallback_failed(
            MediaConnectorError::DecodeIo(std::io::Error::other("broken pipe")),
            MediaConnectorError::VideoDecode("no video stream".to_string()),
            message.to_string(),
        );
        assert_eq!(theirs.fault(), MediaFault::Client);
        assert!(
            matches!(theirs, MediaConnectorError::VideoDecode(_)),
            "{theirs}"
        );
        let judged_by_first = fallback_failed(
            bad_frame(),
            decoder_unavailable("ffmpeg executable not found".to_string()),
            message.to_string(),
        );
        assert_eq!(judged_by_first.fault(), MediaFault::Client);
        assert!(
            matches!(judged_by_first, MediaConnectorError::VideoDecode(_)),
            "{judged_by_first}"
        );
    }

    /// A decoder this process cannot start is this process's fault, not the
    /// media's, whatever clip the request sent: the executable is not there,
    /// or is there but cannot be run; so is a backend this build does not
    /// have. The operator's words stay on the error.
    #[tokio::test]
    async fn a_decoder_that_cannot_start_is_our_fault() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let missing = dir.path().join("ffprobe");
        let error = run_video_command_output(tokio::process::Command::new(&missing), "ffprobe")
            .await
            .expect_err("a decoder that is not there");
        assert!(
            matches!(&error, MediaConnectorError::DecoderUnavailable(io) if io.kind() == std::io::ErrorKind::NotFound),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Internal);
        assert!(
            error
                .to_string()
                .contains("ffprobe executable not found; install ffprobe"),
            "{error}"
        );

        let not_executable = dir.path().join("ffmpeg");
        std::fs::write(&not_executable, b"not a program").expect("a plain file");
        let error =
            run_video_command_output(tokio::process::Command::new(&not_executable), "ffmpeg")
                .await
                .expect_err("a decoder that cannot be run");
        assert!(
            matches!(&error, MediaConnectorError::DecoderUnavailable(io) if io.kind() == std::io::ErrorKind::PermissionDenied),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Internal);
        assert!(
            error.to_string().contains("ffmpeg could not be started"),
            "{error}"
        );

        let backend = decoder_unavailable(
            "unsupported SMG_VIDEO_DECODE_BACKEND=gstreamer; expected auto, opencv, or ffmpeg"
                .to_string(),
        );
        assert_eq!(backend.fault(), MediaFault::Internal);
        assert!(
            matches!(&backend, MediaConnectorError::DecoderUnavailable(_)),
            "{backend}"
        );
        assert!(backend.to_string().contains("gstreamer"), "{backend}");
    }

    #[test]
    fn parses_concatenated_ppm_stream() {
        let stream = b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06P6\n# comment\n1 2\n255\n\x07\x08\x09\x0a\x0b\x0c";

        let frames = match parse_ppm_stream(stream) {
            Ok(frames) => frames,
            Err(err) => panic!("parse ppm stream failed: {err}"),
        };
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].width(), 2);
        assert_eq!(frames[0].height(), 1);
        assert_eq!(frames[1].width(), 1);
        assert_eq!(frames[1].height(), 2);
    }

    #[test]
    fn effective_sample_fps_tracks_min_and_max_frame_clamps() {
        let cfg = VideoFetchConfig {
            min_frames: 4,
            max_frames: 8,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
        };

        assert_eq!(effective_sample_fps(Some(1.0), cfg), 4.0);
        assert!((effective_sample_fps(Some(10.0), cfg) - 0.8).abs() < 1e-6);
        assert_eq!(effective_sample_fps(Some(3.0), cfg), 2.0);
        assert_eq!(effective_sample_fps(None, cfg), 2.0);
    }

    #[test]
    fn rejects_truncated_ppm_stream() {
        assert!(parse_ppm_stream(b"P6\n2 1\n255\n\x01\x02").is_err());
    }

    #[test]
    fn rejects_invalid_ppm_header() {
        assert!(parse_ppm_stream(b"P3\n1 1\n255\n\x01\x02\x03").is_err());
        assert!(parse_ppm_stream(b"P6\n1 1\n65535\n\x01\x02\x03").is_err());
    }

    #[test]
    fn rejects_zero_dimension_ppm_stream() {
        assert!(parse_ppm_stream(b"P6\n0 1\n255\n").is_err());
        assert!(parse_ppm_stream(b"P6\n1 0\n255\n").is_err());
    }

    #[test]
    fn rejects_overflowing_ppm_frame_size() {
        assert!(parse_ppm_stream(b"P6\n4294967295 4294967295\n255\n").is_err());
    }

    #[test]
    fn enforces_media_payload_limit_for_each_label() {
        for media in ["image", "video", "audio"] {
            assert!(ensure_input_byte_limit(4, 4, media).is_ok());
            assert!(matches!(
                ensure_input_byte_limit(5, 4, media),
                Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 4 })
                    if actual == media
            ));
        }

        assert!(checked_payload_length(usize::MAX, 1, usize::MAX, "audio").is_err());
    }

    #[test]
    fn enforces_base64_payload_limit_before_and_after_decode() {
        for media in ["image", "video", "audio"] {
            assert_eq!(decode_base64_with_limit("AAAA", 3, media).unwrap().len(), 3);
            assert!(matches!(
                decode_base64_with_limit("AAAA", 2, media),
                Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 2 })
                    if actual == media
            ));
        }

        assert!(matches!(
            decode_base64_with_limit("AAAAAAAAAAAAAAAA", 8, "audio"),
            Err(MediaConnectorError::PayloadTooLarge {
                media: "audio",
                limit: 8
            })
        ));
        assert!(matches!(
            decode_base64_with_limit("AAAAAAAAAAAA", 8, "audio"),
            Err(MediaConnectorError::PayloadTooLarge {
                media: "audio",
                limit: 8
            })
        ));
    }

    #[tokio::test]
    async fn reads_files_at_limit_and_rejects_limit_plus_one(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = tempfile::NamedTempFile::new()?;
        file.write_all(b"12345")?;
        file.flush()?;

        for media in ["image", "video", "audio"] {
            let bytes = read_file_with_limit(file.path(), 5, media).await?;
            assert_eq!(bytes, Bytes::from_static(b"12345"));

            assert!(matches!(
                read_file_with_limit(file.path(), 4, media).await,
                Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 4 })
                    if actual == media
            ));
        }
        Ok(())
    }

    #[tokio::test]
    async fn collects_http_body_with_content_and_streaming_limits(
    ) -> Result<(), MediaConnectorError> {
        let known_oversized = reqwest::Response::from(http::Response::new(reqwest::Body::from(
            Bytes::from_static(b"12345"),
        )));
        assert!(matches!(
            collect_http_body_with_limit(known_oversized, 4, "image").await,
            Err(MediaConnectorError::PayloadTooLarge {
                media: "image",
                limit: 4
            })
        ));

        let oversized_stream = stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(b"123")),
            Ok(Bytes::from_static(b"45")),
        ]);
        let unknown_oversized = reqwest::Response::from(http::Response::new(
            reqwest::Body::wrap_stream(oversized_stream),
        ));
        assert!(matches!(
            collect_http_body_with_limit(unknown_oversized, 4, "video").await,
            Err(MediaConnectorError::PayloadTooLarge {
                media: "video",
                limit: 4
            })
        ));

        let within_limit_stream = stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(b"12")),
            Ok(Bytes::from_static(b"34")),
        ]);
        let within_limit = reqwest::Response::from(http::Response::new(
            reqwest::Body::wrap_stream(within_limit_stream),
        ));
        let body = collect_http_body_with_limit(within_limit, 4, "audio").await?;
        assert_eq!(body, Bytes::from_static(b"1234"));
        Ok(())
    }

    #[test]
    fn sampled_frame_indices_preserve_min_frames_for_short_clips() {
        let cfg = VideoFetchConfig {
            min_frames: 4,
            max_frames: 8,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
        };
        let indices = super::sampled_frame_indices(1, 30.0, cfg);
        assert_eq!(indices, vec![0, 0, 0, 0]);
        assert_eq!(super::counted_frame_indices(&indices), vec![(0, 4)]);
    }

    #[test]
    fn temporal_group_sampling_picks_the_reference_processors_frames() {
        // The frames the Muse Spark family's reference video processor picks
        // at its 2 fps rate (`torch.linspace(0, n - 1, count).long()` for
        // `count = min(trunc(n x 2 / fps), cap, n)` aligned down to pairs),
        // recorded from torch for these clips.
        let cfg = VideoFetchConfig {
            sampling: FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 600,
            },
            ..VideoFetchConfig::default()
        };
        assert_eq!(
            super::sampled_frame_indices(17, 8.0, cfg),
            vec![0, 5, 10, 16]
        );
        // Shorter than one pair: every frame; one frame alone.
        assert_eq!(super::sampled_frame_indices(1, 30.0, cfg), vec![0]);
        assert_eq!(super::sampled_frame_indices(3, 30.0, cfg), vec![0, 2]);
        assert_eq!(super::sampled_frame_indices(45, 30.0, cfg), vec![0, 44]);
        assert_eq!(super::sampled_frame_indices(11, 8.0, cfg), vec![0, 10]);
        assert_eq!(super::sampled_frame_indices(8, 8.0, cfg), vec![0, 7]);
        let long = super::sampled_frame_indices(300, 8.0, cfg);
        assert_eq!(long.len(), 74);
        assert_eq!(&long[..6], &[0, 4, 8, 12, 16, 20]);
        assert_eq!(&long[35..39], &[143, 147, 151, 155]);
        assert_eq!(&long[70..], &[286, 290, 294, 299]);
        let ten_minutes = super::sampled_frame_indices(18000, 30.0, cfg);
        assert_eq!(ten_minutes.len(), 600);
        assert_eq!(&ten_minutes[..6], &[0, 30, 60, 90, 120, 150]);
        assert_eq!(&ten_minutes[298..302], &[8954, 8984, 9014, 9044]);
        assert_eq!(&ten_minutes[596..], &[17908, 17938, 17968, 17999]);
        let ntsc = super::sampled_frame_indices(301, 29.970_029_970_029_97, cfg);
        assert_eq!(ntsc.len(), 20);
        assert_eq!(&ntsc[..6], &[0, 15, 31, 47, 63, 78]);
        assert_eq!(&ntsc[8..12], &[126, 142, 157, 173]);
        assert_eq!(&ntsc[16..], &[252, 268, 284, 300]);
        // The reference classes' own 96-frame budget.
        let class_default = VideoFetchConfig {
            sampling: FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 96,
            },
            ..VideoFetchConfig::default()
        };
        let capped = super::sampled_frame_indices(18000, 30.0, class_default);
        assert_eq!(capped.len(), 96);
        assert_eq!(&capped[..4], &[0, 189, 378, 568]);
        assert_eq!(&capped[93..], &[17620, 17809, 17999]);
        // An unknown rate is taken as 24 fps, as the reference assumes.
        assert_eq!(super::sampled_frame_indices(48, 0.0, cfg).len(), 4);
    }

    #[test]
    fn even_rounded_sampling_picks_the_reference_processors_frames() {
        // The frames the Qwen3-VL family's reference video processor picks at
        // its 2 fps rate, as the engine's own loader recorded them for these
        // clips: trunc(duration x 2) frames, at least 4, never more than the
        // clip has, at the nearest frames of an even spread (ties to even).
        let cfg = VideoFetchConfig {
            sampling: FrameSampling::EvenRounded,
            ..VideoFetchConfig::default()
        };
        assert_eq!(
            super::sampled_frame_indices(24, 24.0, cfg),
            vec![0, 8, 15, 23]
        );
        assert_eq!(
            super::sampled_frame_indices(120, 24.0, cfg),
            vec![0, 13, 26, 40, 53, 66, 79, 93, 106, 119]
        );
        let thirty_seconds = super::sampled_frame_indices(720, 24.0, cfg);
        assert_eq!(thirty_seconds.len(), 60);
        assert_eq!(&thirty_seconds[..6], &[0, 12, 24, 37, 49, 61]);
        let ten_minutes = super::sampled_frame_indices(14400, 24.0, cfg);
        assert_eq!(ten_minutes.len(), 768);
        assert_eq!(&ten_minutes[..8], &[0, 19, 38, 56, 75, 94, 113, 131]);
        assert_eq!(ten_minutes[767], 14399);
        // A clip shorter than the minimum gives each of its frames once.
        assert_eq!(super::sampled_frame_indices(1, 30.0, cfg), vec![0]);
        assert_eq!(super::sampled_frame_indices(3, 10.0, cfg), vec![0, 1, 2]);
        // An unknown rate takes the maximum, bounded by the clip.
        assert_eq!(
            super::sampled_frame_indices(5, 0.0, cfg),
            vec![0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn ffmpeg_decodes_carry_the_thread_budget_ahead_of_the_input() {
        let args = |autorotate: bool| {
            super::ffmpeg_decode_command(3, autorotate)
                .as_std()
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            args(true),
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-threads",
                "3",
                "-i"
            ]
        );
        assert_eq!(args(false).last().map(String::as_str), Some("-i"));
        assert!(args(false).contains(&"-noautorotate".to_string()));
    }

    #[test]
    fn decoder_threads_share_cpu_budget_across_active_decodes() {
        assert_eq!(super::adaptive_decoder_threads(224, 1), 16);
        assert_eq!(super::adaptive_decoder_threads(2, 1), 4);
        assert_eq!(super::adaptive_decoder_threads(4, 2), 4);
        assert_eq!(super::adaptive_decoder_threads(8, 4), 4);
        assert_eq!(super::adaptive_decoder_threads(8, 8), 1);
        assert_eq!(super::adaptive_decoder_threads(8, 9), 1);
        assert_eq!(super::adaptive_decoder_threads(16, 8), 4);
        assert_eq!(super::adaptive_decoder_threads(16, 16), 1);
        assert_eq!(super::adaptive_decoder_threads(224, 8), 8);
        assert_eq!(super::adaptive_decoder_threads(224, 32), 6);
        assert_eq!(super::adaptive_decoder_threads(8, 32), 1);
        assert_eq!(super::adaptive_decoder_threads(1, 0), 2);
    }

    /// Defense in depth for the video path: the tracker validates M3's range,
    /// but the decoder must reject a zero or off-grid cap itself, before it
    /// spends a decode on the clip, exactly as the image decoder does.
    #[tokio::test]
    async fn decode_video_rejects_an_invalid_long_side_cap() {
        let connector = MediaConnector::new(
            crate::test_support::http_client_builder(),
            MediaConnectorConfig::default(),
        )
        .expect("default connector");
        for value in [0, 505] {
            let cfg = VideoFetchConfig {
                max_long_side_pixel: Some(value),
                ..VideoFetchConfig::default()
            };
            let err = connector
                .fetch_video(MediaSource::InlineBytes(vec![0u8; 16]), cfg)
                .await
                .expect_err("an invalid cap must be rejected");
            assert!(
                matches!(
                    err,
                    MediaConnectorError::InvalidMaxLongSidePixel { value: got, factor: 28 }
                        if got == value
                ),
                "cap {value}: unexpected error {err:?}"
            );
        }
    }
}

#[cfg(test)]
mod video_sampling_tests;

/// The vision patch factor MiniMax-M3's `max_long_side_pixel` must align to
/// (patch_size 14 * spatial merge 2).
pub const MAX_LONG_SIDE_PIXEL_FACTOR: u32 = 28;

/// Reject a `max_long_side_pixel` that is zero or not a multiple of the patch
/// factor, so the value cannot silently round to a different resolution tier.
fn validate_max_long_side_pixel(value: Option<u32>) -> Result<(), MediaConnectorError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value == 0 || value % MAX_LONG_SIDE_PIXEL_FACTOR != 0 {
        return Err(MediaConnectorError::InvalidMaxLongSidePixel {
            value,
            factor: MAX_LONG_SIDE_PIXEL_FACTOR,
        });
    }
    Ok(())
}

/// Downscale so the longer side is at most `max_long_side_pixel`.
///
/// Images already within the bound are returned untouched, so the cap only
/// ever removes resolution. The aspect ratio is preserved; the vision
/// processor's own `smart_resize` then aligns the result to the patch grid.
/// Decode an image to pixels: JPEGs through libjpeg-turbo when it is present
/// (PIL's defaults, accurate IDCT and fancy upsampling, so the pixels match an
/// engine that decodes with PIL bit for bit; the pure-Rust decoder differs by
/// a few levels, which the vision encoder amplifies), everything else and any
/// turbojpeg failure through the `image` crate; then the long-side cap.
///
/// CMYK and YCCK JPEGs follow the same rule: with libjpeg-turbo they are
/// decompressed as CMYK and converted with PIL's arithmetic
/// (`jpeg_turbo::pil_cmyk_to_rgb`); without it the `image` crate's decoder
/// also treats the ink values as Adobe-inverted and multiplies them the same
/// way for plain CMYK, but its DCT and upsampling are its own and YCCK goes
/// through its own YCbCr step, so those pixels are close to PIL's, not equal.
/// A still WebP decodes through libwebp when it is present
/// (`webp_native::decode_webp`, the library the reference loaders use, in
/// the JPEG class of cost); without it, or for an animation, the `image`
/// crate's decoder takes it, with the same pixels on the files checked.
pub(crate) fn decode_image_bytes(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
) -> Result<image::DynamicImage, MediaConnectorError> {
    // The orientation tag is applied the way the engine's own loader applies
    // it, so a photo stored sideways reaches the model upright on both paths.
    // EXIF orientation is read first; XMP (`tiff:Orientation`) and a PNG text
    // chunk tagged "Raw profile type exif" (or a PNG eXIf chunk, even one after
    // the pixel data) are fallbacks, matching what Pillow's `exif_transpose`
    // reads. `ImageFrame` caches the decode, so orientation must be resolved
    // here before the pixels are transformed, not afterwards.
    let mut image = match crate::jpeg_turbo::decode_jpeg_rgb(bytes) {
        Some(image) => {
            // libjpeg-turbo yields pixels only; the tag comes from the header.
            oriented(image, exif_or_xmp_orientation(bytes, jpeg_orientation(bytes)))
        }
        None => match crate::webp_native::decode_webp(bytes) {
            Some(image) => {
                // libwebp yields pixels only; the tag comes from the file's
                // metadata chunk, read as the fallback decoder reads it.
                oriented(image, exif_or_xmp_orientation(bytes, webp_orientation(bytes)))
            }
            None => {
                let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
                    .with_guessed_format()
                    .map_err(MediaConnectorError::Io)?
                    .into_decoder()?;
                // `ImageReader::decode` reserves the decoded buffer against the
                // crate's allocation limit (512 MiB by default) before it
                // decodes; `into_decoder` does not, so the reservation is made
                // here. A file whose header declares more than the limit (a
                // decompression bomb, or a JPEG the turbojpeg path handed over
                // for its size) is refused without the allocation.
                let mut limits = image::Limits::default();
                limits.reserve(decoder.total_bytes())?;
                decoder.set_limits(limits)?;
                let orientation = decoder
                    .orientation()
                    .unwrap_or(image::metadata::Orientation::NoTransforms);
                let image = image::DynamicImage::from_decoder(decoder)?;
                // Pillow reads XMP and PNG text/eXIf orientation even when the
                // native EXIF tag is absent; fall back to those before treating
                // the image as un-oriented. The eXIf chunk can live after the
                // pixel data, so scan the raw bytes rather than the decoder.
                let orientation = if orientation == image::metadata::Orientation::NoTransforms {
                    png_orientation_fallback(bytes)
                        .or(xmp_orientation(bytes))
                        .unwrap_or(image::metadata::Orientation::NoTransforms)
                } else {
                    orientation
                };
                oriented(image, orientation)
            }
        },
    };
    image = clip_sixteen_bit_grey(image, bytes);
    image = narrow_sixteen_bit_colour(image);
    // The transparency policy applies before the cap: the compositing loader
    // flattens to RGB first and resizes after, and a resample of straight
    // alpha would mix the stored colour of transparent pixels into their
    // neighbours.
    image = apply_transparency(image, bytes, transparency);
    image = apply_max_long_side_pixel(image, max_long_side_pixel);
    Ok(image)
}

/// Bring 16-bit truecolour samples down to 8 bits by their high byte, as the
/// serving engine's own loader unpacks them (its 16-bit RGB, RGBA and LA
/// readers keep the most significant byte of each sample). Rounding the
/// sample instead (`v * 255 / 65535`, what the `image` crate's conversion
/// does) lands one level higher wherever the low byte is 128 or more, and
/// every downstream tensor differs there. 16-bit greyscale keeps its own
/// conversion.
fn narrow_sixteen_bit_colour(image: image::DynamicImage) -> image::DynamicImage {
    use image::DynamicImage::{
        ImageLumaA16, ImageLumaA8, ImageRgb16, ImageRgb8, ImageRgba16, ImageRgba8,
    };
    match image {
        ImageRgb16(wide) => ImageRgb8(high_bytes(wide)),
        ImageRgba16(wide) => ImageRgba8(high_bytes(wide)),
        ImageLumaA16(wide) => ImageLumaA8(high_bytes(wide)),
        other => other,
    }
}

/// The high byte of every sample; the pixel layout is unchanged, so the
/// narrow pixel type must have the wide one's channel count.
fn high_bytes<Wide, Narrow>(
    image: image::ImageBuffer<Wide, Vec<u16>>,
) -> image::ImageBuffer<Narrow, Vec<u8>>
where
    Wide: image::Pixel<Subpixel = u16>,
    Narrow: image::Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();
    let bytes: Vec<u8> = image
        .into_raw()
        .into_iter()
        .map(|sample| (sample >> 8) as u8)
        .collect();
    #[expect(
        clippy::expect_used,
        reason = "the same pixel and channel count as the 16-bit buffer"
    )]
    image::ImageBuffer::from_raw(width, height, bytes).expect("buffer matches image dimensions")
}

#[cfg(test)]
mod sixteen_bit_colour_tests {
    use super::*;

    #[test]
    fn truecolour_samples_keep_their_high_byte() {
        // Low bytes of 128 and more are where rounding would land one higher.
        let wide = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_raw(
            2,
            1,
            vec![0x0080, 0x00FF, 0x8080, 0xFF7F, 0x0100, 0xFFFF],
        )
        .expect("2x1 RGB16");
        match narrow_sixteen_bit_colour(image::DynamicImage::ImageRgb16(wide)) {
            image::DynamicImage::ImageRgb8(narrow) => {
                assert_eq!(narrow.as_raw(), &[0, 0, 0x80, 0xFF, 1, 0xFF]);
            }
            other => panic!("expected RGB8, got {:?}", other.color()),
        }
    }

    #[test]
    fn alpha_samples_are_narrowed_the_same_way() {
        let wide =
            image::ImageBuffer::<image::LumaA<u16>, Vec<u16>>::from_raw(1, 1, vec![0x1234, 0xFF80])
                .expect("1x1 LA16");
        match narrow_sixteen_bit_colour(image::DynamicImage::ImageLumaA16(wide)) {
            image::DynamicImage::ImageLumaA8(narrow) => assert_eq!(narrow.as_raw(), &[0x12, 0xFF]),
            other => panic!("expected LA8, got {:?}", other.color()),
        }
    }

    #[test]
    fn other_depths_pass_through_untouched() {
        let grey = image::DynamicImage::new_luma16(2, 2);
        assert!(matches!(
            narrow_sixteen_bit_colour(grey),
            image::DynamicImage::ImageLuma16(_)
        ));
        let rgb = image::DynamicImage::new_rgb8(2, 2);
        assert!(matches!(
            narrow_sixteen_bit_colour(rgb),
            image::DynamicImage::ImageRgb8(_)
        ));
    }
}

/// Bring 16-bit greyscale samples down to 8 bits the way the serving engine's
/// own loader converts them: each sample is clipped to 255, not scaled (its
/// 16-bit greyscale mode converts to RGB through a clip). A 16-bit greyscale
/// photograph therefore reaches the model almost entirely white on both
/// paths; this keeps the gateway bit-identical to the engine, which is the
/// pipeline's rule. Scaling (`v * 255 / 65535`, what the `image` crate's
/// conversion does) would be the visually faithful image.
///
/// A 16-bit greyscale PNG whose `tRNS` chunk names a transparency key is the
/// same image to the loaders the gateway matches, which convert to RGB: that
/// loader's 16-bit greyscale mode keeps the key as metadata, and its RGB
/// conversion is the clip with the key ignored, while the decoder here
/// expands the key into an alpha channel. So a greyscale-with-alpha layout
/// from a PNG whose header declares no alpha channel (`bytes`, colour type
/// 0) drops that alpha and clips. (The loader's conversion to RGBA is not
/// matched: it keys the clipped samples on the key's low byte; a reference
/// that converts such an image to RGBA itself would need the key read from
/// `tRNS` and applied to the clipped value.) A PNG that stores greyscale with
/// alpha (colour type 4) is another layout to that loader, unpacked by its
/// high bytes: it is left to [`narrow_sixteen_bit_colour`].
fn clip_sixteen_bit_grey(image: image::DynamicImage, bytes: &[u8]) -> image::DynamicImage {
    let clipped = |width: u32, height: u32, samples: Vec<u8>| {
        #[expect(
            clippy::expect_used,
            reason = "one byte per 16-bit sample, the same pixel count"
        )]
        image::DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(width, height, samples)
                .expect("buffer matches image dimensions"),
        )
    };
    match image {
        image::DynamicImage::ImageLuma16(wide) => {
            let (width, height) = wide.dimensions();
            let samples = wide
                .into_raw()
                .into_iter()
                .map(|sample| sample.min(255) as u8)
                .collect();
            clipped(width, height, samples)
        }
        image::DynamicImage::ImageLumaA16(wide)
            if png_colour_type(bytes) == Some(PNG_COLOUR_TYPE_GREYSCALE) =>
        {
            let (width, height) = wide.dimensions();
            let samples = wide
                .into_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[sample, _alpha]| sample.min(&255).to_owned() as u8)
                .collect();
            clipped(width, height, samples)
        }
        other => other,
    }
}

#[cfg(test)]
mod sixteen_bit_grey_tests {
    use super::*;

    #[test]
    fn greyscale_samples_are_clipped_not_scaled() {
        let wide = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(
            6,
            1,
            vec![0, 1, 254, 255, 256, 0xFFFF],
        )
        .expect("6x1 grey16");
        match clip_sixteen_bit_grey(image::DynamicImage::ImageLuma16(wide), &[]) {
            image::DynamicImage::ImageLuma8(narrow) => {
                assert_eq!(narrow.as_raw(), &[0, 1, 254, 255, 255, 255]);
            }
            other => panic!("expected grey8, got {:?}", other.color()),
        }
    }

    #[test]
    fn other_layouts_pass_through_untouched() {
        let rgb = image::DynamicImage::new_rgb16(2, 2);
        assert!(matches!(
            clip_sixteen_bit_grey(rgb, &[]),
            image::DynamicImage::ImageRgb16(_)
        ));
        // Greyscale with alpha from a container that is not a greyscale PNG
        // (here: no container at all) is the narrowing's, not the clip's.
        let grey_alpha = image::DynamicImage::new_luma_a16(2, 2);
        assert!(matches!(
            clip_sixteen_bit_grey(grey_alpha, &[]),
            image::DynamicImage::ImageLumaA16(_)
        ));
    }

    /// A 2x2 16-bit greyscale PNG (colour type 0) with samples 1, 255, 256
    /// and 65535 and a `tRNS` key of 256. The reference loader opens it in
    /// its 16-bit greyscale mode with the key as metadata: its RGB is the
    /// clipped sample on every channel, the key ignored.
    const GREY16_WITH_KEY: [u8; 86] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x10, 0x00, 0x00, 0x00, 0x00, 0x07,
        0x4d, 0x8e, 0xbb, 0x00, 0x00, 0x00, 0x02, 0x74, 0x52, 0x4e, 0x53, 0x01, 0x00, 0x6f, 0x88,
        0xfc, 0x79, 0x00, 0x00, 0x00, 0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x60,
        0x64, 0xf8, 0x0f, 0xc2, 0xff, 0x01, 0x09, 0x0d, 0x03, 0x00, 0x03, 0x69, 0x79, 0x60, 0x00,
        0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    /// A 2x2 16-bit greyscale-with-alpha PNG (colour type 4) with the pairs
    /// (1, 65535), (255, 65535), (256, 65535) and (65535, 32768). The
    /// reference loader unpacks it by the high byte of each sample.
    const GREY_ALPHA16: [u8; 79] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x10, 0x04, 0x00, 0x00, 0x00, 0x88,
        0x2f, 0x19, 0xec, 0x00, 0x00, 0x00, 0x16, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60,
        0x60, 0xfc, 0xff, 0x9f, 0xe1, 0x3f, 0x10, 0x33, 0x82, 0xc8, 0xff, 0x0d, 0x0c, 0x00, 0x50,
        0xda, 0x09, 0x7a, 0xc6, 0xe8, 0x50, 0x15, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44,
        0xae, 0x42, 0x60, 0x82,
    ];

    /// The key of a 16-bit greyscale PNG is not an alpha channel to the
    /// reference loader's RGB conversion: the decode drops the alpha the
    /// decoder expands from it and clips the samples, whatever the
    /// transparency policy, so the pixels are that loader's RGB.
    #[test]
    fn a_sixteen_bit_greyscale_pngs_key_is_not_an_alpha_channel() {
        for policy in [
            TransparencyPolicy::CompositeOverWhite,
            TransparencyPolicy::DropAlpha,
            TransparencyPolicy::KeepAlpha,
        ] {
            let image = decode_image_bytes(&GREY16_WITH_KEY, None, policy).expect("a PNG");
            assert!(!image.color().has_alpha(), "{policy:?}: no alpha channel");
            assert_eq!(
                image.to_rgb8().as_raw(),
                &[1, 1, 1, 255, 255, 255, 255, 255, 255, 255, 255, 255],
                "{policy:?}"
            );
        }
    }

    /// Greyscale stored with an alpha channel at 16 bits is another layout to
    /// the reference loader, read by the high byte of every sample: the clip
    /// leaves it to the narrowing, and its alpha stays.
    #[test]
    fn a_sixteen_bit_grey_alpha_png_keeps_its_high_bytes() {
        let image =
            decode_image_bytes(&GREY_ALPHA16, None, TransparencyPolicy::KeepAlpha).expect("a PNG");
        assert_eq!(
            image.to_rgba8().as_raw(),
            &[0, 0, 0, 255, 0, 0, 0, 255, 1, 1, 1, 255, 255, 255, 255, 128]
        );
    }
}

/// The decoded image under `policy` (see [`TransparencyPolicy`]): as it is
/// without an alpha channel; with one, composited over opaque white, reduced
/// to its stored colour, or kept. The composite is the compositing loader's:
/// per channel `out = (src * a + 255 * (255 - a) + 127) / 255`, the integer
/// paste-through-mask blend (exact rounding of the real blend, checked
/// against the reference for every value and alpha), and a truecolour PNG
/// whose `tRNS` chunk names a colour key keeps its stored RGB, as that loader
/// returns such an image (its mode is already RGB, the key never becomes
/// alpha) while the decoder here expands the key into an alpha channel.
/// `bytes` is the encoded image the pixels came from.
pub(crate) fn apply_transparency(
    image: image::DynamicImage,
    bytes: &[u8],
    policy: TransparencyPolicy,
) -> image::DynamicImage {
    if !image.color().has_alpha() {
        return image;
    }
    match policy {
        TransparencyPolicy::KeepAlpha => image,
        TransparencyPolicy::DropAlpha => image::DynamicImage::ImageRgb8(image.to_rgb8()),
        TransparencyPolicy::CompositeOverWhite => {
            if png_colour_type(bytes) == Some(PNG_COLOUR_TYPE_TRUECOLOUR) {
                return image::DynamicImage::ImageRgb8(image.to_rgb8());
            }
            let composited = match image {
                image::DynamicImage::ImageRgba8(rgba) => composite_over_white(&rgba),
                other => composite_over_white(&other.to_rgba8()),
            };
            image::DynamicImage::ImageRgb8(composited)
        }
    }
}

/// The eight-byte PNG signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// PNG colour type 0: greyscale without an alpha channel.
const PNG_COLOUR_TYPE_GREYSCALE: u8 = 0;
/// PNG colour type 2: truecolour without an alpha channel.
const PNG_COLOUR_TYPE_TRUECOLOUR: u8 = 2;

/// The colour type from a PNG's IHDR chunk; `None` for any other container.
fn png_colour_type(bytes: &[u8]) -> Option<u8> {
    let is_png = bytes.starts_with(&PNG_SIGNATURE) && bytes.get(12..16) == Some(&b"IHDR"[..]);
    if is_png {
        bytes.get(25).copied()
    } else {
        None
    }
}

/// Composite straight-alpha RGBA over opaque white with the reference's
/// integer blend, `(src * a + 255 * (255 - a) + 127) / 255` per channel.
fn composite_over_white(rgba: &image::RgbaImage) -> image::RgbImage {
    let (width, height) = rgba.dimensions();
    let mut out = Vec::with_capacity(width as usize * height as usize * 3);
    for px in rgba.as_raw().as_chunks::<4>().0 {
        let alpha = u32::from(px[3]);
        let white = 255 * (255 - alpha) + 127;
        out.extend_from_slice(&[
            ((u32::from(px[0]) * alpha + white) / 255) as u8,
            ((u32::from(px[1]) * alpha + white) / 255) as u8,
            ((u32::from(px[2]) * alpha + white) / 255) as u8,
        ]);
    }
    #[expect(
        clippy::expect_used,
        reason = "out holds exactly width * height * 3 bytes by construction"
    )]
    image::RgbImage::from_raw(width, height, out).expect("buffer matches image dimensions")
}

#[cfg(test)]
mod transparency_tests {
    use super::*;

    #[test]
    fn png_colour_type_comes_from_the_header_alone() {
        let mut png = PNG_SIGNATURE.to_vec();
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
        assert_eq!(png_colour_type(&png), Some(PNG_COLOUR_TYPE_TRUECOLOUR));
        assert_eq!(png_colour_type(&png[..20]), None);
        assert_eq!(png_colour_type(b"RIFF\0\0\0\0WEBPVP8 "), None);
    }

    #[test]
    fn the_blend_is_the_reference_loader_s() {
        // Pillow's paste through the alpha mask over (255, 255, 255).
        let rgba = image::RgbaImage::from_raw(
            4,
            1,
            vec![
                10, 20, 30, 255, 10, 20, 30, 0, 10, 20, 30, 128, 200, 100, 0, 1,
            ],
        )
        .expect("4x1 RGBA");
        let rgb = composite_over_white(&rgba);
        assert_eq!(
            rgb.as_raw(),
            &[10, 20, 30, 255, 255, 255, 132, 137, 142, 255, 254, 254]
        );
    }

    #[test]
    fn opaque_images_pass_through_untouched() {
        for policy in [
            TransparencyPolicy::KeepAlpha,
            TransparencyPolicy::CompositeOverWhite,
            TransparencyPolicy::DropAlpha,
        ] {
            let grey = image::DynamicImage::new_luma8(2, 2);
            assert!(matches!(
                apply_transparency(grey, &[], policy),
                image::DynamicImage::ImageLuma8(_)
            ));
        }
    }

    #[test]
    fn each_policy_treats_a_transparent_pixel_its_own_way() {
        let rgba = || {
            image::DynamicImage::ImageRgba8(
                image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 0, 10, 20, 30, 255])
                    .expect("2x1 RGBA"),
            )
        };
        let white = apply_transparency(rgba(), &[], TransparencyPolicy::CompositeOverWhite);
        assert_eq!(white.to_rgb8().as_raw(), &[255, 255, 255, 10, 20, 30]);
        assert!(!white.color().has_alpha());
        let dropped = apply_transparency(rgba(), &[], TransparencyPolicy::DropAlpha);
        assert_eq!(dropped.to_rgb8().as_raw(), &[0, 0, 0, 10, 20, 30]);
        assert!(!dropped.color().has_alpha());
        let kept = apply_transparency(rgba(), &[], TransparencyPolicy::KeepAlpha);
        assert!(kept.color().has_alpha());
    }
}

/// The dimensions the decode will produce, from the header alone (after the
/// orientation tag, which swaps the axes for the 90-degree rotations).
pub(crate) fn encoded_image_size(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
) -> Result<crate::types::ImageSize, MediaConnectorError> {
    let mut decoder = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(MediaConnectorError::Io)?
        .into_decoder()?;
    let (width, height) = decoder.dimensions();
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let (width, height) = if orientation_swaps_axes(orientation) {
        (height, width)
    } else {
        (width, height)
    };
    let (width, height) = max_long_side_pixel
        .and_then(|cap| capped_dimensions(width, height, cap))
        .unwrap_or((width, height));
    Ok(crate::types::ImageSize::new(width, height))
}

/// The EXIF orientation of a JPEG, from its header alone; absent or
/// unreadable metadata means no transform.
fn jpeg_orientation(bytes: &[u8]) -> image::metadata::Orientation {
    JpegDecoder::new(std::io::Cursor::new(bytes))
        .and_then(|mut decoder| decoder.orientation())
        .unwrap_or(image::metadata::Orientation::NoTransforms)
}

/// The orientation tag of a WebP file, from its metadata chunk, as the
/// `image` crate's decoder reads it (`NoTransforms` when there is none or
/// the header does not parse).
fn webp_orientation(bytes: &[u8]) -> image::metadata::Orientation {
    WebPDecoder::new(std::io::Cursor::new(bytes))
        .and_then(|mut decoder| decoder.orientation())
        .unwrap_or(image::metadata::Orientation::NoTransforms)
}

/// Whether applying the orientation exchanges width and height.
fn orientation_swaps_axes(orientation: image::metadata::Orientation) -> bool {
    use image::metadata::Orientation::{Rotate270, Rotate270FlipH, Rotate90, Rotate90FlipH};
    matches!(
        orientation,
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH
    )
}

/// EXIF orientation, falling back to XMP (`tiff:Orientation`) when EXIF reports
/// no transform. Used for JPEG and WebP, whose native decoders only read their
/// own metadata chunks, so an image that carries orientation solely in XMP is
/// otherwise decoded sideways.
fn exif_or_xmp_orientation(
    bytes: &[u8],
    exif: image::metadata::Orientation,
) -> image::metadata::Orientation {
    if exif == image::metadata::Orientation::NoTransforms {
        xmp_orientation(bytes).unwrap_or(image::metadata::Orientation::NoTransforms)
    } else {
        exif
    }
}

/// The EXIF orientation declared in an XMP packet embedded anywhere in the file
/// (`tiff:Orientation`), `None` when there is no XMP orientation tag.
///
/// An XMP packet is a block of XML bracketed by `<x:xmpmeta ...>` ... `</x:xmpmeta>`;
/// the orientation attribute looks like `tiff:Orientation="6"`. Scanning the raw
/// bytes finds it for JPEG (APP1), PNG (iTXt) and WebP (XML chunk) alike, so this
/// is a format-agnostic fallback for images that carry XMP orientation but no EXIF
/// tag — exactly what Pillow's `exif_transpose` reads.
fn xmp_orientation(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    const START: &[u8] = b"<x:xmpmeta";
    const END: &[u8] = b"</x:xmpmeta>";
    let start = bytes.windows(START.len()).position(|w| w == START)?;
    let end = start
        + bytes[start..].windows(END.len()).position(|w| w == END)?;
    let packet = std::str::from_utf8(&bytes[start..end + END.len()]).ok()?;
    // `tiff:Orientation="6"` (single quotes also occur).
    let attr = packet.find("tiff:Orientation")?;
    let after = &packet[attr + "tiff:Orientation".len()..];
    let after = after.trim_start().as_bytes();
    let quote = *after.first()?;
    if quote != b'"' && quote != b'\'' {
        return None;
    }
    let value = &after[1..];
    let end = value.iter().position(|&b| b == quote)?;
    let n: u8 = std::str::from_utf8(&value[..end]).ok()?.trim().parse().ok()?;
    image::metadata::Orientation::from_exif(n)
}

/// The EXIF orientation stored in a PNG text chunk tagged `"Raw profile type exif"`
/// or in a PNG eXIf chunk, `None` when neither is present.
///
/// PNG stores EXIF either as a tEXt/zTXt/iTXt chunk whose keyword is
/// `"Raw profile type exif"` (payload is a TIFF EXIF block) or as an eXIf chunk.
/// Either can sit after the pixel (`IDAT`) data, so the raw bytes are scanned
/// rather than the decoder: `ImageDecoder::orientation` is queried before pixels
/// are read and would miss a chunk stored after them.
fn png_orientation_fallback(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return None;
    }
    let mut pos = 8;
    while pos + 12 <= bytes.len() {
        let len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let type_ = &bytes[pos + 4..pos + 8];
        let chunk_start = pos + 8;
        let chunk_end = chunk_start.checked_add(len)?;
        if chunk_end + 4 > bytes.len() {
            break;
        }
        match type_ {
            b"eXIf" => {
                return image::metadata::Orientation::from_exif_chunk(&bytes[chunk_start..chunk_end]);
            }
            b"tEXt" | b"zTXt" | b"iTXt" => {
                // The keyword is null-terminated.
                if let Some(keyword_end) = bytes[chunk_start..chunk_end].iter().position(|&b| b == 0) {
                    let keyword = std::str::from_utf8(&bytes[chunk_start..chunk_start + keyword_end]).ok()?;
                    if keyword == "Raw profile type exif" {
                        let payload = &bytes[chunk_start + keyword_end + 1..chunk_end];
                        return image::metadata::Orientation::from_exif_chunk(payload);
                    }
                }
            }
            _ => {}
        }
        pos = chunk_end + 4; // skip the chunk CRC
    }
    None
}

fn apply_max_long_side_pixel(
    image: image::DynamicImage,
    max_long_side_pixel: Option<u32>,
) -> image::DynamicImage {
    // The same fit `encoded_image_size` promised from the header.
    match max_long_side_pixel.and_then(|cap| capped_dimensions(image.width(), image.height(), cap))
    {
        Some((width, height)) => match image {
            image::DynamicImage::ImageRgb8(rgb) => {
                image::DynamicImage::ImageRgb8(resize_catmull_rom_rgb(&rgb, width, height))
            }
            other => other.resize_exact(width, height, image::imageops::FilterType::CatmullRom),
        },
        None => image,
    }
}

#[cfg(test)]
mod exif_orientation_tests {
    use image::{codecs::jpeg::JpegEncoder, GenericImageView, Rgb};

    use super::*;

    /// A 4x2 JPEG, red on the left and blue on the right, carrying the given
    /// EXIF orientation in an APP1 segment (TIFF little-endian, one IFD0
    /// entry: tag 0x0112, SHORT, count 1).
    fn jpeg_with_orientation(orientation: u8) -> Vec<u8> {
        let mut img = image::RgbImage::new(4, 2);
        for (x, _, pixel) in img.enumerate_pixels_mut() {
            *pixel = if x < 2 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 0, 255])
            };
        }
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, 100)
            .encode_image(&img)
            .expect("encode");
        let mut app1 = vec![0xFF, 0xE1, 0x00, 0x22];
        app1.extend_from_slice(b"Exif\0\0");
        app1.extend_from_slice(b"II*\0\x08\0\0\0");
        app1.extend_from_slice(&[0x01, 0x00]);
        app1.extend_from_slice(&[0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00]);
        app1.extend_from_slice(&[orientation, 0x00, 0x00, 0x00]);
        app1.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        let mut out = jpeg[..2].to_vec();
        out.extend_from_slice(&app1);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    fn is_red(pixel: image::Rgba<u8>) -> bool {
        pixel[0] > 128 && pixel[2] < 128
    }

    fn is_blue(pixel: image::Rgba<u8>) -> bool {
        pixel[2] > 128 && pixel[0] < 128
    }

    #[test]
    fn a_jpeg_stored_sideways_is_decoded_upright_like_the_engine_loader() {
        // Orientation 6: rotate 90 degrees clockwise for display, so the
        // 4x2 picture is a 2x4 one with the red half on top.
        let bytes = jpeg_with_orientation(6);
        let size = encoded_image_size(&bytes, None).expect("size");
        assert_eq!((size.width, size.height), (2, 4));
        let img = decode_image_bytes(&bytes, None, TransparencyPolicy::KeepAlpha).expect("decode");
        assert_eq!(img.dimensions(), (2, 4));
        assert!(is_red(img.get_pixel(0, 0)) && is_red(img.get_pixel(1, 0)));
        assert!(is_blue(img.get_pixel(0, 3)) && is_blue(img.get_pixel(1, 3)));
    }

    #[test]
    fn a_mirrored_jpeg_keeps_its_size_and_swaps_its_halves() {
        // Orientation 2: flipped horizontally.
        let bytes = jpeg_with_orientation(2);
        let size = encoded_image_size(&bytes, None).expect("size");
        assert_eq!((size.width, size.height), (4, 2));
        let img = decode_image_bytes(&bytes, None, TransparencyPolicy::KeepAlpha).expect("decode");
        assert!(is_blue(img.get_pixel(0, 0)) && is_red(img.get_pixel(3, 0)));
    }

    #[test]
    fn an_upright_jpeg_and_a_png_are_left_alone() {
        let bytes = jpeg_with_orientation(1);
        let img = decode_image_bytes(&bytes, None, TransparencyPolicy::KeepAlpha).expect("decode");
        assert_eq!(img.dimensions(), (4, 2));
        assert!(is_red(img.get_pixel(0, 0)) && is_blue(img.get_pixel(3, 0)));

        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(4, 2)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        assert_eq!(
            decode_image_bytes(&png, None, TransparencyPolicy::KeepAlpha)
                .expect("decode")
                .dimensions(),
            (4, 2)
        );
        let size = encoded_image_size(&png, None).expect("size");
        assert_eq!((size.width, size.height), (4, 2));
    }
}

#[cfg(test)]
mod orientation_fallback_tests {
    use image::metadata::Orientation;

    use super::*;

    /// TIFF little-endian EXIF block (IFD0 at offset 8) with one entry, tag
    /// 0x0112 SHORT count 1, as stored in a PNG eXIf chunk or a "Raw profile
    /// type exif" text chunk.
    fn exif_block(orientation: u8) -> Vec<u8> {
        let mut exif = Vec::new();
        exif.extend_from_slice(b"II*\0\x08\0\0\0");
        exif.extend_from_slice(&[0x01, 0x00]);
        exif.extend_from_slice(&[0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00]);
        exif.extend_from_slice(&[orientation, 0x00, 0x00, 0x00]);
        exif.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        exif
    }

    #[test]
    fn xmp_orientation_reads_tiff_attribute() {
        let packet = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\
            <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\"\
            xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\">\
            <rdf:Description rdf:about=\"\" tiff:Orientation=\"6\"/>\
            </rdf:RDF></x:xmpmeta>";
        let mut haystack = b"some leading junk ".to_vec();
        haystack.extend_from_slice(packet);
        haystack.extend_from_slice(b" trailing ");
        assert_eq!(
            xmp_orientation(&haystack),
            Some(Orientation::Rotate90)
        );
    }

    #[test]
    fn xmp_orientation_single_quotes_and_absent() {
        let packet = b"<x:xmpmeta><rdf:RDF><rdf:Description tiff:Orientation='3'/></rdf:RDF></x:xmpmeta>";
        assert_eq!(xmp_orientation(packet), Some(Orientation::Rotate180));
        assert_eq!(xmp_orientation(b"no xmp here"), None);
        assert_eq!(xmp_orientation(b"<x:xmpmeta></x:xmpmeta>"), None);
    }

    /// A PNG chunk: length, type, payload, a zeroed CRC (never validated).
    fn chunk(type_: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut c = Vec::new();
        c.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        c.extend_from_slice(type_);
        c.extend_from_slice(payload);
        c.extend_from_slice(&[0, 0, 0, 0]);
        c
    }

    fn png_skeleton() -> Vec<u8> {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&chunk(b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]));
        png
    }

    #[test]
    fn png_text_chunk_exif_orientation() {
        let exif = exif_block(6);
        let mut payload = b"Raw profile type exif".to_vec();
        payload.push(0);
        payload.extend_from_slice(&exif);
        let mut png = png_skeleton();
        png.extend_from_slice(&chunk(b"tEXt", &payload));
        png.extend_from_slice(&chunk(b"IEND", &[]));
        assert_eq!(png_orientation_fallback(&png), Some(Orientation::Rotate90));
    }

    #[test]
    fn png_exif_chunk_after_pixels_is_read() {
        let exif = exif_block(8);
        let mut png = png_skeleton();
        // IDAT first (pixel data), then eXIf after it: the decoder's header-only
        // orientation() would miss this, but the raw-byte scan finds it.
        png.extend_from_slice(&chunk(b"IDAT", &exif));
        png.extend_from_slice(&chunk(b"eXIf", &exif));
        png.extend_from_slice(&chunk(b"IEND", &[]));
        assert_eq!(png_orientation_fallback(&png), Some(Orientation::Rotate270));
    }

    #[test]
    fn png_without_exif_chunks_is_none() {
        let mut png = png_skeleton();
        png.extend_from_slice(&chunk(b"IDAT", &[0, 0, 0, 0]));
        png.extend_from_slice(&chunk(b"IEND", &[]));
        assert_eq!(png_orientation_fallback(&png), None);
        assert_eq!(png_orientation_fallback(b"\x89PNG\r\n\x1a\njunk"), None);
        assert_eq!(png_orientation_fallback(b"not a png"), None);
    }
}

#[cfg(test)]
mod max_long_side_pixel_tests {
    use super::*;

    fn image(width: u32, height: u32) -> image::DynamicImage {
        image::DynamicImage::new_rgb8(width, height)
    }

    #[test]
    fn accepts_multiples_of_the_patch_factor() {
        for value in [28, 252, 504, 1008] {
            assert!(validate_max_long_side_pixel(Some(value)).is_ok(), "{value}");
        }
        // Absent is always fine.
        assert!(validate_max_long_side_pixel(None).is_ok());
    }

    #[test]
    fn rejects_zero_and_non_multiples() {
        // The tiers the M3 contract suite exercises as invalid.
        for value in [0, 100, 251, 1009] {
            let err = validate_max_long_side_pixel(Some(value)).unwrap_err();
            assert!(
                matches!(err, MediaConnectorError::InvalidMaxLongSidePixel { .. }),
                "expected rejection for {value}, got {err:?}"
            );
        }
    }

    #[test]
    fn caps_the_long_side_preserving_aspect_ratio() {
        // 5000x3000 is the contract suite's stress image.
        let capped = apply_max_long_side_pixel(image(5000, 3000), Some(504));
        assert_eq!(capped.width(), 504);
        // 3000/5000 * 504 = 302.4, floor-ish via the resize box fit.
        assert!(
            (302..=303).contains(&capped.height()),
            "height {} should preserve the 5:3 ratio",
            capped.height()
        );
    }

    #[test]
    fn caps_the_long_side_when_portrait() {
        let capped = apply_max_long_side_pixel(image(3000, 5000), Some(504));
        assert_eq!(capped.height(), 504);
        assert!((302..=303).contains(&capped.width()));
    }

    #[test]
    fn smaller_images_are_left_untouched() {
        // The cap only ever removes resolution; it must not upscale.
        let original = apply_max_long_side_pixel(image(200, 100), Some(1008));
        assert_eq!((original.width(), original.height()), (200, 100));
    }

    #[test]
    fn a_fetched_frame_carries_its_policy_in_its_hash() {
        let rgba =
            image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 0, 10, 20, 30, 255]).expect("2x1");
        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("png");
        let frame = |policy| {
            MediaConnector::decode_image(
                Bytes::from(png.clone()),
                ImageDetail::Auto,
                None,
                policy,
                ImageSource::InlineBytes,
            )
            .expect("decodes")
        };
        let keep = frame(TransparencyPolicy::KeepAlpha);
        let white = frame(TransparencyPolicy::CompositeOverWhite);
        assert_eq!(keep.transparency(), TransparencyPolicy::KeepAlpha);
        assert_eq!(white.transparency(), TransparencyPolicy::CompositeOverWhite);
        assert_eq!(keep.hash, crate::hasher::hash_image(&png));
        assert_eq!(
            white.hash,
            crate::hasher::hash_image_with_transparency(
                &png,
                None,
                TransparencyPolicy::CompositeOverWhite
            )
        );
        assert_ne!(keep.hash, white.hash);
        assert!(keep.image().expect("decode").color().has_alpha());
        assert_eq!(
            white.image().expect("decode").to_rgb8().as_raw(),
            &[255, 255, 255, 10, 20, 30]
        );
    }

    #[test]
    fn different_caps_hash_differently() {
        // The pixel cache and the backend's mm cache key off this hash; two
        // tiers of the same bytes must not collide.
        let bytes = b"fake-encoded-image-bytes";
        let low = crate::hasher::hash_image_with_resolution_cap(bytes, Some(252));
        let high = crate::hasher::hash_image_with_resolution_cap(bytes, Some(1008));
        assert_ne!(low, high);
    }

    #[test]
    fn absent_cap_keeps_the_plain_byte_hash() {
        // Uncapped requests keep their existing identity so cached entries
        // stay valid.
        let bytes = b"fake-encoded-image-bytes";
        assert_eq!(
            crate::hasher::hash_image_with_resolution_cap(bytes, None),
            crate::hasher::hash_image(bytes)
        );
    }

    #[test]
    fn same_cap_hashes_stably() {
        let bytes = b"fake-encoded-image-bytes";
        assert_eq!(
            crate::hasher::hash_image_with_resolution_cap(bytes, Some(504)),
            crate::hasher::hash_image_with_resolution_cap(bytes, Some(504))
        );
    }

    #[test]
    fn absent_cap_is_a_no_op() {
        let original = apply_max_long_side_pixel(image(5000, 3000), None);
        assert_eq!((original.width(), original.height()), (5000, 3000));
    }

    #[test]
    fn larger_caps_keep_more_pixels() {
        // Monotonicity is what the contract suite asserts via prompt_tokens.
        let low = apply_max_long_side_pixel(image(5000, 3000), Some(252));
        let mid = apply_max_long_side_pixel(image(5000, 3000), Some(504));
        let high = apply_max_long_side_pixel(image(5000, 3000), Some(1008));

        assert!(low.width() < mid.width());
        assert!(mid.width() < high.width());
    }
}

/// Fit a frame inside a `cap x cap` box, preserving aspect and never upscaling.
fn capped_dimensions(width: u32, height: u32, cap: u32) -> Option<(u32, u32)> {
    let longest = width.max(height);
    if longest <= cap || longest == 0 {
        return None;
    }
    let scale = f64::from(cap) / f64::from(longest);
    Some((
        ((f64::from(width) * scale).round() as u32).max(1),
        ((f64::from(height) * scale).round() as u32).max(1),
    ))
}

/// Apply `max_long_side_pixel` to already-decoded frames.
///
/// Decoder-independent by construction: whichever backend produced the frames,
/// the cap is applied to the same representation the processor will consume.
/// Frames already inside the cap are left untouched, so this only ever removes
/// resolution.
fn cap_decoded_frames(
    decoded: DecodedVideoFrames,
    max_long_side_pixel: Option<u32>,
) -> DecodedVideoFrames {
    let Some(cap) = max_long_side_pixel else {
        return decoded;
    };

    match decoded {
        DecodedVideoFrames::Images {
            frames,
            sample_fps,
            sampling,
        } => {
            // Same policy as the image path — filter, no-upscale rule and
            // rounding all live in one place.
            let frames = frames
                .into_iter()
                .map(|frame| apply_max_long_side_pixel(frame, Some(cap)))
                .collect();
            DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            }
        }
        DecodedVideoFrames::Rgb {
            video,
            sample_fps,
            sampling,
        } => {
            // Nothing over the cap: keep the original buffer instead of
            // rebuilding it byte-for-byte.
            if video
                .frames
                .iter()
                .all(|f| capped_dimensions(f.width, f.height, cap).is_none())
            {
                return DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                };
            }

            // Size from the capped geometry; the pre-cap length would leave a
            // large allocation attached to the clip for its whole lifetime.
            // Clamped to the source buffer: the descriptors are only validated
            // per frame inside the loop below, so they must not drive the
            // allocation on their own. The clamp never under-reserves, since
            // the capped total is at most the uncapped total, which is at most
            // the buffer.
            let capacity: usize = video
                .frames
                .iter()
                .map(|f| match capped_dimensions(f.width, f.height, cap) {
                    Some((w, h)) => (w as usize) * (h as usize) * 3,
                    None => f.len,
                })
                .fold(0usize, usize::saturating_add)
                .min(video.data.len());
            let mut data: Vec<u8> = Vec::with_capacity(capacity);
            let mut frames = Vec::with_capacity(video.frames.len());

            for frame in &video.frames {
                let Some(src) = frame
                    .offset
                    .checked_add(frame.len)
                    .and_then(|end| video.data.get(frame.offset..end))
                else {
                    // A frame that does not slice cleanly is left to the
                    // downstream validation rather than silently reshaped.
                    return DecodedVideoFrames::Rgb {
                        video,
                        sample_fps,
                        sampling,
                    };
                };
                let (width, height, bytes) = match capped_dimensions(frame.width, frame.height, cap)
                {
                    None => (frame.width, frame.height, src.to_vec()),
                    Some((w, h)) => {
                        let Some(buf) =
                            image::RgbImage::from_raw(frame.width, frame.height, src.to_vec())
                        else {
                            return DecodedVideoFrames::Rgb {
                                video,
                                sample_fps,
                                sampling,
                            };
                        };
                        let resized = image::DynamicImage::ImageRgb8(buf).resize_exact(
                            w,
                            h,
                            image::imageops::FilterType::CatmullRom,
                        );
                        (w, h, resized.to_rgb8().into_raw())
                    }
                };

                frames.push(DecodedRgbFrame {
                    width,
                    height,
                    offset: data.len(),
                    len: bytes.len(),
                });
                data.extend_from_slice(&bytes);
            }

            DecodedVideoFrames::Rgb {
                video: DecodedRgbVideo::new(Bytes::from(data), frames),
                sample_fps,
                sampling,
            }
        }
    }
}

#[cfg(test)]
mod video_frame_cap_tests {
    use super::*;

    fn sampling(frames: usize) -> VideoSamplingInfo {
        VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: (0..frames).map(|i| i * 15).collect(),
        }
    }

    fn rgb_video(width: u32, height: u32, frames: usize) -> DecodedVideoFrames {
        let len = (width * height * 3) as usize;
        let mut data = Vec::with_capacity(len * frames);
        let mut descs = Vec::with_capacity(frames);
        for i in 0..frames {
            descs.push(DecodedRgbFrame {
                width,
                height,
                offset: i * len,
                len,
            });
            data.extend(std::iter::repeat_n(0u8, len));
        }
        DecodedVideoFrames::Rgb {
            video: DecodedRgbVideo::new(Bytes::from(data), descs),
            sample_fps: 2.0,
            sampling: Some(sampling(frames)),
        }
    }

    #[test]
    fn sampling_metadata_survives_the_cap_unchanged() {
        // Rescaled, left alone, and uncapped: the cap only touches pixels.
        for (decoded, cap) in [
            (rgb_video(1920, 1080, 3), Some(504)),
            (rgb_video(320, 240, 3), Some(1008)),
            (rgb_video(1920, 1080, 3), None),
        ] {
            let DecodedVideoFrames::Rgb {
                sample_fps,
                sampling: capped,
                ..
            } = cap_decoded_frames(decoded, cap)
            else {
                panic!("expected RGB");
            };
            assert_eq!(sample_fps, 2.0);
            assert_eq!(capped, Some(sampling(3)));
        }
    }

    /// A descriptor that disagrees with its buffer must not size the
    /// allocation: the capacity is clamped to the source buffer, and the
    /// per-frame bounds check then hands the clip back untouched.
    #[test]
    fn inconsistent_frame_descriptors_do_not_drive_the_allocation() {
        let small = (100 * 100 * 3) as usize;
        let big = (1920 * 1080 * 3) as usize;
        let data = vec![0u8; small + big];
        let frames = vec![
            // Inside the cap, so its `len` feeds the capacity sum directly,
            // and that `len` is nonsense.
            DecodedRgbFrame {
                width: 100,
                height: 100,
                offset: 0,
                len: isize::MAX as usize,
            },
            // Over the cap, so the "nothing to cap" early return does not fire.
            DecodedRgbFrame {
                width: 1920,
                height: 1080,
                offset: small,
                len: big,
            },
        ];
        let decoded = DecodedVideoFrames::Rgb {
            video: DecodedRgbVideo::new(Bytes::from(data), frames),
            sample_fps: 2.0,
            sampling: None,
        };

        let DecodedVideoFrames::Rgb { video, .. } = cap_decoded_frames(decoded, Some(504)) else {
            panic!("expected RGB");
        };
        // Left to downstream validation rather than reshaped or reallocated.
        assert_eq!(video.frames[0].len, isize::MAX as usize);
        assert_eq!(
            (video.frames[1].width, video.frames[1].height),
            (1920, 1080)
        );
    }

    #[test]
    fn capped_dimensions_fits_the_box_and_keeps_aspect() {
        // 16:9 source, long side capped to 504.
        assert_eq!(capped_dimensions(1920, 1080, 504), Some((504, 284)));
        // Portrait caps on height.
        assert_eq!(capped_dimensions(1080, 1920, 504), Some((284, 504)));
    }

    #[test]
    fn capped_dimensions_never_upscales() {
        assert_eq!(capped_dimensions(320, 240, 1008), None);
        assert_eq!(capped_dimensions(504, 284, 504), None);
    }

    #[test]
    fn rgb_frames_are_rescaled_and_stay_self_consistent() {
        // The raw path has no per-frame header, so every descriptor must agree
        // with the buffer it points into.
        let capped = cap_decoded_frames(rgb_video(1920, 1080, 3), Some(504));
        let DecodedVideoFrames::Rgb { video, .. } = capped else {
            panic!("expected the RGB representation to be preserved");
        };

        assert_eq!(video.frames.len(), 3);
        let mut expected_offset = 0;
        for frame in &video.frames {
            assert_eq!((frame.width, frame.height), (504, 284));
            assert_eq!(frame.len, (504 * 284 * 3) as usize);
            assert_eq!(frame.offset, expected_offset);
            assert!(video
                .data
                .get(frame.offset..frame.offset + frame.len)
                .is_some());
            expected_offset += frame.len;
        }
        assert_eq!(video.data.len(), expected_offset);
    }

    #[test]
    fn rgb_frames_within_the_cap_are_untouched() {
        let original = rgb_video(320, 240, 2);
        let capped = cap_decoded_frames(original, Some(1008));
        let DecodedVideoFrames::Rgb { video, .. } = capped else {
            panic!("expected RGB");
        };
        assert_eq!(video.frames[0].width, 320);
        assert_eq!(video.frames[0].height, 240);
    }

    #[test]
    fn absent_cap_leaves_frames_alone() {
        let capped = cap_decoded_frames(rgb_video(1920, 1080, 1), None);
        let DecodedVideoFrames::Rgb { video, .. } = capped else {
            panic!("expected RGB");
        };
        assert_eq!(
            (video.frames[0].width, video.frames[0].height),
            (1920, 1080)
        );
    }

    #[test]
    fn image_frames_are_rescaled_too() {
        // The PPM/DynamicImage backend must honour the same cap.
        let decoded = DecodedVideoFrames::Images {
            frames: vec![image::DynamicImage::new_rgb8(1920, 1080)],
            sample_fps: 2.0,
            sampling: Some(sampling(1)),
        };
        let DecodedVideoFrames::Images {
            frames,
            sampling: capped,
            ..
        } = cap_decoded_frames(decoded, Some(504))
        else {
            panic!("expected images");
        };
        assert_eq!((frames[0].width(), frames[0].height()), (504, 284));
        assert_eq!(capped, Some(sampling(1)));
    }
}

#[cfg(test)]
mod decode_limit_tests {
    use super::*;

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    0xEDB8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }

    /// A PNG whose header declares a `side` x `side` RGB8 image, with the
    /// smallest IDAT a decoder accepts as a start (the stored zlib block of a
    /// single filter byte): a few dozen bytes on the wire, `side * side * 3`
    /// bytes once decoded.
    fn png_declaring(side: u32) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&side.to_be_bytes());
        ihdr.extend_from_slice(&side.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png_chunk(&mut out, *b"IHDR", &ihdr);
        png_chunk(
            &mut out,
            *b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x01, 0x00, 0xFE, 0xFF, 0x00, 0x00, 0x01, 0x00, 0x01,
            ],
        );
        png_chunk(&mut out, *b"IEND", &[]);
        out
    }

    #[test]
    fn a_decoded_size_over_the_allocation_limit_is_refused_before_the_allocation() {
        // 30000 x 30000 x 3 = 2.7 GB declared by a 70-byte file.
        let bomb = png_declaring(30_000);
        match decode_image_bytes(&bomb, None, TransparencyPolicy::KeepAlpha) {
            Err(MediaConnectorError::Image(image::ImageError::Limits(_))) => {}
            other => panic!("expected the crate's limit error, got {other:?}"),
        }
        // The header is still readable on its own: the size probe does not
        // allocate the pixels.
        let size = encoded_image_size(&bomb, None).expect("header read");
        assert_eq!((size.width, size.height), (30_000, 30_000));
    }

    #[test]
    fn a_small_png_still_decodes_through_the_limit_check() {
        let mut png = Vec::new();
        image::RgbImage::from_pixel(3, 2, image::Rgb([10, 20, 30]))
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("encode");
        let image = decode_image_bytes(&png, None, TransparencyPolicy::KeepAlpha).expect("decode");
        assert_eq!((image.width(), image.height()), (3, 2));
    }
}

#[cfg(test)]
mod seek_decode_tests {
    use std::collections::HashSet;

    use super::*;

    fn cfg() -> VideoFetchConfig {
        VideoFetchConfig {
            min_frames: 4,
            max_frames: 8,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
        }
    }

    fn long_clip_metadata() -> VideoMetadata {
        VideoMetadata {
            width: 64,
            height: 48,
            duration_seconds: Some(36_000.0),
            source_fps: Some(30.0),
            total_frames: Some(1_080_000),
            container_frames: Some(1_080_000),
            from_container: false,
        }
    }

    /// 100 s of 64x48 at 30 fps as an mp4, a keyframe every 48 frames with
    /// two B-frames between references; `false` when ffmpeg is not on PATH.
    async fn generate_clip(path: &Path) -> bool {
        Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=30:duration=100",
                "-c:v",
                "mpeg4",
                "-g",
                "48",
                "-bf",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-y",
            ])
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|status| status.success())
    }

    /// `source` remuxed to start 7 s into its container's timeline.
    async fn remux_starting_late(source: &Path, path: &Path) -> bool {
        Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
            .arg(source)
            .args(["-c", "copy", "-output_ts_offset", "7", "-y"])
            .arg(path)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|status| status.success())
    }

    async fn have_probe_tool() -> bool {
        Command::new("ffprobe")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|status| status.success())
    }

    fn frame_bytes(video: &DecodedRgbVideo) -> Vec<(u32, u32, Vec<u8>)> {
        video
            .frame_refs()
            .expect("frame refs")
            .iter()
            .map(|frame| (frame.width, frame.height, frame.data.to_vec()))
            .collect()
    }

    /// Skipped when ffmpeg or ffprobe is not on PATH.
    #[tokio::test]
    async fn a_long_clip_sampled_sparsely_is_decoded_by_seeking_to_the_same_frames() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("clip.mp4");
        if !(generate_clip(&path).await && have_probe_tool().await) {
            return;
        }
        let input_bytes = fs::read(&path).await.expect("generated clip").len();
        let metadata = probe_video_metadata(&path).await.expect("metadata");
        assert_eq!(metadata.total_frames, Some(3000));

        let loader_cfg = VideoFetchConfig {
            sampling: FrameSampling::UpTo { max_frames: 8 },
            ..cfg()
        };
        for cfg in [cfg(), loader_cfg] {
            let selection = FrameSelection::from_metadata(metadata, cfg).expect("a selection");
            assert_eq!(selection.unique_count(), 8);
            let plan = seek_plan_for(&path, &selection)
                .await
                .expect("eight picks over 3000 frames are a clear win");
            assert_eq!(plan.segments.len(), 8);
            assert!(
                plan.decoded_frames() * 4 < 3000,
                "{} frames decoded",
                plan.decoded_frames()
            );

            // The same bytes as the sequential decode, pick for pick.
            let seeked = decode_video_with_ffmpeg_seek(&path, metadata, &selection, &plan)
                .await
                .expect("seek decode");
            let sequential = decode_video_with_ffmpeg_ppm(&path, cfg, metadata, Some(&selection))
                .await
                .expect("sequential decode");
            assert_eq!(frame_bytes(&seeked), frame_bytes(&sequential));
            assert_eq!(seeked.frames.len(), selection.frame_indices.len());
            let distinct: HashSet<Vec<u8>> = frame_bytes(&seeked)
                .into_iter()
                .map(|(_, _, data)| data)
                .collect();
            assert_eq!(distinct.len(), 8, "eight distinct source frames");

            // The route takes the plan and reports the sampling.
            match decode_video_with_ffmpeg(&path, input_bytes, cfg)
                .await
                .expect("decode")
            {
                DecodedVideoFrames::Rgb {
                    video, sampling, ..
                } => {
                    assert_eq!(frame_bytes(&video), frame_bytes(&sequential));
                    assert_eq!(sampling, Some(selection.sampling_info()));
                }
                DecodedVideoFrames::Images { .. } => {
                    panic!("the headed PNG runner is not the route for this clip")
                }
            }

            // A seek that lands past its picks leaves them missing: an error
            // the sequential decode answers, never another frame.
            let mut misplaced = plan.clone();
            misplaced.segments[1].seek_seconds = plan.segments[2].seek_seconds.clone();
            let error = decode_video_with_ffmpeg_seek(&path, metadata, &selection, &misplaced)
                .await
                .expect_err("a missing pick");
            assert!(!is_video_command_timeout(&error), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("produced 0 of its 1 picks: the seek did not land"),
                "{error}"
            );
        }

        // A container that starts 7 s into its timeline: the seeks are
        // measured from its start, the picks named by their own timestamps.
        let late = dir.path().join("late.mp4");
        assert!(remux_starting_late(&path, &late).await);
        let metadata = probe_video_metadata(&late).await.expect("metadata");
        let selection = FrameSelection::from_metadata(metadata, cfg()).expect("a selection");
        let plan = seek_plan_for(&late, &selection).await.expect("a plan");
        assert!(plan
            .segments
            .iter()
            .all(|segment| !segment.seek_seconds.starts_with('-')));
        let seeked = decode_video_with_ffmpeg_seek(&late, metadata, &selection, &plan)
            .await
            .expect("seek decode");
        let sequential = decode_video_with_ffmpeg_ppm(&late, cfg(), metadata, Some(&selection))
            .await
            .expect("sequential decode");
        assert_eq!(frame_bytes(&seeked), frame_bytes(&sequential));
    }

    /// Skipped when ffmpeg or ffprobe is not on PATH.
    #[tokio::test]
    async fn a_short_clip_keeps_the_sequential_decode() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("clip.mp4");
        if !(generate_clip(&path).await && have_probe_tool().await) {
            return;
        }
        let metadata = probe_video_metadata(&path).await.expect("metadata");
        // 3000 frames for 200 picks: fifteen frames a pick, no plan is looked into.
        let selection = FrameSelection::from_metadata(metadata, VideoFetchConfig::default())
            .expect("a selection");
        assert_eq!(selection.unique_count(), 200);
        assert!(seek_plan_for(&path, &selection).await.is_none());
    }

    #[test]
    fn a_seek_decode_enters_the_stream_at_the_position_and_keeps_its_timestamps() {
        let args: Vec<String> = ffmpeg_seek_decode_command(1, "1791.666667")
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-threads",
                "1",
                "-ss",
                "1791.666667",
                "-copyts",
                "-i"
            ]
        );
    }

    /// A run is bounded at its last pick: the trim before the `select` ends
    /// the filter graph, and the run, as soon as the decoder is past it, so a
    /// pick the seek missed costs the run its segment (the keyframe to the
    /// last pick) and not the rest of the stream.
    #[test]
    fn a_seek_run_ends_right_after_its_last_pick() {
        let segment = SeekSegment {
            seek_seconds: "1.600000".to_string(),
            pts: vec![24_576, 25_088],
            decoded_frames: 2,
        };
        let command = ffmpeg_seek_run_command(
            Path::new("clip.mp4"),
            &segment,
            18_560,
            FPS_MODE_PASSTHROUGH,
        );
        let args: Vec<String> = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        let input = args.iter().position(|arg| arg == "-i").expect("an input");
        assert_eq!(
            args[input + 1..].to_vec(),
            [
                "clip.mp4",
                "-vf",
                r"trim=end_pts=25089,select='eq(pts\,24576)+eq(pts\,25088)',format=rgba,format=rgb24",
                "-frames:v",
                "2",
                "-fps_mode",
                "passthrough",
                "-fs",
                "18560",
                "-f",
                "image2pipe",
                "-vcodec",
                "ppm",
                "-pix_fmt",
                "rgb24",
                "pipe:1"
            ]
        );
    }

    /// The cap is in pixels, so it follows the clip's size: ten hours at
    /// 30 fps are 1,080,000 source frames, 3.3 gigapixels at 64x48 and
    /// 2.2 terapixels at 1920x1080, over the terapixel.
    #[test]
    fn a_decode_past_the_work_cap_is_refused_before_it_starts() {
        let metadata = long_clip_metadata();
        let selection = FrameSelection::from_metadata(metadata, VideoFetchConfig::default())
            .expect("a selection");
        assert_eq!(selection.frame_indices.len(), 768);
        assert_eq!(selection.sequential_frames(), 1_080_000);
        assert!(
            ensure_decode_work_limit(selection.sequential_frames(), &selection, metadata).is_ok()
        );
        let full_hd = VideoMetadata {
            width: 1920,
            height: 1080,
            ..metadata
        };
        let error = ensure_decode_work_limit(selection.sequential_frames(), &selection, full_hd)
            .expect_err("ten hours of 1920x1080 at 30 fps are over the cap");
        assert!(
            is_video_budget_error(&error),
            "the refusal ends the decode; no fallback runner or resampling answers it"
        );
        let text = error.to_string();
        assert!(
            text.contains(
                "decoding 1080000 of its 1080000 source frames of 1920x1080, 2239488000000 pixels"
            ) && text.contains("SMG_VIDEO_MAX_DECODE_PIXELS=1000000000000")
                && text.contains("a clip of 36000 s"),
            "{text}"
        );
        // The frames one cap admits scale with the frame: four times as many
        // at 640x360 as at 1280x720.
        let hd = VideoMetadata {
            width: 1280,
            height: 720,
            ..metadata
        };
        assert!(ensure_decode_work_limit(1_085_069, &selection, hd).is_ok());
        assert!(ensure_decode_work_limit(1_085_070, &selection, hd).is_err());
        let sd = VideoMetadata {
            width: 640,
            height: 360,
            ..metadata
        };
        assert!(ensure_decode_work_limit(4_340_277, &selection, sd).is_ok());
        assert!(ensure_decode_work_limit(4_340_278, &selection, sd).is_err());
    }

    /// A container that overstates the stream's size is judged again on the
    /// probe's size before its refusal stands: the decoder's size fits the
    /// cap, so the decode goes on with it. A probe that states no size or
    /// cannot run leaves the refusal standing, a size the probe itself stated
    /// is not probed again, and a size under the cap asks no probe.
    #[tokio::test]
    async fn an_overstated_container_size_is_judged_again_on_the_probes_size() {
        let metadata = long_clip_metadata();
        let selection = FrameSelection::from_metadata(metadata, VideoFetchConfig::default())
            .expect("a selection");
        let overstated = VideoMetadata {
            width: 65_535,
            height: 65_535,
            from_container: true,
            ..metadata
        };
        let frames = 1_000;
        assert!(ensure_decode_work_limit(frames, &selection, overstated).is_err());
        let path = Path::new("overstated.mp4");
        let decoders = ProbedVideoInfo {
            width: Some(64),
            height: Some(48),
            duration_seconds: metadata.duration_seconds,
            source_fps: metadata.source_fps,
            total_frames: metadata.total_frames,
            container_frames: metadata.container_frames,
        };
        probe_switch::ANSWER.with(|answer| answer.set(Some(decoders)));
        let judged = decode_work_limit_on_the_decoders_size(frames, &selection, overstated, path)
            .await
            .expect("the decoder's size fits the cap");
        assert_eq!((judged.width, judged.height), (64, 48));
        assert!(!judged.from_container);
        // A probe that states no size leaves the refusal standing.
        probe_switch::ANSWER.with(|answer| {
            answer.set(Some(ProbedVideoInfo {
                width: Some(0),
                height: Some(0),
                ..decoders
            }));
        });
        let error = decode_work_limit_on_the_decoders_size(frames, &selection, overstated, path)
            .await
            .expect_err("no size from the probe: the container's refusal stands");
        assert!(is_video_budget_error(&error));
        probe_switch::ANSWER.with(|answer| answer.set(None));
        // So does a probe that cannot run.
        probe_switch::UNAVAILABLE.with(|off| off.set(true));
        let error = decode_work_limit_on_the_decoders_size(frames, &selection, overstated, path)
            .await
            .expect_err("no probe: the container's refusal stands");
        probe_switch::UNAVAILABLE.with(|off| off.set(false));
        assert!(is_video_budget_error(&error));
        // A size the probe itself stated is final: no second probe is asked.
        probe_switch::ANSWER.with(|answer| answer.set(Some(decoders)));
        let probed = VideoMetadata {
            from_container: false,
            ..overstated
        };
        assert!(
            decode_work_limit_on_the_decoders_size(frames, &selection, probed, path)
                .await
                .is_err()
        );
        probe_switch::ANSWER.with(|answer| answer.set(None));
        // A size under the cap goes on as it is, no probe asked.
        probe_switch::UNAVAILABLE.with(|off| off.set(true));
        let kept = decode_work_limit_on_the_decoders_size(frames, &selection, metadata, path)
            .await
            .expect("under the cap");
        probe_switch::UNAVAILABLE.with(|off| off.set(false));
        assert_eq!((kept.width, kept.height), (metadata.width, metadata.height));
    }

    #[test]
    fn a_run_past_the_process_budget_is_reported_in_the_clips_terms() {
        let metadata = long_clip_metadata();
        let selection = FrameSelection::from_metadata(metadata, VideoFetchConfig::default())
            .expect("a selection");
        let error = decode_budget_exceeded(
            MediaConnectorError::VideoDecode("ffmpeg timed out after 30.000 seconds".to_string()),
            &selection,
            metadata,
            54_000,
        );
        assert!(is_video_command_timeout(&error));
        let text = error.to_string();
        assert!(
            text.contains("decoding 54000 source frames of a clip of 36000 s to sample 768")
                && text.contains("SMG_VIDEO_PROCESS_TIMEOUT_SECS"),
            "{text}"
        );
        // Any other error is left as it is.
        let other = MediaConnectorError::PayloadTooLarge {
            media: "video",
            limit: 1,
        };
        assert!(matches!(
            decode_budget_exceeded(other, &selection, metadata, 1),
            MediaConnectorError::PayloadTooLarge { .. }
        ));
    }
}
