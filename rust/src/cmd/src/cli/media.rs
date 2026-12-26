// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Python's media access, fetching and decoding settings. The ones Python
//! reads from environment variables are hidden flags bound to them. The Rust
//! frontend fetches and decodes media through llm-multimodal with its own
//! settings, so each type accepts only the values that match what it does.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::builder::TypedValueParser as _;
use clap::{Args, ValueEnum};
use serde::Deserialize;
use vllm_chat::multimodal::MediaAccess;

use super::unsupported::{AtMost, Fixed, Noop, Unsupported};
use super::{parse_int, parse_int_flag};

/// Python's media settings, shared by the frontend and the render server,
/// which both fetch media.
#[derive(Clone, Debug, Default, Args, PartialEq, Eq, Deserialize)]
pub struct MediaArgs {
    /// Allowing API requests to read local images or videos from directories
    /// specified by the server file system. This is a security risk. Should
    /// only be enabled in trusted environments.
    #[arg(long)]
    #[serde(default)]
    pub allowed_local_media_path: Option<PathBuf>,

    /// If set, only media URLs that belong to this domain can be used for
    /// multi-modal inputs.
    #[arg(long, num_args = 1..)]
    #[serde(default)]
    pub allowed_media_domains: Option<Vec<String>>,

    /// Number of worker threads in the renderer thread pool. The pool is
    /// consumed by the async renderer path to parallelize tokenization, chat
    /// template rendering, and multimodal preprocessing across concurrent
    /// requests.
    ///
    /// The Rust frontend has no renderer pool; this bounds how many requests
    /// prepare media at once (default 4, like Python), each holding its
    /// fetched media and processed tensors in memory.
    #[arg(long)]
    #[serde(default)]
    pub renderer_num_workers: Option<NonZeroUsize>,

    /// Directory where Python caches downloaded media. The cache only saves
    /// downloads: Python fetches on a miss, and disables the cache with a
    /// warning when the directory is not writable. The Rust frontend has no
    /// media cache and fetches every time, so this is a no-op.
    #[arg(long, hide = true, env = "VLLM_MEDIA_CACHE")]
    #[serde(default)]
    pub media_cache: Option<Noop>,

    /// Total attempts per media URL. The Rust frontend defaults to one attempt.
    #[arg(
        long,
        hide = true,
        env = "VLLM_MEDIA_FETCH_MAX_RETRIES",
        value_parser = parse_int.try_map(MediaFetchRetries::try_from),
        allow_negative_numbers = true
    )]
    #[serde(default)]
    pub media_fetch_max_retries: Option<MediaFetchRetries>,

    /// Whether media URL fetches follow redirects (on by default). The Rust
    /// frontend always follows them, so only on is accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_MEDIA_URL_ALLOW_REDIRECTS",
        value_parser = parse_int_flag.try_map(Fixed::<true>::try_from)
    )]
    #[serde(default)]
    pub media_url_allow_redirects: Option<Fixed<true>>,

    /// `User-Agent` header sent when fetching media URLs. Unset or empty
    /// sends `vLLM/<version>`.
    #[arg(long, hide = true, env = "VLLM_MEDIA_USER_AGENT")]
    #[serde(default)]
    pub media_user_agent: Option<String>,

    /// Per-prompt budget, in bytes, for the tensors a multimodal processor
    /// produces and its scratch space; zero or less disables it. The Rust
    /// frontend has no such budget, so only zero or less is accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_MAX_MEDIA_PREPROCESSING_BYTES",
        value_parser = parse_int.try_map(AtMost::<0>::try_from),
        allow_negative_numbers = true
    )]
    #[serde(default)]
    pub max_media_preprocessing_bytes: Option<AtMost<0>>,

    /// Maximum decoded pixels of an image or a video frame. llm-multimodal
    /// applies its own decode limits, so no value is accepted.
    #[arg(long, hide = true, env = "VLLM_MAX_IMAGE_PIXELS")]
    #[serde(default)]
    pub max_image_pixels: Option<Unsupported>,

    /// Maximum decoded duration of an audio clip, in seconds.
    #[arg(long, hide = true, env = "VLLM_MAX_AUDIO_DECODE_DURATION_S")]
    #[serde(default)]
    pub max_audio_decode_duration_s: Option<Unsupported>,

    /// Maximum decoded size of an audio clip, in bytes.
    #[arg(long, hide = true, env = "VLLM_MAX_AUDIO_DECODE_BYTES")]
    #[serde(default)]
    pub max_audio_decode_bytes: Option<Unsupported>,

    /// Python's video loader, which picks the frames to decode (default
    /// `opencv`).
    #[arg(long, hide = true, env = "VLLM_VIDEO_LOADER_BACKEND")]
    #[serde(default)]
    pub video_loader_backend: Option<VideoLoaderBackend>,

    /// Python's media connector plugin (default `http`).
    #[arg(long, hide = true, env = "VLLM_MEDIA_CONNECTOR")]
    #[serde(default)]
    pub media_connector: Option<MediaConnector>,
}

impl MediaArgs {
    /// Access and fetch settings for media requests.
    pub fn media_access(&self) -> MediaAccess {
        MediaAccess {
            allowed_domains: self.allowed_media_domains.clone(),
            allowed_local_media_path: self.allowed_local_media_path.clone(),
            fetch_max_retries: self.media_fetch_max_retries.map_or(0, |retries| retries.0),
            user_agent: self.media_user_agent.clone().filter(|agent| !agent.is_empty()),
        }
    }

    /// How many requests may prepare media at once.
    pub fn media_concurrency(&self) -> NonZeroUsize {
        // Python's `DEFAULT_RENDERER_NUM_WORKERS`.
        const DEFAULT: NonZeroUsize = NonZeroUsize::new(4).unwrap();
        self.renderer_num_workers.unwrap_or(DEFAULT)
    }
}

/// Python counts the initial attempt; the media connector counts only retries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(try_from = "i64")]
pub struct MediaFetchRetries(u32);

impl TryFrom<i64> for MediaFetchRetries {
    type Error = String;

    fn try_from(attempts: i64) -> Result<Self, Self::Error> {
        u32::try_from(attempts.max(1) - 1)
            .map(Self)
            .map_err(|_| format!("too many media fetch attempts: {attempts}"))
    }
}

/// The video loaders the Rust frontend implements: it decodes with ffmpeg and
/// picks frames like Python's default `opencv` loader (`numpy.linspace` over
/// the clip), whose `cv2.VideoCapture` decodes through FFmpeg too. Python's
/// other loaders are plugins or sample frames differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoLoaderBackend {
    Opencv,
}

/// The media connectors the Rust frontend implements: its own HTTP fetching,
/// like Python's default `http`. Python's other connectors are plugins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaConnector {
    Http,
}
