// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Resident NVDEC decoder. Only host RGB and metadata cross this boundary.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};
use llm_multimodal::{
    FrameSampling, RawMedia, VideoClip, VideoFetchConfig, VideoSamplingInfo, VideoSource,
};
use serde::{Deserialize, Serialize};
use thiserror_ext::AsReport as _;
use tokio::sync::{Mutex, Semaphore};

use super::{GpuMemoryGb, MultimodalModelInfo, VideoBackend, VideoIoKwargs};
use crate::error::{Error, Result, bail_multimodal, multimodal};

const HEADER_LIMIT: u64 = 16384;
const DEFAULT_DECODED_BYTES: usize = 715_827_880;
// Bound whole requests, including all their clips, through preprocessing.
// Admission is independent of the Python GPU pool (which covers device memory).
const MAX_ACTIVE: usize = 4;
const MAX_PENDING: usize = 16;
const IO_TIMEOUT: Duration = Duration::from_secs(180);
const WORKER: &str = include_str!("gpu_video_worker.py");

fn decoded_byte_limit(value: Option<&std::ffi::OsStr>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(DEFAULT_DECODED_BYTES);
    };
    let limit = value
        .to_str()
        .and_then(|v| v.parse::<i64>().ok())
        .ok_or_else(|| multimodal!("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES must be an integer"))?;
    Ok(if limit > 0 {
        limit as usize
    } else {
        DEFAULT_DECODED_BYTES
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GpuVideoDecoderConfig {
    pub python: String,
    pub memory_gb: GpuMemoryGb,
}

impl Default for GpuVideoDecoderConfig {
    fn default() -> Self {
        Self {
            python: "python3".into(),
            memory_gb: GpuMemoryGb::default(),
        }
    }
}

pub(super) struct GpuVideoDecoder {
    config: GpuVideoDecoderConfig,
    worker: Arc<Mutex<Option<Worker>>>,
    admission: Arc<Semaphore>,
    pending: Arc<Semaphore>,
    max_decoded_bytes: usize,
}

struct Worker {
    child: Child,
    stream: BufReader<UnixStream>,
    _directory: tempfile::TempDir,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    fn start(config: &GpuVideoDecoderConfig) -> Result<Self> {
        let (parent, child) = UnixStream::pair().map_err(io_error)?;
        parent.set_read_timeout(Some(IO_TIMEOUT)).map_err(io_error)?;
        parent.set_write_timeout(Some(IO_TIMEOUT)).map_err(io_error)?;
        let stdin: OwnedFd = child.try_clone().map_err(io_error)?.into();
        let stdout: OwnedFd = child.into();
        let directory = tempfile::tempdir().map_err(io_error)?;
        let child = Command::new(&config.python)
            .env("TMPDIR", directory.path())
            .args(["-u", "-c", WORKER, &config.memory_gb.get().to_string()])
            .stdin(Stdio::from(stdin))
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(io_error)?;
        let mut worker = Self {
            child,
            stream: BufReader::new(parent),
            _directory: directory,
        };
        let ready: serde_json::Value = worker.header()?;
        if ready["ready"] != true
            || ready["budget_bytes"].as_u64()
                != Some((config.memory_gb.get() * 1_073_741_824.0) as u64)
        {
            bail_multimodal!("NVDEC helper did not initialize the configured GPU budget");
        }
        Ok(worker)
    }

    fn header<T: serde::de::DeserializeOwned>(&mut self) -> Result<T> {
        let mut line = String::new();
        self.stream
            .by_ref()
            .take(HEADER_LIMIT + 1)
            .read_line(&mut line)
            .map_err(io_error)?;
        if line.len() as u64 > HEADER_LIMIT || !line.ends_with('\n') {
            bail_multimodal!("invalid NVDEC helper response header");
        }
        serde_json::from_str(&line)
            .map_err(|error| multimodal!("invalid NVDEC helper response: {}", error.as_report()))
    }

    fn decode(&mut self, data: &[u8], options: DecodeOptions) -> Result<(Bytes, Decoded)> {
        let mut request = serde_json::to_vec(&options).expect("decoder options serialize");
        request.push(b'\n');
        self.stream.get_mut().write_all(&request).map_err(io_error)?;
        self.stream.get_mut().write_all(data).map_err(io_error)?;
        let response: Response = self.header()?;
        let decoded = match response {
            Response::Error { error } => return Err(Error::InvalidVideo { message: error }),
            Response::Decoded(decoded) => decoded,
        };
        let len = decoded.validate(options)?;
        let mut bytes = vec![0; len];
        self.stream.read_exact(&mut bytes).map_err(io_error)?;
        Ok((Bytes::from(bytes), decoded))
    }
}

fn io_error(error: std::io::Error) -> Error {
    multimodal!("NVDEC helper I/O failed: {}", error.as_report())
}

#[derive(Clone, Copy, Serialize)]
struct DecodeOptions {
    encoded_bytes: usize,
    num_frames: usize,
    fps: f64,
    max_decoded_bytes: usize,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Response {
    Error { error: String },
    Decoded(Decoded),
}

#[derive(Deserialize)]
struct Decoded {
    shape: [usize; 4],
    frame_indices: Vec<usize>,
    source_fps: f64,
    duration: f64,
    total_frames: usize,
}

impl Decoded {
    fn validate(&self, options: DecodeOptions) -> Result<usize> {
        let [frames, height, width, channels] = self.shape;
        let len = self.shape.iter().try_fold(1usize, |n, dim| n.checked_mul(*dim));
        if frames == 0
            || frames > options.num_frames
            || height == 0
            || width == 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize
            || channels != 3
            || self.frame_indices.len() != frames
            || self.frame_indices.iter().any(|i| *i >= self.total_frames)
            || self.frame_indices.windows(2).any(|pair| pair[0] >= pair[1])
            || !self.source_fps.is_finite()
            || self.source_fps <= 0.0
            || !self.duration.is_finite()
            || self.duration <= 0.0
            || len.is_none_or(|len| len > options.max_decoded_bytes)
        {
            bail_multimodal!("invalid or oversized NVDEC frame metadata");
        }
        Ok(len.unwrap())
    }
}

impl MultimodalModelInfo {
    pub(crate) fn configure_gpu_video(
        &mut self,
        options: VideoIoKwargs,
        config: &GpuVideoDecoderConfig,
    ) -> Result<()> {
        if options.backend != Some(VideoBackend::Pynvvideocodec) {
            if config.memory_gb.get() != 0.0 {
                bail_multimodal!("mm_ipc_gpu_memory_gb requires video.backend=pynvvideocodec");
            }
            return Ok(());
        }
        let supported = self.video.as_ref().is_some_and(|support| {
            matches!(support.spec.raw.name(), "nemotron_vl" | "nemotron_vl_tiled")
        });
        if !supported || config.memory_gb.get() <= 0.0 {
            bail_multimodal!(
                "pynvvideocodec requires a Nemotron video model and a positive mm_ipc_gpu_memory_gb"
            );
        }
        self.gpu_video_decoder = Some(Arc::new(GpuVideoDecoder {
            config: config.clone(),
            worker: Arc::new(Mutex::new(None)),
            admission: Arc::new(Semaphore::new(MAX_ACTIVE)),
            pending: Arc::new(Semaphore::new(MAX_PENDING)),
            max_decoded_bytes: decoded_byte_limit(
                std::env::var_os("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES").as_deref(),
            )?,
        }));
        Ok(())
    }

    pub(crate) async fn initialize_gpu_decoder(&self) -> Result<()> {
        if let Some(decoder) = self.gpu_video_decoder.as_ref() {
            let decoder = Arc::clone(decoder);
            let mut guard = decoder.worker.clone().lock_owned().await;
            tokio::task::spawn_blocking(move || {
                if guard.is_none() {
                    *guard = Some(Worker::start(&decoder.config)?);
                }
                Ok::<(), Error>(())
            })
            .await
            .map_err(|error| {
                multimodal!("NVDEC initialization task failed: {}", error.as_report())
            })??;
        }
        Ok(())
    }
}

/// A single request's cache misses share one decoded RGB budget. Keep the
/// permit alive even if the caller cancels an in-flight blocking I/O task.
pub(super) struct DecodeBatch {
    decoder: Arc<GpuVideoDecoder>,
    permit: Arc<tokio::sync::OwnedSemaphorePermit>,
    remaining: usize,
}

impl GpuVideoDecoder {
    pub(super) async fn admit(self: &Arc<Self>) -> Result<DecodeBatch> {
        let _pending = self.pending.clone().try_acquire_owned().map_err(|_| Error::GpuVideoBusy)?;
        let permit = tokio::time::timeout(IO_TIMEOUT, self.admission.clone().acquire_owned())
            .await
            .map_err(|_| Error::GpuVideoBusy)?
            .map_err(|_| Error::GpuVideoBusy)?;
        Ok(DecodeBatch {
            decoder: self.clone(),
            permit: Arc::new(permit),
            remaining: self.max_decoded_bytes,
        })
    }
}

// Blocking preprocessing may outlive a cancelled request. Tie admission
// to the RGB allocation so the next request cannot reuse its slot early.
struct AdmittedRgb {
    pixels: Bytes,
    _permit: Arc<tokio::sync::OwnedSemaphorePermit>,
}

impl AsRef<[u8]> for AdmittedRgb {
    fn as_ref(&self) -> &[u8] {
        &self.pixels
    }
}

impl DecodeBatch {
    pub(super) async fn decode(
        &mut self,
        raw: RawMedia<VideoSource>,
        cfg: VideoFetchConfig,
        key: String,
    ) -> Result<Arc<VideoClip>> {
        if cfg.max_long_side_pixel.is_some() {
            return Err(Error::UnsupportedMultimodalContent(
                "video resizing with NVDEC",
            ));
        }
        let sampling = cfg.sampling;
        let FrameSampling::UpTo { max_frames } = sampling else {
            bail_multimodal!("NVDEC bridge requires a uniform video sampler");
        };
        let decoder = self.decoder.clone();
        let permit = self.permit.clone();
        let decode_options = DecodeOptions {
            encoded_bytes: raw.bytes.len(),
            num_frames: max_frames,
            fps: cfg.loader_fps.unwrap_or(-1.0),
            max_decoded_bytes: self.remaining,
        };
        let mut guard = decoder.worker.clone().lock_owned().await;
        let (clip, size) = tokio::task::spawn_blocking(move || {
            if guard.is_none() {
                *guard = Some(Worker::start(&decoder.config)?);
            }
            let result = guard.as_mut().unwrap().decode(&raw.bytes, decode_options);
            if result.as_ref().is_err_and(|e| !matches!(e, Error::InvalidVideo { .. })) {
                *guard = None;
            }
            let (bytes, decoded) = result?;
            let [frames, height, width, _] = decoded.shape;
            let frame_len = width * height * 3;
            let size = bytes.len();
            let rgb = DecodedRgbVideo::new(
                Bytes::from_owner(AdmittedRgb {
                    pixels: bytes,
                    _permit: permit,
                }),
                (0..frames)
                    .map(|i| DecodedRgbFrame {
                        width: width as u32,
                        height: height as u32,
                        offset: i * frame_len,
                        len: frame_len,
                    })
                    .collect(),
            );
            // The tracker already supplied the cache key. Keep only the decoded pixels.
            let mut clip = VideoClip::new_rgb(rgb, Bytes::new(), raw.source, key).with_sampling(
                Some(VideoSamplingInfo {
                    source_fps: decoded.source_fps,
                    frame_indices: decoded.frame_indices,
                }),
            );
            clip.sample_fps = frames as f64 / decoded.duration;
            Ok::<_, Error>((Arc::new(clip), size))
        })
        .await
        .map_err(|error| multimodal!("NVDEC decode task failed: {}", error.as_report()))??;
        self.remaining -= size;
        Ok(clip)
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn fake_python(script: &str) -> (tempfile::TempDir, GpuVideoDecoderConfig) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("python");
        std::fs::write(&path, format!("#!/usr/bin/env python3\n{script}")).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        let config = GpuVideoDecoderConfig {
            python: path.to_string_lossy().into(),
            memory_gb: serde_json::from_str("1").unwrap(),
        };
        (dir, config)
    }

    /// Use the production wire loop with a scripted stand-in for GPU decoding.
    fn fake_decoder(script: &str) -> (tempfile::TempDir, GpuVideoDecoderConfig) {
        fake_python(&format!(
            r#"
import sys
worker = {{"__name__": "test_worker"}}
exec(sys.argv[3], worker)
{script}
def decode(data, request):
    shape, pixels = decode_frames(data, request)
    metadata = {{'fps':1.0, 'duration':1.0, 'frames_indices':[0], 'total_num_frames':1}}
    return worker['frame_header'](shape, metadata), pixels
worker['reply'](sys.stdout.buffer, {{'ready':True, 'budget_bytes':1073741824}})
worker['serve'](sys.stdin.buffer, sys.stdout.buffer, decode)
"#
        ))
    }

    fn gpu_info(config: &GpuVideoDecoderConfig) -> (MultimodalModelInfo, VideoIoKwargs) {
        let options = serde_json::from_str::<super::super::MediaIoKwargs>(
            r#"{"video":{"backend":"pynvvideocodec","fps":1}}"#,
        )
        .unwrap()
        .video;
        let mut info = super::super::tests::nemotron_omni_info();
        info.configure_gpu_video(options, config).unwrap();
        (info, options)
    }

    #[test]
    fn operator_budget_can_raise_or_lower_the_default() {
        for (value, expected) in [
            (None, DEFAULT_DECODED_BYTES),
            (Some("12"), 12),
            (Some("0"), DEFAULT_DECODED_BYTES),
            (Some("-1"), DEFAULT_DECODED_BYTES),
            (Some("2147483648"), 2_147_483_648),
        ] {
            assert_eq!(
                decoded_byte_limit(value.map(std::ffi::OsStr::new)).unwrap(),
                expected
            );
        }
        decoded_byte_limit(Some(std::ffi::OsStr::new("invalid"))).unwrap_err();
    }

    #[test]
    fn worker_keeps_framing_after_invalid_input_and_rejects_oversized_reply() {
        let (_dir, config) = fake_decoder(
            r#"
def decode_frames(data, request):
    if data == b'bad!': raise ValueError('invalid video')
    if data == b'huge': return [1,2,3,3], bytes(range(18))
    return [1,2,2,3], bytes(range(12))
"#,
        );
        let mut worker = Worker::start(&config).unwrap();
        let options = DecodeOptions {
            encoded_bytes: 4,
            num_frames: 8,
            fps: 2.0,
            max_decoded_bytes: 12,
        };
        assert!(matches!(
            worker.decode(b"bad!", options),
            Err(Error::InvalidVideo { .. })
        ));
        let (bytes, _) = worker.decode(b"good", options).unwrap();
        assert_eq!(bytes.as_ref(), &(0..12).collect::<Vec<u8>>());
        let error = worker.decode(b"huge", options).err().unwrap();
        assert!(error.as_report().to_string().contains("oversized NVDEC"));
    }

    #[tokio::test]
    async fn video_batch_enforces_shared_limit_and_recovers_after_decoder_crash() {
        let (_dir, config) = fake_decoder(
            r#"
seen_invalid = False
def decode_frames(data, request):
    global seen_invalid
    if data == b'bad':
        seen_invalid = True
        raise ValueError('invalid video')
    if data == b'crash': raise SystemExit(1)
    return [1,2,2,3], bytes([seen_invalid])*12 if data == b'probe' else data[:1]*12
"#,
        );
        let (info, _) = gpu_info(&config);
        let decoder = info.gpu_video_decoder.as_ref().unwrap();
        let mut batch = decoder.admit().await.unwrap();
        for (data, pixel) in [(&b"a"[..], b'a'), (b"b", b'b')] {
            let clip = decode(&mut batch, data).await.unwrap();
            assert!(clip.raw_bytes.is_empty());
            assert_eq!(clip.rgb_video().unwrap().data.as_ref(), &[pixel; 12]);
        }
        decode(&mut batch, b"crash").await.unwrap_err();
        decode(&mut batch, b"c").await.unwrap();
        assert!(matches!(
            decode(&mut batch, b"bad").await,
            Err(Error::InvalidVideo { .. })
        ));
        let probe = decode(&mut batch, b"probe").await.unwrap();
        assert_eq!(probe.rgb_video().unwrap().data.as_ref(), &[1; 12]);
        batch.remaining = 20;
        decode(&mut batch, b"a").await.unwrap();
        let error = decode(&mut batch, b"b").await.unwrap_err();
        assert!(error.as_report().to_string().contains("oversized NVDEC"));
    }

    async fn decode(batch: &mut DecodeBatch, data: &[u8]) -> Result<Arc<VideoClip>> {
        batch
            .decode(
                RawMedia {
                    bytes: data.to_vec().into(),
                    source: VideoSource::InlineBytes,
                },
                VideoFetchConfig {
                    sampling: FrameSampling::UpTo { max_frames: 256 },
                    loader_fps: Some(2.),
                    ..Default::default()
                },
                "test".into(),
            )
            .await
    }

    #[tokio::test]
    async fn warm_video_does_not_need_decoder_admission() {
        use llm_multimodal::MediaContentPart;
        use vllm_engine_core_client::protocol::dtype::ModelDtype;
        let (_dir, config) = fake_decoder(
            r#"
def decode_frames(data, request):
    assert request['fps'] == 1
    return [1,40,80,3], b'x'*(40*80*3)
"#,
        );
        let (info, options) = gpu_info(&config);
        let cache = super::super::cache::test_shm_cache();
        let prepare = async || {
            let pins = cache.pins();
            let part = MediaContentPart::VideoData {
                data: vec![42],
                mime_type: None,
                uuid: Some("clip".into()),
            };
            let fetched = info.fetch_raw_media(vec![part], Some(&pins), options).await?;
            info.prepare_videos(fetched.videos, ModelDtype::Float32, Some(&pins)).await
        };
        prepare().await.unwrap();
        // Saturate the queue. An eager decode would fail even on a cache hit.
        let decoder = info.gpu_video_decoder.as_ref().unwrap();
        let _busy = decoder.pending.acquire_many(MAX_PENDING as u32).await.unwrap();
        prepare().await.unwrap();
    }

    #[test]
    fn full_hd_uses_configured_host_budget() {
        let options = DecodeOptions {
            encoded_bytes: 1,
            num_frames: 256,
            fps: 2.,
            max_decoded_bytes: decoded_byte_limit(Some("2147483648".as_ref())).unwrap(),
        };
        let frames = Decoded {
            shape: [256, 1080, 1920, 3],
            frame_indices: (0..256).collect(),
            source_fps: 2.,
            duration: 128.,
            total_frames: 256,
        };
        assert_eq!(frames.validate(options).unwrap(), 1_592_524_800);
        frames
            .validate(DecodeOptions {
                max_decoded_bytes: DEFAULT_DECODED_BYTES,
                ..options
            })
            .unwrap_err();
    }

    #[tokio::test]
    async fn admission_follows_rgb_until_preprocessing_releases_it() {
        let (_dir, config) =
            fake_decoder("def decode_frames(data, request): return [1,2,2,3], b'x'*12");
        let (info, _) = gpu_info(&config);
        let decoder = info.gpu_video_decoder.as_ref().unwrap();
        let mut batch = decoder.admit().await.unwrap();
        let clip = decode(&mut batch, b"x").await.unwrap();
        let pixels = clip.rgb_video().unwrap().data.clone();
        drop(clip);
        drop(batch);
        assert_eq!(decoder.admission.available_permits(), MAX_ACTIVE - 1);
        drop(pixels);
        assert_eq!(decoder.admission.available_permits(), MAX_ACTIVE);
    }

    #[tokio::test]
    async fn cancelled_caller_retains_admission_until_the_decoder_finishes() {
        let control = tempfile::tempdir().unwrap();
        let path = control.path().join("control.sock");
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let script = format!("CONTROL={}\n", serde_json::to_string(&path).unwrap())
            + r#"
import socket
def decode_frames(data, request):
    with socket.socket(socket.AF_UNIX) as c:
        c.connect(CONTROL); c.sendall(b'S'); c.recv(1)
    return [1,2,2,3], b'x'*12
"#;
        let (_dir, config) = fake_decoder(&script);
        let (info, _) = gpu_info(&config);
        let info = Arc::new(info);
        let admission = info.gpu_video_decoder.as_ref().unwrap().admission.clone();
        let task = tokio::spawn(async move {
            let mut batch = info.gpu_video_decoder.as_ref().unwrap().admit().await.unwrap();
            decode(&mut batch, b"x").await
        });
        let mut connection = tokio::task::spawn_blocking(move || {
            let (mut connection, _) = listener.accept().unwrap();
            let mut byte = [0];
            connection.read_exact(&mut byte).unwrap();
            assert_eq!(&byte, b"S");
            connection
        })
        .await
        .unwrap();
        assert_eq!(admission.available_permits(), 3);
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        let retained = admission.available_permits() == 3;
        connection.write_all(b"G").unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(5), admission.acquire_many(4))
            .await
            .unwrap()
            .unwrap();
        drop(permit);
        assert!(
            retained,
            "cancelled decode released its memory admission early"
        );
    }

    #[tokio::test]
    async fn saturated_decoder_rejects_before_starting_python() {
        let (info, _) = gpu_info(&GpuVideoDecoderConfig {
            python: "/does/not/exist".into(),
            memory_gb: serde_json::from_str("1").unwrap(),
        });
        let decoder = info.gpu_video_decoder.as_ref().unwrap();
        let _permit = decoder.pending.acquire_many(MAX_PENDING as u32).await.unwrap();
        let error = decoder.admit().await.err().unwrap();
        assert!(matches!(error, Error::GpuVideoBusy));
        assert!(matches!(error.kind(), crate::error::ErrorKind::Unavailable));
        assert!(decoder.worker.lock().await.is_none());
    }

    #[test]
    fn startup_refuses_unaccounted_budget_or_truncated_protocol() {
        for script in [
            "print('{\"ready\":true,\"budget_bytes\":1}', flush=True)",
            "print('x'*16385, flush=True)",
            "pass",
        ] {
            let (_dir, config) = fake_python(script);
            assert!(Worker::start(&config).is_err());
        }
    }

    #[test]
    fn gpu_backend_requires_matching_startup_model_and_budget() {
        use super::super::tests::{nemotron_omni_info, qwen3_vl_info};
        let gpu = serde_json::from_str::<super::super::MediaIoKwargs>(
            r#"{"video":{"backend":"pynvvideocodec"}}"#,
        )
        .unwrap()
        .video;
        assert!(
            nemotron_omni_info()
                .configure_gpu_video(gpu, &GpuVideoDecoderConfig::default())
                .is_err()
        );
        let config = GpuVideoDecoderConfig {
            memory_gb: serde_json::from_str("1").unwrap(),
            ..Default::default()
        };
        assert!(qwen3_vl_info().configure_gpu_video(gpu, &config).is_err());
        assert!(
            nemotron_omni_info()
                .configure_gpu_video(VideoIoKwargs::default(), &config)
                .is_err()
        );
    }
}
