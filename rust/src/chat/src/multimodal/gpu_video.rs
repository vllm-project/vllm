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
use llm_multimodal::VideoFetchConfig;
use llm_multimodal::hasher::hash_video_with_config;
use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};
use llm_multimodal::{FrameSampling, MediaContentPart, MediaSource, VideoClip, VideoSamplingInfo};
use serde::{Deserialize, Serialize};
use thiserror_ext::AsReport as _;
use tokio::sync::{Mutex, Semaphore};

use super::{GpuMemoryGb, MultimodalModelInfo, VideoBackend, VideoIoKwargs};
use crate::error::{Error, Result, bail_multimodal, multimodal};

const HEADER_LIMIT: u64 = 16384;
const MAX_ENCODED_BYTES: usize = 256 * 1024 * 1024;
const MAX_DECODED_BYTES: usize = 715_827_880;
const IO_TIMEOUT: Duration = Duration::from_secs(180);
const WORKER: &str = include_str!("gpu_video_worker.py");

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

#[derive(Default)]
pub(super) struct FetchedGpuVideos {
    pub clips: Vec<Arc<VideoClip>>,
    pub uuids: Vec<Option<String>>,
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
            admission: Arc::new(Semaphore::new(4)),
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

    pub(super) async fn fetch_gpu_videos(
        &self,
        parts: &mut Vec<MediaContentPart>,
        options: VideoIoKwargs,
    ) -> Result<FetchedGpuVideos> {
        let enabled = self.gpu_video_decoder.is_some();
        if options
            .backend
            .is_some_and(|backend| (backend == VideoBackend::Pynvvideocodec) != enabled)
        {
            return Err(Error::UnsupportedMultimodalContent(
                "per-request video backend changes",
            ));
        }
        let mut fetched = FetchedGpuVideos::default();
        if !enabled {
            return Ok(fetched);
        }
        let model_policy = self.video_sampling_policy().expect("configured video model");
        let sampling = options.sampling(model_policy.0)?;
        let mut remaining = MAX_DECODED_BYTES;
        for mut part in std::mem::take(parts) {
            options.prepare_part(&mut part, sampling, model_policy)?;
            let (source, uuid) = match part {
                MediaContentPart::VideoUrl {
                    url,
                    uuid,
                    fps,
                    max_long_side_pixel,
                } => {
                    if fps.is_some() || max_long_side_pixel.is_some() {
                        return Err(Error::UnsupportedMultimodalContent(
                            "video URL resize/fps extensions with NVDEC",
                        ));
                    }
                    let source = if url.starts_with("data:video/")
                        || reqwest_0_13::Url::parse(&url)
                            .is_ok_and(|parsed| parsed.scheme() == "data")
                    {
                        MediaSource::DataUrl(url)
                    } else {
                        MediaSource::Url(url)
                    };
                    (source, uuid)
                }
                MediaContentPart::VideoData { data, uuid, .. } => {
                    (MediaSource::InlineBytes(data), uuid)
                }
                other => {
                    parts.push(other);
                    continue;
                }
            };
            let clip = self.fetch_gpu_video(source, options, remaining).await?;
            remaining -= clip.rgb_video().expect("NVDEC RGB frames").data.len();
            fetched.uuids.push(uuid.map(|uuid| format!("nvdec:{uuid}")));
            fetched.clips.push(clip);
        }
        Ok(fetched)
    }

    pub(super) async fn fetch_gpu_video(
        &self,
        source: MediaSource,
        options: VideoIoKwargs,
        remaining: usize,
    ) -> Result<Arc<VideoClip>> {
        let decoder =
            Arc::clone(self.gpu_video_decoder.as_ref().expect("configured NVDEC backend"));
        // Bound fetches and queued encoded buffers independently of the decoder lock.
        let permit =
            decoder.admission.clone().try_acquire_owned().map_err(|_| Error::GpuVideoBusy)?;
        let raw = self.media_connector.fetch_video_bytes(source).await?;
        if raw.bytes.is_empty() || raw.bytes.len() > MAX_ENCODED_BYTES {
            return Err(Error::InvalidVideo {
                message: "encoded video exceeds the NVDEC bridge limit".into(),
            });
        }
        let (sampling, _) = self.video_sampling_policy().expect("configured video model");
        let FrameSampling::UpTo { max_frames } = options.sampling(sampling)? else {
            bail_multimodal!("NVDEC bridge requires a uniform video sampler");
        };
        let decode_options = DecodeOptions {
            encoded_bytes: raw.bytes.len(),
            num_frames: max_frames,
            fps: options.fps.map_or(-1.0, |fps| fps.get()),
            max_decoded_bytes: remaining.min(MAX_DECODED_BYTES),
        };
        let mut guard = decoder.worker.clone().lock_owned().await;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if guard.is_none() {
                *guard = Some(Worker::start(&decoder.config)?);
            }
            let hash = format!(
                "nvdec:{}",
                hash_video_with_config(
                    &raw.bytes,
                    &VideoFetchConfig {
                        sampling: options.sampling(sampling)?,
                        loader_fps: options.fps.map(|fps| fps.get()),
                        ..VideoFetchConfig::default()
                    }
                )
            );
            let result = guard.as_mut().unwrap().decode(&raw.bytes, decode_options);
            if result.as_ref().is_err_and(|e| !matches!(e, Error::InvalidVideo { .. })) {
                *guard = None;
            }
            let (bytes, decoded) = result?;
            let [frames, height, width, _] = decoded.shape;
            let frame_len = width * height * 3;
            let rgb = DecodedRgbVideo::new(
                bytes,
                (0..frames)
                    .map(|i| DecodedRgbFrame {
                        width: width as u32,
                        height: height as u32,
                        offset: i * frame_len,
                        len: frame_len,
                    })
                    .collect(),
            );
            // Native preprocessing only needs RGB; release encoded bytes after hashing.
            let mut clip = VideoClip::new_rgb(rgb, Bytes::new(), raw.source, hash).with_sampling(
                Some(VideoSamplingInfo {
                    source_fps: decoded.source_fps,
                    frame_indices: decoded.frame_indices,
                }),
            );
            clip.sample_fps = frames as f64 / decoded.duration;
            Ok(Arc::new(clip))
        })
        .await
        .map_err(|error| multimodal!("NVDEC decode task failed: {}", error.as_report()))?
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

    #[test]
    fn worker_keeps_framing_after_invalid_input_and_rejects_oversized_reply() {
        let (_dir, config) = fake_python(
            r#"
import json, sys
r, w = sys.stdin.buffer, sys.stdout.buffer
def reply(x):
    w.write(json.dumps(x).encode()+b'\n'); w.flush()
reply({'ready':True, 'budget_bytes':1073741824})
for line in r:
    request=json.loads(line)
    data=r.read(request['encoded_bytes'])
    if data == b'bad':
        reply({'error':'invalid video'})
        continue
    shape = [1,2,2,3] if data == b'good' else [256,4294967295,4294967295,3]
    reply({'shape':shape, 'frame_indices':[0], 'source_fps':1.0, 'duration':1.0, 'total_frames':1})
    if data == b'good':
        w.write(bytes(range(12))); w.flush()
"#,
        );
        let mut worker = Worker::start(&config).unwrap();
        let options = DecodeOptions {
            encoded_bytes: 3,
            num_frames: 8,
            fps: 2.0,
            max_decoded_bytes: 12,
        };
        assert!(matches!(
            worker.decode(b"bad", options),
            Err(Error::InvalidVideo { .. })
        ));
        let (bytes, decoded) = worker
            .decode(
                b"good",
                DecodeOptions {
                    encoded_bytes: 4,
                    ..options
                },
            )
            .unwrap();
        assert_eq!(bytes.as_ref(), &(0..12).collect::<Vec<u8>>());
        assert_eq!(decoded.frame_indices, [0]);
        let error = worker
            .decode(
                b"huge",
                DecodeOptions {
                    encoded_bytes: 4,
                    ..options
                },
            )
            .err()
            .unwrap();
        assert!(error.as_report().to_string().contains("oversized NVDEC"));
    }

    #[tokio::test]
    async fn mixed_media_keeps_video_order_and_recovers_after_decoder_crash() {
        use super::super::tests::nemotron_omni_info;
        let (_dir, config) = fake_python(
            r#"
import json, sys
r,w=sys.stdin.buffer,sys.stdout.buffer
def reply(x):
    w.write(json.dumps(x).encode()+b'\n'); w.flush()
reply({'ready':True,'budget_bytes':1073741824})
for line in r:
    q=json.loads(line); data=r.read(q['encoded_bytes'])
    if data == b'crash': sys.exit(1)
    reply({'shape':[1,2,2,3], 'frame_indices':[0], 'source_fps':1.0, 'duration':1.0, 'total_frames':1})
    w.write(data[:1]*12); w.flush()
"#,
        );
        let options = serde_json::from_str::<super::super::MediaIoKwargs>(
            r#"{"video":{"backend":"pynvvideocodec","fps":1}}"#,
        )
        .unwrap()
        .video;
        let mut info = nemotron_omni_info();
        info.configure_gpu_video(options, &config).unwrap();
        let video = |data: &[u8], uuid: &str| MediaContentPart::VideoData {
            data: data.to_vec(),
            mime_type: None,
            uuid: Some(uuid.into()),
        };
        let mut image = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(2, 2)
            .write_to(&mut image, image::ImageFormat::Png)
            .unwrap();
        let parts = vec![
            video(b"a", "one"),
            MediaContentPart::ImageData {
                data: image.into_inner(),
                mime_type: None,
                detail: None,
                uuid: Some("image".into()),
            },
            MediaContentPart::VideoUrl {
                url: Arc::new("data:video/mp4;base64,Yg==".into()),
                uuid: Some("two".into()),
                fps: None,
                max_long_side_pixel: None,
            },
        ];
        let fetched = info.fetch_media(parts, options).await.unwrap();
        assert_eq!(fetched.images.len(), 1);
        assert_eq!(fetched.image_uuids, [Some("image".into())]);
        assert_eq!(fetched.videos.len(), 2);
        assert!(fetched.videos.iter().all(|clip| clip.raw_bytes.is_empty()));
        assert_eq!(
            fetched.videos[0].rgb_video().unwrap().data.as_ref(),
            b"aaaaaaaaaaaa"
        );
        assert_eq!(
            fetched.videos[1].rgb_video().unwrap().data.as_ref(),
            b"bbbbbbbbbbbb"
        );
        assert_ne!(fetched.video_uuids[0], fetched.video_uuids[1]);
        assert!(fetched.video_uuids.iter().all(|id| id.as_ref().unwrap().starts_with("nvdec:")));
        let case_url = MediaContentPart::VideoUrl {
            url: Arc::new("DaTa:video/mp4;base64,Yw==".into()),
            uuid: None,
            fps: None,
            max_long_side_pixel: None,
        };
        let case = info.fetch_media(vec![case_url], options).await.unwrap();
        assert_eq!(
            case.videos[0].rgb_video().unwrap().data.as_ref(),
            b"cccccccccccc"
        );
        let pid = info
            .gpu_video_decoder
            .as_ref()
            .unwrap()
            .worker
            .lock()
            .await
            .as_ref()
            .unwrap()
            .child
            .id();
        assert!(info.fetch_media(vec![video(b"crash", "crash")], options).await.is_err());
        let recovered = info.fetch_media(vec![video(b"c", "three")], options).await.unwrap();
        assert_eq!(
            recovered.videos[0].rgb_video().unwrap().data.as_ref(),
            b"cccccccccccc"
        );
        assert_ne!(
            pid,
            info.gpu_video_decoder
                .as_ref()
                .unwrap()
                .worker
                .lock()
                .await
                .as_ref()
                .unwrap()
                .child
                .id()
        );
    }

    #[tokio::test]
    async fn cancelled_caller_retains_admission_until_the_decoder_finishes() {
        use super::super::tests::nemotron_omni_info;
        let control = tempfile::tempdir().unwrap();
        let path = control.path().join("control.sock");
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let script = format!("CONTROL={}\n", serde_json::to_string(&path).unwrap())
            + r#"
import json, socket, sys
r,w=sys.stdin.buffer,sys.stdout.buffer
def reply(x):
    w.write(json.dumps(x).encode()+b'\n'); w.flush()
reply({'ready':True,'budget_bytes':1073741824})
q=json.loads(r.readline()); r.read(q['encoded_bytes'])
c=socket.socket(socket.AF_UNIX); c.connect(CONTROL); c.sendall(b'S'); c.recv(1)
reply({'shape':[1,2,2,3], 'frame_indices':[0], 'source_fps':1.0, 'duration':1.0, 'total_frames':1})
w.write(b'x'*12); w.flush()
"#;
        let (_dir, config) = fake_python(&script);
        let options = serde_json::from_str::<super::super::MediaIoKwargs>(
            r#"{"video":{"backend":"pynvvideocodec"}}"#,
        )
        .unwrap()
        .video;
        let mut info = nemotron_omni_info();
        info.configure_gpu_video(options, &config).unwrap();
        let info = Arc::new(info);
        let admission = info.gpu_video_decoder.as_ref().unwrap().admission.clone();
        let task = tokio::spawn(async move {
            info.fetch_gpu_video(MediaSource::InlineBytes(b"x".to_vec()), options, 100)
                .await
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
    async fn saturated_decoder_rejects_before_fetching_or_starting_python() {
        use super::super::tests::nemotron_omni_info;
        let mut info = nemotron_omni_info();
        let options = serde_json::from_str::<super::super::MediaIoKwargs>(
            r#"{"video":{"backend":"pynvvideocodec"}}"#,
        )
        .unwrap()
        .video;
        info.configure_gpu_video(
            options,
            &GpuVideoDecoderConfig {
                python: "/does/not/exist".into(),
                memory_gb: serde_json::from_str("1").unwrap(),
            },
        )
        .unwrap();
        let decoder = info.gpu_video_decoder.as_ref().unwrap();
        let _permit = decoder.admission.acquire_many(4).await.unwrap();
        let error = info
            .fetch_gpu_video(MediaSource::InlineBytes(Vec::new()), options, 100)
            .await
            .unwrap_err();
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
        let (_dir, config) =
            fake_python("print('{\"ready\":true,\"budget_bytes\":1073741824}', flush=True)");
        assert!(qwen3_vl_info().configure_gpu_video(gpu, &config).is_err());
        assert!(
            nemotron_omni_info()
                .configure_gpu_video(VideoIoKwargs::default(), &config)
                .is_err()
        );
    }
}
