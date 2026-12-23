// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Client of vLLM's Python multimodal processor, which the Python launcher runs
//! in a process of its own (`vllm/entrypoints/launchers/mm_processor.py`).

use std::collections::HashMap;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use bytes::Bytes;
use futures::StreamExt as _;
use serde::Deserialize;
use thiserror_ext::AsReport as _;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info};
use vllm_chat::multimodal::{MultimodalProcessor, ProcessedPrompt, ProcessorModality};
use vllm_chat::{Error, ErrorKind, MediaContentPart, Result};
use vllm_engine_core_client::adopt_listener;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmModality};
use vllm_engine_core_client::protocol::{decode_msgpack, encode_msgpack};
use zeromq::prelude::{Socket as _, SocketRecv as _, SocketSend as _};
use zeromq::{DealerSocket, SocketEvent, ZmqMessage};

/// vLLM's Python multimodal processor in another process. It fetches and
/// processes the media as the Python frontend does.
///
/// The process connects to this one and first sends the modalities it takes, a
/// msgpack map to [`ProcessorModality`]. After that:
/// - a request is `[request ID, (prompt token IDs, content parts)]`, with the
///   parts as in the `content_parts` of `/inference/v1/generate`;
/// - a request ID alone cancels that request;
/// - a reply is `[request ID, {"Ok": (prompt token IDs, features)}, tensors...]`
///   or `[request ID, {"Err": error}]`, in the engine's msgpack format. Replies
///   come in any order.
///
/// It ends when this process closes the connection.
pub struct PythonProcessor {
    modalities: HashMap<MmModality, ProcessorModality>,
    next_id: AtomicU64,
    /// Bounded by how many requests may prepare media at once.
    messages: mpsc::UnboundedSender<Message>,
}

enum Message {
    Request {
        id: Bytes,
        payload: Bytes,
        /// Takes the frames of the reply after the request ID.
        reply: oneshot::Sender<Vec<Bytes>>,
    },
    /// Without effect on a request that has its reply.
    Cancel { id: Bytes },
}

/// Cancels a request when it is dropped.
struct CancelOnDrop<'a> {
    id: Bytes,
    messages: &'a mpsc::UnboundedSender<Message>,
}

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        let id = self.id.clone();
        let _ = self.messages.send(Message::Cancel { id });
    }
}

/// The error the Python frontend would answer the request with.
#[derive(Debug, Deserialize)]
struct ProcessorError {
    message: String,
    /// The HTTP status.
    code: u16,
}

impl From<ProcessorError> for Error {
    fn from(ProcessorError { message, code }: ProcessorError) -> Self {
        let kind = match code {
            422 => ErrorKind::Unprocessable,
            // 501 is a form of media that the processor does not implement.
            400..=499 | 501 => ErrorKind::invalid_request(),
            503 => ErrorKind::Unavailable,
            _ => ErrorKind::Internal,
        };
        Self::MultimodalProcessor { kind, message }
    }
}

/// An error that is not the request's fault.
fn internal(message: impl Into<String>) -> Error {
    Error::MultimodalProcessor {
        kind: ErrorKind::Internal,
        message: message.into(),
    }
}

impl PythonProcessor {
    /// Wait on the inherited listener `listener_fd` until the processor is
    /// ready. The launcher stops this process if the processor fails to start.
    pub async fn connect(listener_fd: RawFd) -> vllm_engine_core_client::Result<Self> {
        let mut socket = DealerSocket::new();
        socket
            .bind_listener(adopt_listener("multimodal processor", listener_fd)?)
            .await?;
        info!("waiting for the multimodal processor");
        let ready = socket.recv().await?.into_vec();
        let modalities = decode_msgpack(&ready[0])?;
        let (messages, receiver) = mpsc::unbounded_channel();
        tokio::spawn(exchange(socket, receiver));
        Ok(Self {
            modalities,
            next_id: AtomicU64::new(0),
            messages,
        })
    }
}

/// Send `messages` and hand each reply to its request, until the processor is
/// lost. Dropping the requests still open then fails them.
async fn exchange(mut socket: DealerSocket, mut messages: mpsc::UnboundedReceiver<Message>) {
    let mut events = socket.monitor();
    let mut open = HashMap::new();
    loop {
        tokio::select! {
            message = messages.recv() => {
                let frames = match message {
                    Some(Message::Request { id, payload, reply }) => {
                        open.insert(id.clone(), reply);
                        vec![id, payload]
                    }
                    Some(Message::Cancel { id }) => match open.remove(&id) {
                        Some(_) => vec![id],
                        None => continue,
                    },
                    None => return,
                };
                let message = ZmqMessage::try_from(frames).expect("at least the request ID");
                if let Err(error) = socket.send(message).await {
                    error!(error = %error.as_report(), "failed to send to the multimodal processor");
                    return;
                }
            }
            message = socket.recv() => match message {
                Ok(message) => {
                    let mut frames = message.into_vec();
                    // A cancelled request may still get a reply.
                    if let Some(reply) = open.remove(&frames.remove(0)) {
                        let _ = reply.send(frames);
                    }
                }
                Err(error) => {
                    error!(error = %error.as_report(), "failed to receive from the multimodal processor");
                    return;
                }
            },
            Some(event) = events.next() => if let SocketEvent::Disconnected(_) = event {
                error!("the multimodal processor disconnected");
                return;
            },
        }
    }
}

#[async_trait::async_trait]
impl MultimodalProcessor for PythonProcessor {
    fn modalities(&self) -> &HashMap<MmModality, ProcessorModality> {
        &self.modalities
    }

    async fn process(
        &self,
        prompt_token_ids: &[u32],
        media: Vec<MediaContentPart>,
    ) -> Result<ProcessedPrompt> {
        let codec = |error: vllm_engine_core_client::Error| internal(error.to_report_string());
        let lost = || internal("the multimodal processor is no longer running");

        let content_parts = media.into_iter().map(url_part).collect::<Result<Vec<_>>>()?;
        let payload = encode_msgpack(&(prompt_token_ids, content_parts)).map_err(codec)?.into();
        let id =
            Bytes::copy_from_slice(&self.next_id.fetch_add(1, Ordering::Relaxed).to_be_bytes());
        let (reply, frames) = oneshot::channel();
        let request = Message::Request {
            id: id.clone(),
            payload,
            reply,
        };
        self.messages.send(request).map_err(|_| lost())?;
        let _cancel = CancelOnDrop {
            id,
            messages: &self.messages,
        };
        let frames = frames.await.map_err(|_| lost())?;

        let result: std::result::Result<(Vec<u32>, MmFeatures), ProcessorError> =
            decode_msgpack(&frames[0]).map_err(codec)?;
        let (prompt_token_ids, mut features) = result?;
        for feature in &mut features {
            feature.resolve_aux_frames(&frames).map_err(internal)?;
        }
        Ok(ProcessedPrompt {
            prompt_token_ids,
            features,
        })
    }
}

/// `part` as the processor reads it, which is media by URL. The raw bytes of an
/// image, audio or video go in a `data:` URL. Other parts without a URL are
/// refused, and so are options that the processor does not know. It ignores
/// `detail`, as the Python frontend does.
fn url_part(part: MediaContentPart) -> Result<MediaContentPart> {
    let data_url = |mime_type: Option<String>, data: Vec<u8>| {
        let mime_type = mime_type.as_deref().unwrap_or("application/octet-stream");
        format!("data:{mime_type};base64,{}", BASE64_STANDARD.encode(data)).into()
    };
    let unsupported = match part {
        MediaContentPart::ImageUrl {
            max_long_side_pixel: Some(_),
            ..
        }
        | MediaContentPart::VideoUrl {
            max_long_side_pixel: Some(_),
            ..
        } => "max_long_side_pixel",
        MediaContentPart::VideoUrl { fps: Some(_), .. } => "fps of a video",
        MediaContentPart::ImageUrl { .. }
        | MediaContentPart::AudioUrl { .. }
        | MediaContentPart::VideoUrl { .. } => return Ok(part),
        MediaContentPart::ImageData {
            data,
            mime_type,
            uuid,
            detail,
        } => {
            return Ok(MediaContentPart::ImageUrl {
                url: data_url(mime_type, data),
                detail,
                uuid,
                max_long_side_pixel: None,
            });
        }
        MediaContentPart::AudioData {
            data,
            mime_type,
            uuid,
        } => {
            return Ok(MediaContentPart::AudioUrl {
                url: data_url(mime_type, data),
                uuid,
            });
        }
        MediaContentPart::VideoData {
            data,
            mime_type,
            uuid,
        } => {
            return Ok(MediaContentPart::VideoUrl {
                url: data_url(mime_type, data),
                detail: None,
                uuid,
                fps: None,
                max_long_side_pixel: None,
            });
        }
        MediaContentPart::ImageBase64 { .. } => "image_base64",
        MediaContentPart::AudioBase64 { .. } => "audio_base64",
        MediaContentPart::ImageEmbeds { .. } => "image_embeds",
        MediaContentPart::Text { .. } => "text",
    };
    Err(Error::UnsupportedMultimodalContent(unsupported))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::os::fd::IntoRawFd as _;
    use std::os::unix::net::UnixListener;

    use serde_json::{Value, json};
    use vllm_engine_core_client::protocol::multimodal::{
        MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, PlaceholderRange,
    };
    use vllm_engine_core_client::protocol::tensor::{WireArrayData, WireTensor};

    use super::*;

    fn feature(data: WireArrayData) -> MmFeatureSpec {
        let mut tensor = WireTensor::from_f32(vec![1], vec![0.0]).unwrap();
        tensor.data = data;
        MmFeatureSpec {
            data: Some(BTreeMap::from([(
                "pixel_values".to_string(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(tensor)),
                    field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                },
            )])),
            modality: MmModality::Image,
            identifier: "hash".to_string(),
            mm_position: PlaceholderRange {
                offset: 0,
                length: 2,
                is_embed: None,
            },
            mm_hash: None,
            is_metadata_only: false,
        }
    }

    fn part(value: Value) -> MediaContentPart {
        serde_json::from_value(value).unwrap()
    }

    /// Replies reach their own request in any order, with the tensors of the
    /// extra frames. The status of an error stands. A dropped request is
    /// cancelled. Without the processor, open and later requests fail, and not
    /// as the client's fault.
    #[tokio::test]
    async fn requests_share_the_connection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mm.sock");
        let listener = UnixListener::bind(&path).unwrap().into_raw_fd();
        let worker = async {
            let mut worker = DealerSocket::new();
            worker.connect(&format!("ipc://{}", path.display())).await.unwrap();
            let ready = json!({"image": {"limit": 2, "placeholder": "<image>"}});
            worker.send(rmp_serde::to_vec(&ready).unwrap().into()).await.unwrap();
            worker
        };
        let (processor, mut worker) = tokio::join!(PythonProcessor::connect(listener), worker);
        let processor = processor.unwrap();
        assert_eq!(processor.modalities()[&MmModality::Image].limit, 2);

        let url = json!({"type": "image_url", "url": "https://example.com/a.png", "uuid": "id"});
        let raw = json!({"type": "image_data", "data": b"png", "mime_type": "image/png"});
        let replies = async {
            let first = worker.recv().await.unwrap().into_vec();
            let second = worker.recv().await.unwrap().into_vec();
            let requests: Vec<Value> = [&first, &second]
                .map(|frames| rmp_serde::from_slice(&frames[1]).unwrap())
                .into();
            expect_test::expect![[r#"
                [
                  [
                    [
                      1
                    ],
                    [
                      {
                        "type": "image_url",
                        "url": "https://example.com/a.png",
                        "uuid": "id"
                      }
                    ]
                  ],
                  [
                    [
                      2
                    ],
                    [
                      {
                        "type": "image_url",
                        "url": "data:image/png;base64,cG5n"
                      }
                    ]
                  ]
                ]"#]]
            .assert_eq(&serde_json::to_string_pretty(&requests).unwrap());

            let error = rmp_serde::to_vec(&json!({"Err": {"message": "no", "code": 422}})).unwrap();
            let output = Ok::<_, ()>((vec![9_u32, 9], vec![feature(WireArrayData::AuxIndex(1))]));
            let output = rmp_serde::to_vec_named(&output).unwrap();
            for frames in [
                vec![second[0].clone(), error.into()],
                vec![
                    first[0].clone(),
                    output.into(),
                    Bytes::from_static(b"\0\0\x80?"),
                ],
            ] {
                worker.send(frames.try_into().unwrap()).await.unwrap();
            }

            let dropped = worker.recv().await.unwrap().into_vec();
            assert_eq!(worker.recv().await.unwrap().into_vec(), dropped[..1]);
            worker.recv().await.unwrap();
            drop(worker);
        };
        let requests = async {
            let (output, error) = tokio::join!(
                processor.process(&[1], vec![part(url)]),
                processor.process(&[2], vec![part(raw)]),
            );
            let output = output.unwrap();
            assert_eq!(output.prompt_token_ids, [9, 9]);
            let tensor = WireArrayData::RawView(Bytes::from_static(b"\0\0\x80?"));
            assert_eq!(output.features, [feature(tensor)]);
            assert_eq!(error.unwrap_err().kind(), ErrorKind::Unprocessable);

            assert!(futures::poll!(processor.process(&[3], vec![])).is_pending());
            for _ in 0..2 {
                let lost = processor.process(&[4], vec![]).await.unwrap_err();
                assert_eq!(lost.kind(), ErrorKind::Internal);
            }
        };
        tokio::join!(replies, requests);
    }

    #[test]
    fn parts_the_processor_does_not_know_are_refused() {
        for (value, expected) in [
            (
                json!({"type": "image_embeds", "payload": {}}),
                "image_embeds",
            ),
            (
                json!({"type": "image_base64", "media_type": "image/png", "data": ""}),
                "image_base64",
            ),
            (
                json!({"type": "video_url", "url": "a", "fps": 1.0}),
                "fps of a video",
            ),
        ] {
            let error = url_part(part(value)).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("unsupported multimodal content: {expected}")
            );
        }
    }
}
