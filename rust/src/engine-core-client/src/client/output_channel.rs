// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Per-request output channel between the output dispatcher and
//! [`EngineCoreOutputStream`](crate::EngineCoreOutputStream).
//!
//! With a stream interval above one, the sender holds back the outputs after
//! the first one until they carry at least that many new tokens, then delivers
//! them in one channel message, which the stream yields as one
//! [`EngineCoreStreamDelivery`](crate::EngineCoreStreamDelivery). The request
//! task is then woken once per delivery instead of once per engine step.
//!
//! Outputs are never merged, reordered, or dropped here; the consumer merges a
//! delivery into one output (see `vllm-llm`). Merging here would hide the raw
//! outputs that request metrics observe one by one (per-step timestamps for
//! inter-token latency, prefill stats, lifecycle events), and would have to
//! combine wire-level fields such as undecoded logprobs tensors and opaque
//! values.

use std::num::NonZeroU32;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::client::stream::{EngineCoreStreamDelivery as Delivery, EngineCoreStreamOutput};
use crate::error::{Error, Result};

/// Keep Tokio's 32-slot channel blocks pointer-sized.
type QueuedOutput = Box<Result<Delivery>>;

/// Identifies one registration without keeping its stream open.
pub(super) type OutputChannelId = mpsc::WeakUnboundedSender<QueuedOutput>;

/// Create the output channel for one request.
pub(crate) fn output_channel(stream_interval: NonZeroU32) -> (OutputSender, OutputReceiver) {
    let (tx, rx) = mpsc::unbounded_channel();
    let channel_id = tx.downgrade();
    let sender = OutputSender {
        tx,
        stream_interval: stream_interval.get() as usize,
        delivered_first: false,
        buffered: Vec::new(),
        buffered_tokens: 0,
    };
    (sender, OutputReceiver { rx, channel_id })
}

/// Receiving half of a request's output channel.
#[derive(Debug)]
pub(crate) struct OutputReceiver {
    pub(super) channel_id: OutputChannelId,
    rx: mpsc::UnboundedReceiver<QueuedOutput>,
}

impl OutputReceiver {
    pub fn poll_recv(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Delivery>>> {
        Pin::new(&mut self.get_mut().rx)
            .poll_recv(cx)
            .map(|item| item.map(|item| *item))
    }

    #[cfg(test)]
    pub fn try_recv(&mut self) -> std::result::Result<Result<Delivery>, mpsc::error::TryRecvError> {
        self.rx.try_recv().map(|item| *item)
    }
}

/// Sending half of a request's output channel, owned by its registry entry.
#[derive(Debug)]
pub(crate) struct OutputSender {
    tx: mpsc::UnboundedSender<QueuedOutput>,
    /// Minimum number of new tokens per delivery after the first one.
    stream_interval: usize,
    /// Whether the first output has been delivered.
    delivered_first: bool,
    /// Outputs held back since the last delivery.
    buffered: Vec<EngineCoreStreamOutput>,
    /// Number of new tokens in `buffered`.
    buffered_tokens: usize,
}

impl OutputSender {
    pub(super) fn matches(&self, channel_id: &OutputChannelId) -> bool {
        channel_id.upgrade().is_some_and(|tx| self.tx.same_channel(&tx))
    }

    /// Send one output, or hold it back until the held-back outputs reach the
    /// stream interval. The first output and the terminal output are always
    /// delivered immediately, the latter together with any held-back outputs.
    pub fn send(&mut self, output: EngineCoreStreamOutput) {
        let finished = output.finished();
        // Deliver progress at once, since holding it back would keep the
        // worker's remaining work from the consumer. It does not count as the
        // first output, so the first token is still delivered on its own.
        if output.is_progress_only() {
            self.flush();
            self.deliver(Delivery::One(output));
            return;
        }
        if self.buffered.is_empty()
            && (finished || !self.delivered_first || self.stream_interval == 1)
        {
            self.delivered_first = true;
            self.deliver(Delivery::One(output));
            return;
        }

        self.buffered_tokens += output.new_token_ids.len();
        self.buffered.push(output);
        if finished || self.buffered_tokens >= self.stream_interval {
            self.flush();
        }
    }

    /// Deliver the held-back outputs, if any.
    pub fn flush(&mut self) {
        if self.buffered.is_empty() {
            return;
        }
        self.buffered_tokens = 0;
        let outputs = std::mem::take(&mut self.buffered);
        self.deliver(Delivery::Many(outputs));
    }

    /// Deliver the held-back outputs, then terminate the stream with `error`.
    pub fn send_error(mut self, error: Error) {
        self.flush();
        let _ = self.tx.send(Box::new(Err(error)));
    }

    fn deliver(&self, delivery: Delivery) {
        if let Err(mpsc::error::SendError(item)) = self.tx.send(Box::new(Ok(delivery)))
            && let Ok(delivery) = *item
        {
            debug!(
                request_id = delivery.first().request_id,
                "request output stream receiver dropped"
            );
        }
    }
}

impl Drop for OutputSender {
    fn drop(&mut self) {
        // Every path that ends a live request delivers held-back outputs first
        // (terminal output, `flush`, or `send_error`). Outputs left here are lost.
        if !self.buffered.is_empty() && !self.tx.is_closed() {
            warn!(
                request_id = self.buffered[0].request_id,
                count = self.buffered.len(),
                "dropping request output sender with held-back outputs"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use expect_test::expect;
    use tokio::sync::mpsc::error::TryRecvError;

    use super::*;
    use crate::protocol::output::{EngineCoreFinishReason, EngineCoreOutput};

    fn output(token_ids: &[u32]) -> EngineCoreStreamOutput {
        EngineCoreStreamOutput {
            engine_index: 0,
            timestamp: 0.0,
            weight_version: None,
            output: EngineCoreOutput {
                request_id: "req".to_string(),
                new_token_ids: token_ids.to_vec(),
                ..EngineCoreOutput::default()
            },
        }
    }

    fn finished(token_ids: &[u32]) -> EngineCoreStreamOutput {
        let mut output = output(token_ids);
        output.output.finish_reason = Some(EngineCoreFinishReason::Length);
        output
    }

    fn channel(stream_interval: u32) -> (OutputSender, OutputReceiver) {
        output_channel(NonZeroU32::new(stream_interval).unwrap())
    }

    /// An output that carries prefill progress and nothing else.
    fn progress(remaining: u64) -> EngineCoreStreamOutput {
        let mut output = output(&[]);
        output.output.remaining_prefill_tokens = Some(remaining);
        output
    }

    /// Render a delivery as the token ids of its outputs.
    fn token_ids(delivery: Delivery) -> Vec<Vec<u32>> {
        delivery.into_iter().map(|output| output.output.new_token_ids).collect()
    }

    /// Drain all pending channel messages, rendering each delivery as the
    /// token ids of its outputs.
    fn deliveries(receiver: &mut OutputReceiver) -> Vec<Vec<Vec<u32>>> {
        let mut deliveries = Vec::new();
        loop {
            match receiver.try_recv() {
                Ok(Ok(delivery)) => deliveries.push(token_ids(delivery)),
                Ok(Err(error)) => panic!("unexpected error delivery: {error:?}"),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return deliveries,
            }
        }
    }

    #[test]
    fn progress_only_output_is_not_held_back() {
        let (mut sender, mut receiver) = channel(8);
        sender.send(output(&[1]));
        sender.send(progress(500));
        // The progress frame arrives now instead of with the eighth token.
        assert_eq!(deliveries(&mut receiver), vec![vec![vec![1]], vec![vec![]]]);
    }

    #[test]
    fn progress_before_the_first_token_does_not_delay_it() {
        let (mut sender, mut receiver) = channel(8);
        sender.send(progress(500));
        sender.send(output(&[1]));
        // Progress first, then the first token on its own, not eight tokens later.
        assert_eq!(deliveries(&mut receiver), vec![vec![vec![]], vec![vec![1]]]);
    }

    #[test]
    fn stream_interval_one_delivers_every_output() {
        let (mut sender, mut receiver) = channel(1);
        sender.send(output(&[1]));
        sender.send(output(&[2, 3]));
        sender.send(finished(&[4]));

        expect![[r#"
            [
                [
                    [
                        1,
                    ],
                ],
                [
                    [
                        2,
                        3,
                    ],
                ],
                [
                    [
                        4,
                    ],
                ],
            ]
        "#]]
        .assert_debug_eq(&deliveries(&mut receiver));
    }

    #[test]
    fn stream_interval_batches_outputs_after_the_first() {
        let (mut sender, mut receiver) = channel(3);
        // The first output is delivered immediately; later ones are held back
        // until they carry at least 3 tokens, counted across multi-token
        // outputs. The terminal output flushes whatever is held back.
        for token_ids in [&[1][..], &[2], &[3], &[4, 5], &[6], &[7, 8, 9, 10], &[11]] {
            sender.send(output(token_ids));
        }
        sender.send(finished(&[12]));

        expect![[r#"
            [
                [
                    [
                        1,
                    ],
                ],
                [
                    [
                        2,
                    ],
                    [
                        3,
                    ],
                    [
                        4,
                        5,
                    ],
                ],
                [
                    [
                        6,
                    ],
                    [
                        7,
                        8,
                        9,
                        10,
                    ],
                ],
                [
                    [
                        11,
                    ],
                    [
                        12,
                    ],
                ],
            ]
        "#]]
        .assert_debug_eq(&deliveries(&mut receiver));
    }

    #[test]
    fn terminal_output_without_held_back_outputs_is_delivered_alone() {
        let (mut sender, mut receiver) = channel(2);
        sender.send(output(&[1]));
        sender.send(output(&[2, 3]));
        sender.send(finished(&[]));

        expect![[r#"
            [
                [
                    [
                        1,
                    ],
                ],
                [
                    [
                        2,
                        3,
                    ],
                ],
                [
                    [],
                ],
            ]
        "#]]
        .assert_debug_eq(&deliveries(&mut receiver));
    }

    #[test]
    fn flush_delivers_held_back_outputs() {
        let (mut sender, mut receiver) = channel(4);
        sender.send(output(&[1]));
        sender.send(output(&[2]));
        sender.flush();
        sender.flush();

        expect![[r#"
            [
                [
                    [
                        1,
                    ],
                ],
                [
                    [
                        2,
                    ],
                ],
            ]
        "#]]
        .assert_debug_eq(&deliveries(&mut receiver));
    }

    #[test]
    fn error_follows_held_back_outputs() {
        let (mut sender, mut receiver) = channel(4);
        sender.send(output(&[1]));
        sender.send(output(&[2]));
        sender.send_error(Error::EngineCoreDead);

        let mut items = Vec::new();
        while let Ok(item) = receiver.try_recv() {
            items.push(item.map(|delivery| token_ids(delivery).len()).ok());
        }
        // One delivery for the first output, one for the held-back output,
        // then the error.
        assert_eq!(items, [Some(1), Some(1), None]);
    }
}
