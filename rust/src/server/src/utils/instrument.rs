// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streams instrumented with a span that also covers their drop.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures::Stream;
use pin_project_lite::pin_project;
use tracing::Span;

pin_project! {
    /// A stream that runs inside a span: every poll enters it, and so does
    /// the drop of the inner stream.
    ///
    /// `tracing::Instrument` does this for futures only. `tracing-futures`
    /// 0.2.5, the last release, instruments streams but drops them outside
    /// the span. A client disconnect drops a response stream from the
    /// connection task, outside any request span, so without this whatever
    /// the stream logs while being dropped loses the request ID.
    pub(crate) struct InstrumentedStream<S> {
        // `None` only while dropping: it lets `drop` drop the stream in place
        // inside the span.
        #[pin]
        inner: Option<S>,
        span: Span,
    }

    impl<S> PinnedDrop for InstrumentedStream<S> {
        fn drop(this: Pin<&mut Self>) {
            let mut this = this.project();
            let _entered = this.span.enter();
            this.inner.set(None);
        }
    }
}

impl<S: Stream> Stream for InstrumentedStream<S> {
    type Item = S::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let _entered = this.span.enter();
        this.inner.as_pin_mut().expect("taken only on drop").poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.as_ref().map_or((0, Some(0)), Stream::size_hint)
    }
}

#[easy_ext::ext(InstrumentStreamExt)]
pub(crate) impl<S: Stream> S {
    /// Run this stream inside `span`, including its drop.
    fn instrument_stream(self, span: Span) -> InstrumentedStream<S>
    where
        Self: Sized,
    {
        InstrumentedStream {
            inner: Some(self),
            span,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use futures::{StreamExt as _, stream};
    use tracing::info_span;

    use super::*;

    /// Records the name of the span current when it is dropped.
    struct RecordSpanOnDrop(Arc<Mutex<Option<&'static str>>>);

    impl Drop for RecordSpanOnDrop {
        fn drop(&mut self) {
            *self.0.lock().unwrap() = Span::current().metadata().map(|meta| meta.name());
        }
    }

    #[tokio::test]
    async fn stream_is_polled_and_dropped_inside_the_span() {
        let _default = tracing::subscriber::set_default(tracing_subscriber::registry());

        let dropped_in = Arc::new(Mutex::new(None));
        let guard = RecordSpanOnDrop(dropped_in.clone());
        let mut stream = stream::iter([1, 2])
            .map(move |_| {
                let _ = &guard;
                Span::current().metadata().map(|meta| meta.name())
            })
            .instrument_stream(info_span!("request"))
            .boxed();

        assert_eq!(stream.next().await, Some(Some("request")));
        drop(stream);
        assert_eq!(*dropped_in.lock().unwrap(), Some("request"));
    }
}
