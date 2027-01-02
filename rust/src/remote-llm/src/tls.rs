// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io;
use std::pin::Pin;
use std::time::Duration;

use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioIo;
use openssl::error::ErrorStack;
use openssl::ssl::SslConnectorBuilder;
use tokio_openssl::SslStream;
use tonic::transport::{Channel, Endpoint, Uri};
use tower::{Service as _, service_fn};

#[cfg(test)]
mod tests;

pub(super) fn connect_lazy(
    endpoint: Endpoint,
    mut tls: SslConnectorBuilder,
) -> Result<Channel, ErrorStack> {
    tls.set_alpn_protos(b"\x02h2")?;
    let tls = tls.build();
    let mut tcp = HttpConnector::new();
    tcp.enforce_http(false);
    tcp.set_nodelay(true);
    let connector = service_fn(move |uri: Uri| {
        let tls = tls.clone();
        let mut tcp = tcp.clone();
        async move {
            let host = uri
                .host()
                .ok_or_else(|| io::Error::other("remote generation URL has no host"))?
                .trim_matches(['[', ']']);
            let ssl =
                tls.configure().and_then(|tls| tls.into_ssl(host)).map_err(io::Error::other)?;
            let io = tcp.call(uri).await.map_err(io::Error::other)?.into_inner();
            let mut stream = SslStream::new(ssl, io).map_err(io::Error::other)?;
            Pin::new(&mut stream).connect().await.map_err(io::Error::other)?;
            if stream.ssl().selected_alpn_protocol() != Some(b"h2") {
                return Err(io::Error::other(
                    "remote generation worker did not negotiate ALPN h2",
                ));
            }
            Ok(TokioIo::new(stream))
        }
    });
    Ok(endpoint
        .connect_timeout(Duration::from_secs(10))
        .connect_with_connector_lazy(connector))
}
