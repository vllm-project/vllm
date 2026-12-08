// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io;
use std::pin::Pin;
use std::time::Duration;

use futures::{StreamExt as _, stream};
use openssl::asn1::{Asn1Integer, Asn1Time};
use openssl::bn::BigNum;
use openssl::ec::{EcGroup, EcKey};
use openssl::hash::MessageDigest;
use openssl::nid::Nid;
use openssl::pkey::{PKey, Private};
use openssl::ssl::{AlpnError, Ssl, SslAcceptor, SslConnector, SslMethod, select_next_proto};
use openssl::x509::extension::SubjectAlternativeName;
use openssl::x509::{X509, X509NameBuilder};
use thiserror_ext::AsReport as _;
use tokio::io::{copy_bidirectional, duplex};
use tokio::net::TcpListener;
use tokio_openssl::SslStream;
use tokio_util::task::AbortOnDropHandle;
use tonic::transport::{Endpoint, Server};
use tonic_health::ServingStatus;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_client::HealthClient;

use super::connect_lazy;

fn test_certificate() -> (X509, PKey<Private>) {
    let group = EcGroup::from_curve_name(Nid::X9_62_PRIME256V1).unwrap();
    let key = PKey::from_ec_key(EcKey::generate(&group).unwrap()).unwrap();
    let mut name = X509NameBuilder::new().unwrap();
    name.append_entry_by_text("CN", "vLLM test server").unwrap();
    let name = name.build();
    let mut cert = X509::builder().unwrap();
    let serial = Asn1Integer::from_bn(&BigNum::from_u32(1).unwrap()).unwrap();
    cert.set_serial_number(&serial).unwrap();
    cert.set_subject_name(&name).unwrap();
    cert.set_issuer_name(&name).unwrap();
    cert.set_pubkey(&key).unwrap();
    cert.set_version(2).unwrap();
    cert.set_not_before(&Asn1Time::days_from_now(0).unwrap()).unwrap();
    cert.set_not_after(&Asn1Time::days_from_now(1).unwrap()).unwrap();
    let san = SubjectAlternativeName::new()
        .ip("127.0.0.1")
        .build(&cert.x509v3_context(None, None))
        .unwrap();
    cert.append_extension(san).unwrap();
    cert.sign(&key, MessageDigest::sha256()).unwrap();
    (cert.build(), key)
}

async fn serve_health(
    cert: &X509,
    key: &PKey<Private>,
    offer_h2: bool,
) -> (u16, AbortOnDropHandle<()>) {
    let mut acceptor = SslAcceptor::mozilla_intermediate_v5(SslMethod::tls_server()).unwrap();
    acceptor.set_certificate(cert).unwrap();
    acceptor.set_private_key(key).unwrap();
    if offer_h2 {
        acceptor.set_alpn_select_callback(|_, offered| {
            select_next_proto(b"\x02h2", offered).ok_or(AlpnError::ALERT_FATAL)
        });
    }
    let acceptor = acceptor.build();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (reporter, health) = tonic_health::server::health_reporter();
    reporter.set_service_status("vllm.Inference", ServingStatus::Serving).await;
    let (server_io, mut relay_io) = duplex(8192);
    let server = Server::builder().add_service(health).serve_with_incoming(
        stream::iter([Ok::<_, io::Error>(server_io)]).chain(stream::pending()),
    );
    let relay = async move {
        let (tcp, _) = listener.accept().await.unwrap();
        let mut tls = SslStream::new(Ssl::new(acceptor.context()).unwrap(), tcp).unwrap();
        if Pin::new(&mut tls).accept().await.is_ok() {
            let _ = copy_bidirectional(&mut tls, &mut relay_io).await;
        }
    };
    let task = AbortOnDropHandle::new(tokio::spawn(async move {
        let (result, ()) = tokio::join!(server, relay);
        result.unwrap();
    }));
    (port, task)
}

#[tokio::test]
async fn remote_grpc_tls_verifies_the_peer_and_negotiates_h2() {
    let (cert, key) = test_certificate();
    let cases = [
        ("127.0.0.1", true, true, None),
        ("localhost", true, true, Some("certificate verify failed")),
        ("127.0.0.1", false, true, Some("certificate verify failed")),
        ("127.0.0.1", true, false, Some("did not negotiate ALPN h2")),
    ];
    for (host, trust_certificate, offer_h2, expected_error) in cases {
        let (port, _server) = serve_health(&cert, &key, offer_h2).await;
        let endpoint = Endpoint::from_shared(format!("https://{host}:{port}")).unwrap();
        let mut tls = SslConnector::builder(SslMethod::tls_client()).unwrap();
        if trust_certificate {
            tls.cert_store_mut().add_cert(cert.clone()).unwrap();
        }
        let mut client = HealthClient::new(connect_lazy(endpoint, tls).unwrap());
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            client.check(HealthCheckRequest {
                service: "vllm.Inference".to_owned(),
            }),
        )
        .await
        .expect("health check completed");
        if let Some(expected_error) = expected_error {
            let error = result.unwrap_err();
            let report = error.as_report().to_string();
            assert!(report.contains(expected_error), "{report}");
        } else {
            assert_eq!(
                result.unwrap().into_inner().status(),
                ServingStatus::Serving.into()
            );
        }
    }
}
