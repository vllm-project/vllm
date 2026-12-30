// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use vllm_server::bench_validate_media_uri;

fn large_data_uri(c: &mut Criterion) {
    let payload_bytes = 16 * 1024 * 1024;
    let uri = format!("data:image/png;base64,{}", "A".repeat(payload_bytes));
    let mut group = c.benchmark_group("validate_media_uri");
    group.throughput(Throughput::Bytes(uri.len() as u64));
    group.bench_function("header_check_16mb", |b| {
        b.iter(|| bench_validate_media_uri(black_box(&uri)).unwrap());
    });
    group.finish();
}

criterion_group!(benches, large_data_uri);
criterion_main!(benches);
