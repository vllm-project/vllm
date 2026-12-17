// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    let proto_dir = std::path::PathBuf::from(manifest_dir);
    let protos = [
        proto_dir.join("control.proto"),
        proto_dir.join("inference.proto"),
        proto_dir.join("iteration_details.proto"),
        proto_dir.join("kv_events.proto"),
    ];

    for proto in &protos {
        println!("cargo:rerun-if-changed={}", proto.display());
    }

    let file_descriptor_set = protox::compile(&protos, [&proto_dir])?;

    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        // `BlockStored` dwarfs the other events; boxing it would allocate per event.
        .type_attribute(
            "vllm.KvCacheEvent.event",
            "#[allow(clippy::large_enum_variant)]",
        )
        .compile_fds(file_descriptor_set)?;

    Ok(())
}
