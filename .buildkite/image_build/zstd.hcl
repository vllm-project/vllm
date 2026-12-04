target "test-ci" {
  output = ["type=registry,compression=zstd,compression-level=3,force-compression=true,oci-mediatypes=true"]
  cache-to = compact([
    CACHE_TO != "" ? "type=registry,ref=${CACHE_TO},mode=max,compression=zstd,compression-level=1" : "",
    BUILDKITE_COMMIT != "" ? "type=registry,ref=${REGISTRY}/vllm-ci-test-cache:${BUILDKITE_COMMIT},mode=max,compression=zstd,compression-level=1" : "",
  ])
}
