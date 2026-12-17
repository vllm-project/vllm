# arm64 CUDA test image (GH200, DGX Spark), baked by image_build.sh for an
# image tag ending in -arm64. A target of its own rather than an override of
# ci.hcl's test-ci: bake would append to test-ci's cache-from, and both of its
# cache lists include the per-commit refs, which have no arch suffix and
# belong to the x86 image.

variable "TORCH_NIGHTLY" {
  default = "0"
}

target "test-ci-arm64" {
  inherits  = ["_common", "_ci", "_labels"]
  target    = "test"
  platforms = ["linux/arm64"]
  args = {
    BUILD_BASE_IMAGE = "pytorch/manylinuxaarch64-builder:cuda13.2-9f3983c9d680f3cc243dfa0524efcb881be7869e"
    # Grace/GH200 (sm_90), Blackwell/Thor (sm_100/sm_103/sm_110), and DGX
    # Spark/GB10 (sm_121, family-covered by 12.0 under CUDA 13)
    torch_cuda_arch_list = "9.0 10.0 11.0 12.0"
    nvcc_threads         = 4
    PYTORCH_NIGHTLY      = TORCH_NIGHTLY
  }
  cache-from = [
    for ref in compact(distinct([CACHE_FROM, CACHE_FROM_BASE_BRANCH, CACHE_FROM_MAIN])) :
    "type=registry,ref=${ref}"
  ]
  # Convert imported gzip layers once so the next builder can reuse zstd.
  cache-to = CACHE_TO == "" ? [] : ["type=registry,ref=${CACHE_TO},mode=max,compression=zstd,compression-level=3,force-compression=true,ignore-error=true"]
  tags     = [IMAGE_TAG]
  output   = ["type=registry,compression=zstd,compression-level=3,force-compression=true,oci-mediatypes=true"]
}
