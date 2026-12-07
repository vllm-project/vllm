target "test-ci" {
  output = ["type=registry,compression=zstd,compression-level=6,force-compression=true,oci-mediatypes=true"]
}
