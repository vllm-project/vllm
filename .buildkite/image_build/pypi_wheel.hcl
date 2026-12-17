# The full PyPI wheel, which the CI images no longer package. Built from the
# test image's cached stages, so only the wheel packaging and its size check run.
target "pypi-wheel" {
  inherits = ["test-ci"]
  target   = "build"
  cache-to = []
  tags     = []
  output   = ["type=cacheonly"]
}
