# Generate sources only for builds targeting Hopper.
cuda_archs_for_compiler(MACHETE_ARCHS "${CUDA_ARCHS}" 9.0a)
if(NOT MACHETE_ARCHS)
  message(STATUS "Not building Machete kernels: no supported archs for "
                 "CUDA ${CMAKE_CUDA_COMPILER_VERSION} in ${CUDA_ARCHS}")
  return()
endif()

generate_cuda_sources(machete
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/quantization/machete/generate.py"
  PYTHONPATH
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cutlass_extensions/"
    "${CUTLASS_DIR}/python/"
    "${VLLM_PYTHON_PATH}")
file(GLOB MACHETE_GEN_SOURCES "csrc/quantization/machete/generated/*.cu")
optional_cuda_sources(machete
  ARCHS ${MACHETE_ARCHS}
  SRCS ${MACHETE_GEN_SOURCES} "csrc/quantization/machete/machete_pytorch.cu"
)
