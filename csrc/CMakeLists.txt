# train/CMakeLists.txt - Standalone build for Strata CUDA training kernels, PyTorch TORCH_LIBRARY extension,
# and CPU dequantization parity test.
#
# Builds:
#   1. strata_train_kernels.dll : CUDA C++ library (K1-K4 + optional Strata/llama.cpp MMQ for Q8_0/Q6_K/IQ3_XXS/IQ3_S)
#   2. strata_train_torch.dll   : Pure host C++ PyTorch TORCH_LIBRARY(strata_train) extension (no Python.h required)
#   3. test_dequant_cpu.exe     : CPU bit-exact verification of Q8_0/Q6_K/IQ3_XXS/IQ3_S against llama.cpp ggml-quants.c
cmake_minimum_required(VERSION 3.24)
project(strata_train LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(STRATA_TRAIN_WITH_MMQ "Include llama.cpp MMQ forward kernels (Q8_0, Q6_K, IQ3_XXS, IQ3_S) for benchmarking" ON)
option(STRATA_TRAIN_PTXAS_VERBOSE "Pass -Xptxas=-v to inspect register counts and spills" OFF)
set(STRATA_TORCH_DIR "" CACHE PATH "Path to PyTorch package root (containing include/ and lib/)")
set(STRATA_TORCH_CXX11_ABI "" CACHE STRING "Match PyTorch _GLIBCXX_USE_CXX11_ABI (0 or 1) on Linux")

# InsanelyBiased Strata (git submodule third_party/InsanelyBiasedStrata, which carries its own llama.cpp submodule).
# Override with -DSTRATA_ROOT=<path to an InsanelyBiased Strata checkout>.
get_filename_component(STRATA_ROOT_DEFAULT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/InsanelyBiasedStrata" ABSOLUTE)
set(STRATA_ROOT "${STRATA_ROOT_DEFAULT}" CACHE PATH "Path to an InsanelyBiased Strata checkout (with submodules)")
set(STRATA_WT_ROOT "${STRATA_ROOT}")
if(EXISTS "${STRATA_WT_ROOT}/third_party/llama.cpp/ggml/src/ggml-common.h")
  set(STRATA_LLAMA_DIR "${STRATA_WT_ROOT}/third_party/llama.cpp")
else()
  message(FATAL_ERROR "ggml not found under ${STRATA_WT_ROOT}/third_party/llama.cpp: run git submodule update --init --recursive")
endif()
set(GGML_DIR "${STRATA_LLAMA_DIR}/ggml")
set(GGML_CUDA_DIR "${GGML_DIR}/src/ggml-cuda")
message(STATUS "Using ggml from: ${GGML_DIR}")

find_package(CUDAToolkit REQUIRED)

# ------------------------------------------------------------------------------------------------------------------
# 1. Core CUDA kernels DLL (strata_train_kernels.dll)
# ------------------------------------------------------------------------------------------------------------------
set(KERNEL_SOURCES
    routing_kernels.cu
    moe_kernels.cu
    moe_mmq_fwd.cu
    loss_kernels.cu
)

if(STRATA_TRAIN_WITH_MMQ)
  list(APPEND KERNEL_SOURCES
      "${STRATA_WT_ROOT}/src/prefill/ggml_cuda_host.cu"
      "${GGML_CUDA_DIR}/quantize.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q8_0.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q6_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q4_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_s.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_xs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_s.cu"
  )
endif()

add_library(strata_train_kernels SHARED ${KERNEL_SOURCES})
target_compile_definitions(strata_train_kernels PRIVATE STRATA_TRAIN_EXPORTS)
if(STRATA_TRAIN_WITH_MMQ)
  target_compile_definitions(strata_train_kernels PRIVATE STRATA_TRAIN_WITH_MMQ=1)
endif()
target_include_directories(strata_train_kernels PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${STRATA_WT_ROOT}/include"
    "${GGML_DIR}/include"
    "${GGML_DIR}/src"
    "${GGML_CUDA_DIR}"
)
# Link static CUDA runtime so CUDA runtime stays completely isolated from PyTorch's cudart.
target_link_libraries(strata_train_kernels PRIVATE CUDA::cudart_static)
set_target_properties(strata_train_kernels PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    CUDA_SEPARABLE_COMPILATION OFF
)
if(UNIX AND NOT APPLE)
  target_link_options(strata_train_kernels PRIVATE "-Wl,--exclude-libs,ALL")
endif()
target_compile_options(strata_train_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${MSVC}>>:-Xcompiler=/bigobj>
)
if(STRATA_TRAIN_PTXAS_VERBOSE)
  target_compile_options(strata_train_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endif()
# Apply -use_fast_math ONLY to llama.cpp's MMQ TUs (matching Strata's build), keeping strict IEEE expf in our
# routing and loss kernels so K2 routing and K3 logsumexp match PyTorch to <= 1 ULP!
if(STRATA_TRAIN_WITH_MMQ)
  set_source_files_properties(
      "${GGML_CUDA_DIR}/quantize.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q8_0.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q6_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-q4_k.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq3_s.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_xxs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_xs.cu"
      "${GGML_CUDA_DIR}/template-instances/mmq-instance-iq2_s.cu"
      PROPERTIES COMPILE_OPTIONS "-use_fast_math"
  )
endif()

# ------------------------------------------------------------------------------------------------------------------
# 2. Native PyTorch TORCH_LIBRARY extension (strata_train_torch)
# ------------------------------------------------------------------------------------------------------------------
if(STRATA_TORCH_DIR AND EXISTS "${STRATA_TORCH_DIR}/include/torch/library.h")
  add_library(strata_train_torch SHARED torch_ext.cpp)
  set_target_properties(strata_train_torch PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(strata_train_torch PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${STRATA_TORCH_DIR}/include"
      "${STRATA_TORCH_DIR}/include/torch/csrc/api/include"
      "${CUDAToolkit_INCLUDE_DIRS}"
  )
  if(WIN32)
    target_compile_definitions(strata_train_torch PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  endif()
  if(NOT WIN32 AND NOT "${STRATA_TORCH_CXX11_ABI}" STREQUAL "")
    target_compile_definitions(strata_train_torch PRIVATE _GLIBCXX_USE_CXX11_ABI=${STRATA_TORCH_CXX11_ABI})
  endif()
  if(MSVC)
    target_compile_options(strata_train_torch PRIVATE /bigobj /wd4624 /wd4267 /wd4244)
  endif()
  if(WIN32)
    target_link_libraries(strata_train_torch PRIVATE
        strata_train_kernels
        "${STRATA_TORCH_DIR}/lib/c10.lib"
        "${STRATA_TORCH_DIR}/lib/c10_cuda.lib"
        "${STRATA_TORCH_DIR}/lib/torch_cpu.lib"
        "${STRATA_TORCH_DIR}/lib/torch_cuda.lib"
    )
  else()
    target_link_libraries(strata_train_torch PRIVATE
        strata_train_kernels
        "${STRATA_TORCH_DIR}/lib/libc10.so"
        "${STRATA_TORCH_DIR}/lib/libc10_cuda.so"
        "${STRATA_TORCH_DIR}/lib/libtorch_cpu.so"
        "${STRATA_TORCH_DIR}/lib/libtorch_cuda.so"
    )
    set_target_properties(strata_train_torch PROPERTIES
        BUILD_RPATH "$ORIGIN;${STRATA_TORCH_DIR}/lib"
        INSTALL_RPATH "$ORIGIN"
    )
  endif()
  message(STATUS "Building PyTorch extension strata_train_torch against ${STRATA_TORCH_DIR}")
else()
  message(STATUS "STRATA_TORCH_DIR not set; skipping strata_train_torch (ctypes loader still works)")
endif()

# ------------------------------------------------------------------------------------------------------------------
# 3. CPU bit-exact dequantization verification test (runs with zero GPU usage!)
# ------------------------------------------------------------------------------------------------------------------
add_executable(test_dequant_cpu
    tests/test_dequant_cpu.cpp
    "${GGML_DIR}/src/ggml-quants.c"
)
target_include_directories(test_dequant_cpu PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${GGML_DIR}/include"
    "${GGML_DIR}/src"
)
if(MSVC)
  target_compile_options(test_dequant_cpu PRIVATE /wd4244 /wd4267 /wd4305)
endif()
if(NOT WIN32)
  target_link_libraries(test_dequant_cpu PRIVATE m)
endif()
