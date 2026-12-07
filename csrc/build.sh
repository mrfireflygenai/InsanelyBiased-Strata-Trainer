#!/usr/bin/env bash
set -euo pipefail

TRAIN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${TRAIN_ROOT}/.." && pwd)"

CUDA_ARCHS="89;120"
BUILD_DIR="build"
TORCH_DIR=""
TORCH_CXX11_ABI="${TORCH_CXX11_ABI:-}"
PYTHON=""
JOBS="$(nproc 2>/dev/null || echo 16)"
WITH_MMQ="ON"
PTXAS_VERBOSE="OFF"
RUN_CPU_TEST=0
CLEAN=0

usage() {
    cat <<'EOF'
Usage: csrc/build.sh [options]
  --cuda-archs <archs>   Semicolon-separated CUDA architectures (default: 89;120)
  --build-dir <dir>      Build directory relative to csrc/ or absolute (default: build)
  --torch-dir <dir>      Path to PyTorch package root (auto-detected from Python by default)
  --python <path>        Python interpreter to query PyTorch path & C++11 ABI
  -j, --jobs <N>         Parallel build jobs (default: nproc)
  --no-mmq               Disable llama.cpp MMQ benchmark kernels
  --ptxas-verbose        Pass -Xptxas=-v to nvcc
  --run-cpu-test         Run test_dequant_cpu after building
  --clean                Remove build directory before configuring
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda-archs)     CUDA_ARCHS="$2"; shift 2 ;;
        --build-dir)      BUILD_DIR="$2"; shift 2 ;;
        --torch-dir)      TORCH_DIR="$2"; shift 2 ;;
        --python)         PYTHON="$2"; shift 2 ;;
        -j|--jobs)        JOBS="$2"; shift 2 ;;
        --no-mmq)         WITH_MMQ="OFF"; shift ;;
        --ptxas-verbose)  PTXAS_VERBOSE="ON"; shift ;;
        --run-cpu-test)   RUN_CPU_TEST=1; shift ;;
        --clean)          CLEAN=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${PYTHON}" ]]; then
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON="${REPO_ROOT}/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
        PYTHON="$(command -v python)"
    fi
fi

if [[ -n "${PYTHON}" ]]; then
    if [[ -z "${TORCH_DIR}" ]]; then
        TORCH_DIR="$("${PYTHON}" -c "import os, torch; print(os.path.dirname(torch.__file__))" 2>/dev/null || true)"
    fi
    if [[ -z "${TORCH_CXX11_ABI}" ]]; then
        TORCH_CXX11_ABI="$("${PYTHON}" -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))" 2>/dev/null || true)"
    fi
fi

cd "${TRAIN_ROOT}"

if [[ "${CLEAN}" -eq 1 && -d "${BUILD_DIR}" ]]; then
    rm -rf "${BUILD_DIR}"
fi

if [[ "${BUILD_DIR}" = /* ]]; then
    BIN_DIR="${BUILD_DIR}/bin"
else
    BIN_DIR="${TRAIN_ROOT}/${BUILD_DIR}/bin"
fi

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_ARGS=("-G" "Ninja")
fi

CMAKE_ARGS=(
    "-S" "."
    "-B" "${BUILD_DIR}"
    "${GEN_ARGS[@]}"
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
    "-DSTRATA_TRAIN_WITH_MMQ=${WITH_MMQ}"
    "-DSTRATA_TRAIN_PTXAS_VERBOSE=${PTXAS_VERBOSE}"
    "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=${BIN_DIR}"
    "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=${BIN_DIR}"
)

if [[ -n "${TORCH_DIR}" ]]; then
    CMAKE_ARGS+=("-DSTRATA_TORCH_DIR=${TORCH_DIR}")
fi
if [[ -n "${TORCH_CXX11_ABI}" ]]; then
    CMAKE_ARGS+=("-DSTRATA_TORCH_CXX11_ABI=${TORCH_CXX11_ABI}")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" -j "${JOBS}"

if [[ "${RUN_CPU_TEST}" -eq 1 ]]; then
    "${BIN_DIR}/test_dequant_cpu"
fi
