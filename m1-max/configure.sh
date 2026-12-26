#!/usr/bin/env bash
# Configure a llama.cpp-m1-max build directory with Ninja + ccache + Metal.
# Usage:
#   ./m1-max/configure.sh                  # configure build-release (default)
#   ./m1-max/configure.sh build-exp        # configure an alternate build dir
#   ./m1-max/configure.sh --clean          # wipe and reconfigure (e.g. migrating off Unix Makefiles)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLEAN=0
BUILD_ARG=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --clean) CLEAN=1; shift ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -*) EXTRA_ARGS+=("$1"); shift ;;
    *)
      if [[ -z "$BUILD_ARG" ]]; then
        BUILD_ARG="$1"
      else
        EXTRA_ARGS+=("$1")
      fi
      shift
      ;;
  esac
done

BUILD_DIR="${BUILD_ARG:-$REPO_ROOT/build-release}"
if [[ "$BUILD_DIR" != /* ]]; then
  BUILD_DIR="$REPO_ROOT/$BUILD_DIR"
fi

if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
  GEN="$(grep -E '^CMAKE_GENERATOR:INTERNAL=' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2 || true)"
  if [[ "$GEN" != "Ninja" && "$CLEAN" -ne 1 ]]; then
    echo "Existing $BUILD_DIR uses '$GEN' instead of Ninja. Re-run with --clean to migrate." >&2
    exit 1
  fi
fi

if [[ "$CLEAN" -eq 1 && -d "$BUILD_DIR" ]]; then
  if pgrep -f "$BUILD_DIR/bin/llama-server" >/dev/null 2>&1; then
    echo "Refusing to clean $BUILD_DIR while llama-server is running from it." >&2
    exit 1
  fi
  rm -rf "$BUILD_DIR"
fi

CMAKE_ARGS=(
  -S "$REPO_ROOT"
  -B "$BUILD_DIR"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=ON
  -DGGML_METAL=ON
  -DGGML_BLAS=ON
  -DGGML_BLAS_VENDOR=Apple
  -DGGML_CCACHE=ON
)

if command -v ccache >/dev/null 2>&1; then
  CCACHE_BIN="$(command -v ccache)"
  CMAKE_ARGS+=(
    "-DCMAKE_C_COMPILER_LAUNCHER=$CCACHE_BIN"
    "-DCMAKE_CXX_COMPILER_LAUNCHER=$CCACHE_BIN"
  )
else
  echo "WARNING: ccache not found in PATH (brew install ccache for faster branch switches)." >&2
fi

if ! command -v ninja >/dev/null 2>&1; then
  echo "ERROR: ninja not found in PATH (brew install ninja)." >&2
  exit 1
fi

cmake "${CMAKE_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
echo "Configured $BUILD_DIR (Ninja + Metal$(command -v ccache >/dev/null 2>&1 && echo ' + ccache'))."
echo "Build with: cmake --build \"$BUILD_DIR\" --target llama-server llama-bench llama-perplexity test-backend-ops -j"
