#!/usr/bin/env bash
# Build lc0 with the lc0ex-hip backend (AMD HIP, precompiled hsaco artifacts).
#
# Usage: ./build-hip.sh [variant] [buildtype]
#   variant   rocm-only (default) | hip-onnx | full
#   buildtype release (default) | debugoptimized | debug | plain | minsize
#
# Environment:
#   INSTALL_PREFIX  install with meson install into this prefix (default: none)
#   JOBS            parallel compile jobs (default: nproc)
#   BUILDDIR        override the build directory
#
# Variants (meson flags are printed before compiling):
#   rocm-only  lc0ex-hip only, no CUDA at build or run time. Needs ROCm only.
#   hip-onnx   lc0ex-hip + the ONNX backend; still links libcudart/libcublas
#              because the ONNX backend compiles onnx_kernels.cu with nvcc.
#   full       lc0ex CUDA runtime + lc0ex-hip; links CUDA and ONNX libraries.
#
# This script never touches build/release and never overwrites an artifact.
set -euo pipefail

CDPATH= cd -- "$(dirname -- "$0")"

VARIANT=${1:-rocm-only}
BUILDTYPE=${2:-release}
if [ $# -gt 0 ]; then shift; fi
if [ $# -gt 0 ]; then shift; fi
EXTRA=("$@")

case "$BUILDTYPE" in
  plain|debug|debugoptimized|release|minsize) ;;
  *) echo "unknown buildtype: $BUILDTYPE" >&2; exit 2 ;;
esac

COMMON=(-Dlc0ex-hip=true -Dlc0ex-runtime=false)

case "$VARIANT" in
  rocm-only)
    FLAGS=("${COMMON[@]}" -Dplain_cuda=false -Dnative_cuda=false
           -Donnx=false -Dcudnn_libdirs=[] -Dgtest=false)
    ;;
  hip-onnx)
    FLAGS=("${COMMON[@]}" -Dplain_cuda=false -Dnative_cuda=false -Dgtest=false)
    ;;
  full)
    FLAGS=(-Dlc0ex-runtime=true -Dlc0ex-hip=true -Db_lto=true)
    ;;
  *)
    echo "unknown variant: $VARIANT (rocm-only|hip-onnx|full)" >&2; exit 2
    ;;
esac

BUILDDIR=${BUILDDIR:-build/hip-${VARIANT}-${BUILDTYPE}}
PREFIX=${INSTALL_PREFIX:-/usr/local}
JOBS=${JOBS:-$(nproc)}

MESON=$(PATH="${PATH}:${HOME}/.local/bin" command -v meson || :)
MESON=${MESON:?"Could not find meson. Is it installed and in PATH?"}

echo "variant=$VARIANT buildtype=$BUILDTYPE builddir=$BUILDDIR prefix=$PREFIX"
echo "flags: ${FLAGS[*]}"

if [ -f "${BUILDDIR}/build.ninja" ]; then
  "${MESON}" configure "${BUILDDIR}" -Dbuildtype="${BUILDTYPE}" -Dprefix="${PREFIX}" "${EXTRA[@]}"
else
  "${MESON}" setup "${BUILDDIR}" --buildtype "${BUILDTYPE}" --prefix "${PREFIX}" "${FLAGS[@]}" "${EXTRA[@]}"
fi

"${MESON}" compile -C "${BUILDDIR}" -j "${JOBS}"

if [ -n "${INSTALL_PREFIX:-}" ]; then
  "${MESON}" install -C "${BUILDDIR}"
  echo "installed: ${PREFIX}/bin/lc0"
fi

sha256sum "${BUILDDIR}/lc0"