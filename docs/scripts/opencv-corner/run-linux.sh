#!/usr/bin/env bash
# Check that the column-strip corner patch (F.diff) gives byte-identical output to unmodified
# OpenCV 5.x on Linux x86-64, for every instruction set OpenCV dispatches to on this CPU.
# Usage: docs/scripts/opencv-corner/run-linux.sh 2>&1 | tee opencv-corner-linux.log
# Works on a Linux host or on macOS with Docker Desktop (x86-64 is then emulated: AVX2, no AVX-512).
# Full outputs are saved in ./opencv-corner-out/ (OUT=... to change).
#   PLATFORM=linux/arm64 ...   # to check ARM64 instead (default: linux/amd64)
#   THREADS=pthreads|tbb|openmp  (default: pthreads, OpenCV's Linux default)
#   IPP=ON                       build with Intel IPP (x86 only; default OFF)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
platform="${PLATFORM:-linux/amd64}"
threads="${THREADS:-pthreads}"
ipp="${IPP:-OFF}"
base=96c6e045db12e19df5d92cac33de7bee18a17667
out="${OUT:-$PWD/opencv-corner-out}"; mkdir -p "$out"
cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
echo "host: $(uname -s) $(uname -m), $cores cores; container platform $platform; threading $threads; IPP $ipp"
echo "patch: $(grep -c '^diff --git' "$here/F.diff") files, sha $(shasum "$here/F.diff" 2>/dev/null | cut -c1-12 || sha1sum "$here/F.diff" | cut -c1-12)"
docker run --rm --platform "$platform" -e THREADS="$threads" -e IPP="$ipp" -e BASE="$base" -v "$here":/s:ro -v "$out":/out ubuntu:24.04 bash -euo pipefail -c '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null && apt-get install -y -qq git cmake g++ make ca-certificates >/dev/null 2>&1
  if [ "$THREADS" = tbb ]; then apt-get install -y -qq libtbb-dev >/dev/null 2>&1; fi
  git init -q /base && cd /base && git remote add origin https://github.com/opencv/opencv.git
  git fetch -q --depth 1 origin "$BASE" && git checkout -q FETCH_HEAD
  echo "base: $(git log -1 --format="%h %s")"
  cp -r /base /f && cd /f && git apply /s/F.diff && git diff --stat
  flags="-DCMAKE_BUILD_TYPE=Release -DBUILD_LIST=core,imgproc,features,flann,ts -DBUILD_TESTS=ON -DBUILD_PERF_TESTS=OFF
    -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python3=OFF -DWITH_IPP=$IPP -DWITH_OPENCL=OFF
    -DWITH_KLEIDICV=OFF -DWITH_ITT=OFF -DBUILD_JAVA=OFF"
  case "$THREADS" in tbb) flags="$flags -DWITH_TBB=ON";; openmp) flags="$flags -DWITH_OPENMP=ON";; esac
  for v in base f; do
    cmake -S /$v -B /b-$v $flags >/cmake-$v.log 2>&1 || { tail -30 /cmake-$v.log; exit 1; }
    cmake --build /b-$v -j "$(nproc)" --target opencv_test_imgproc opencv_test_features >/make-$v.log 2>&1 || { grep -m20 -E "error" /make-$v.log; exit 1; }
    inc="-I/b-$v -I/$v/include"; for m in core imgproc features flann; do inc="$inc -I/$v/modules/$m/include"; done
    g++ -O2 -std=c++17 $inc /s/ident.cpp -L/b-$v/lib -lopencv_features -lopencv_imgproc -lopencv_core -lpthread -Wl,-rpath,/b-$v/lib -o /ident-$v
  done
  grep -E "Parallel framework|CPU/HW features|Baseline|Dispatched|IPP" /cmake-f.log | head -8
  status=0
  # OpenCV matches hardware feature names (core/src/system.cpp), not dispatch group names.
  noavx512="AVX512F,AVX512BW,AVX512CD,AVX512DQ,AVX512VL,AVX512VNNI,AVX512IFMA,AVX512VBMI,AVX512VBMI2,AVX512BITALG,AVX512VPOPCNTDQ"
  for mode in default noavx512 sse; do
    case $mode in default) disable="";; noavx512) disable="$noavx512";; sse) disable="$noavx512,AVX2,FMA3,AVX";; esac
    echo "==== $mode: OPENCV_CPU_DISABLE=${disable:-<none>}"
    OPENCV_CPU_DISABLE="$disable" /ident-base > /out-base.txt 2>/dev/null
    OPENCV_CPU_DISABLE="$disable" /ident-f > /out-f.txt 2>/dev/null
    head -1 /out-f.txt
    cp /out-base.txt /out/base-$mode.txt; cp /out-f.txt /out/f-$mode.txt
    if diff -q /out-base.txt /out-f.txt >/dev/null; then echo "IDENTICAL: $(grep -c "^t" /out-f.txt) outputs"; else
      echo "DIFFERENT: $(diff /out-base.txt /out-f.txt | grep -c "^>") of $(grep -c "^t" /out-f.txt) lines"; status=1
      paste -d" " /out-base.txt /out-f.txt | awk -f /s/summarize.awk | sort | head -40; fi
    tail -1 /out-f.txt
  done
  for v in base f; do
    echo "==== $v new synthetic tests (existing corner tests need opencv_extra data, not in the container)"
    for t in "opencv_test_imgproc Imgproc_CornerEigenValsVecs.parallel_matches_serial" "opencv_test_features Imgproc_GoodFeatureToT.parallel_harris_tie"; do
      set -- $t
      if [ $v = base ]; then echo "  $2: not in base"; continue; fi
      /b-$v/bin/$1 --gtest_filter="$2" > /test.log 2>&1 && echo "  $2: PASSED" || { echo "  $2: FAILED"; grep -E "Failure|Expected|Which is" /test.log | head -6; status=1; }
    done
  done
  [ $status = 0 ] && echo "== ALL OUTPUTS IDENTICAL" || echo "== OUTPUT DIFFERENCES FOUND"
  exit $status
'
