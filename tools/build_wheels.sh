#!/usr/bin/env bash
# Run in manylinux_2_28 x86-64. Pass an sdist followed by the target Python executables.
set -euo pipefail
umask 022
sdist=$(realpath "${1:?expected an sdist}")
shift
: "${1:?expected at least one Python executable}"
out=$(dirname "$sdist")
builder=$(realpath "$0")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
tar -xzf "$sdist"
src="$work/$(basename "$sdist" .tar.gz)"

# Build both precisions once. SIMD instructions are selected at runtime by FFTW.
curl -fsSLO https://www.fftw.org/fftw-3.3.10.tar.gz
echo '56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467  fftw-3.3.10.tar.gz' | sha256sum -c -
tar -xzf fftw-3.3.10.tar.gz
export CFLAGS="${CFLAGS:-} -O3 -ffp-contract=off -march=x86-64 -mtune=generic"
export CXXFLAGS="${CXXFLAGS:-} -march=x86-64 -mtune=generic"
for precision in double float; do
  flags=()
  if [[ $precision == float ]]; then flags=(--enable-float --enable-sse); fi
  mkdir "$precision"
  (cd "$precision"
   ../fftw-3.3.10/configure --prefix="$work/fftw" --disable-fortran --disable-doc \
     --enable-shared --disable-static --enable-sse2 --enable-avx --enable-avx2 "${flags[@]}"
   # Keep host-specific compiler paths out of the libraries.
   sed -i 's|^#define FFTW_CC .*|#define FFTW_CC "gcc -O3 -ffp-contract=off -march=x86-64 -mtune=generic"|' config.h
   make -j2
   make install)
done

# Carry the licenses and corresponding sources with the native libraries.
gcc=https://raw.githubusercontent.com/gcc-mirror/gcc/releases/gcc-8.5.0
curl -fsSLo GCC-GPL-3.0.txt "$gcc/COPYING3"
curl -fsSLo GCC-exception-3.1.txt "$gcc/COPYING.RUNTIME"
sha256sum -c <<'SUMS'
8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903  GCC-GPL-3.0.txt
9d6b43ce4d8de0c878bf16b54d8e7a10d9bd42b75178153e3af6a815bdc90f74  GCC-exception-3.1.txt
SUMS
cp fftw-3.3.10/COPYING FFTW-GPL-2.0.txt
sed -n '1,/^ \*\//p' fftw-3.3.10/api/fftw3.h > FFTW-header.txt

for py in "$@"; do
  (
    tag=$("$py" -c 'import sys; print(sys.implementation.cache_tag)')
    mkdir "$tag"
    cd "$tag"
    "$py" -m venv build
    export PATH="$PWD/build/bin:$PATH"
    python -m pip install build==1.6.1 scikit-build-core==1.2.1 pybind11==3.1.0 \
      auditwheel==6.8.2 patchelf==0.19.3.0 wheel==0.48.0
    python -m build --wheel --no-isolation -o raw "$src" \
      -Ccmake.define.GW_HIP=OFF -Ccmake.define.GW_CUDA=OFF \
      -Ccmake.define.FFTW_INCLUDE="$work/fftw/include" \
      -Ccmake.define.FFTW_DOUBLE="$work/fftw/lib/libfftw3.so" \
      -Ccmake.define.FFTW_FLOAT="$work/fftw/lib/libfftw3f.so"
    AUDITWHEEL_LD_LIBRARY_PATH="$work/fftw/lib${AUDITWHEEL_LD_LIBRARY_PATH:+:$AUDITWHEEL_LD_LIBRARY_PATH}" \
      auditwheel repair --plat manylinux_2_28_x86_64 --lib-sdir /.libs -w repaired raw/*.whl
    wheel unpack -d stage repaired/*.whl
    info="stage/${src##*/}/${src##*/}.dist-info"
    mkdir finished "$info/sources"
    cp "$sdist" "$builder" "$work/fftw-3.3.10.tar.gz" "$info/sources/"
    cp "$work"/{FFTW,GCC}-*.txt "$info/licenses/"
    cp "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"/pybind11-*.dist-info/licenses/LICENSE "$info/licenses/pybind11.txt"
    sed -i 's/^License-Expression: MIT$/License-Expression: MIT AND BSD-2-Clause AND BSD-3-Clause AND GPL-2.0-or-later AND (GPL-3.0-or-later WITH GCC-exception-3.1)/' "$info/METADATA"
    for file in "$info"/licenses/*.txt; do
      sed -i "/^License-File: LICENSE$/a License-File: $(basename "$file")" "$info/METADATA"
    done
    wheel pack -d finished stage/*
    auditwheel show finished/*.whl
    cp finished/*.whl "$out/"
  )
done
