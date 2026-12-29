set -eu
source env.sh
g++ --version | head -1
pkg-config --modversion fftw3 fftw3f
flags=(-std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -fPIC -shared)
g++ "${flags[@]}" filter.cpp -lfftw3 -o filter64.so
g++ "${flags[@]}" -DSINGLE filter.cpp -lfftw3f -o filter32.so
