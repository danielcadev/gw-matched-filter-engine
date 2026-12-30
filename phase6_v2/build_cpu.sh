#!/usr/bin/env bash
set -euo pipefail
source phase6_v2/env.sh
g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -fopenmp phase6_v2/pairs.cpp -o phase6_v2/pairs
