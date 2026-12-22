#!/usr/bin/env bash
# Build only; never installs packages or system device rules.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
command -v g++ >/dev/null || { echo 'g++ is required; install build-essential yourself.' >&2; exit 1; }
test -f "$SCRIPT_DIR/include/deptrum/aurora900_series.h"
g++ -std=c++17 -O2 -fPIC -shared -Wall -Wextra \
    -I"$SCRIPT_DIR/include" "$SCRIPT_DIR/deptrum_bridge_v2.cpp" \
    -L"$SCRIPT_DIR" -ldeptrum_stream_aurora900 -Wl,-rpath,'$ORIGIN' \
    -o "$SCRIPT_DIR/libdeptrum_bridge_v2.so.tmp"
mv "$SCRIPT_DIR/libdeptrum_bridge_v2.so.tmp" "$SCRIPT_DIR/libdeptrum_bridge_v2.so"
echo "Built $SCRIPT_DIR/libdeptrum_bridge_v2.so"
