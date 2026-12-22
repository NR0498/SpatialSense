#!/usr/bin/env bash
# build_deptrum.sh — compile deptrum_bridge.cpp → libdeptrum_bridge.so
#
# Host:      cd backend/camera && bash build_deptrum.sh
# Container: cd /app/camera    && bash build_deptrum.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_BASE="$SCRIPT_DIR/../deptrum-ros-driver-aurora930-0.2.10/ext/deptrum-stream-aurora900-linux-x86_64-v1.1.19-18.04"
SDK_INC="$SDK_BASE/include"
SDK_LIB="$SDK_BASE/lib"

echo "=== Deptrum Bridge Build ==="
echo "SDK include : $SDK_INC"
echo "SDK lib     : $SDK_LIB"

# ── Optional: install build tools if missing ────────────────────────────────
# The libusb/libudev runtime libs are already in the Docker image.
# We only need build-essential (g++) here; the -dev headers aren't required
# because deptrum_bridge.cpp doesn't include libusb or libudev headers.
if ! command -v g++ &>/dev/null; then
    echo ">>> g++ not found — installing build-essential..."
    if [ "$(id -u)" -eq 0 ]; then
        apt-get update -qq && apt-get install -y --no-install-recommends build-essential
    else
        sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends build-essential
    fi
fi

# ── udev rules (host only, interactive TTY only — skip inside Docker/CI) ──────
UDEV_SCRIPT="$SDK_BASE/scripts/setup_udev_rules.sh"
if [ -f "$UDEV_SCRIPT" ] && [ "$(id -u)" -ne 0 ] && [ -t 0 ]; then
    echo ">>> Installing udev rules..."
    sudo bash "$UDEV_SCRIPT"
    echo "    Done — unplug and replug the Aurora 930."
fi

# ── Compile ──────────────────────────────────────────────────────────────────
echo
echo ">>> Compiling deptrum_bridge.cpp..."

g++ -std=c++17 -O2 -fPIC -shared \
    -I"$SDK_INC" \
    "$SCRIPT_DIR/deptrum_bridge.cpp" \
    -L"$SDK_LIB" \
    -Wl,-rpath,"$SDK_LIB" \
    -ldeptrum_stream_aurora900 \
    -lstdc++ \
    -lpthread \
    -o "$SCRIPT_DIR/libdeptrum_bridge.so"

echo "    Built: $SCRIPT_DIR/libdeptrum_bridge.so"
echo
echo "=== Build complete ==="
echo "Smoke test: python3 -c \"import ctypes; ctypes.CDLL('$SCRIPT_DIR/libdeptrum_bridge.so'); print('OK')\""
