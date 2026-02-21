#!/bin/bash
set -e

MEDIAMTX_VERSION="v1.12.3"
ARCH=$(uname -m)

if [ "$ARCH" = "aarch64" ]; then
    TARBALL="mediamtx_${MEDIAMTX_VERSION}_linux_arm64v8.tar.gz"
elif [ "$ARCH" = "armv7l" ]; then
    TARBALL="mediamtx_${MEDIAMTX_VERSION}_linux_armv7.tar.gz"
else
    echo "Unsupported architecture: $ARCH"
    exit 1
fi

cd /tmp
wget "https://github.com/bluenviron/mediamtx/releases/download/${MEDIAMTX_VERSION}/${TARBALL}"
tar xzvf "$TARBALL"

sudo mkdir -p /opt/mediamtx
sudo cp mediamtx /opt/mediamtx/
sudo chmod +x /opt/mediamtx/mediamtx

echo "MediaMTX installed to /opt/mediamtx/"
