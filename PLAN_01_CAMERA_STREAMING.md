# Plan 01 — Camera Capture & Livestreaming (MediaMTX + Raspberry Pi)

## Goal
Set up 4 Raspberry Pi units, each with a CSI camera module, streaming synchronized H.264 video over RTSP using MediaMTX. A central server can pull all 4 feeds simultaneously.

---

## Architecture

```
RPi-1 (192.168.1.11)       RPi-2 (192.168.1.12)
  MediaMTX → :8554/cam       MediaMTX → :8554/cam
        \                         /
         ───── Local Network ─────
        /                         \
  MediaMTX → :8554/cam       MediaMTX → :8554/cam
RPi-3 (192.168.1.13)       RPi-4 (192.168.1.14)

                    │
                    ▼
          Central Server (192.168.1.100)
          Pulls all 4 RTSP streams
```

---

## Implementation Steps

### Step 1: Base OS Setup (per Pi)

Each Pi gets Raspberry Pi OS Lite (64-bit Bookworm).

**File: `scripts/setup_pi_base.sh`**
```bash
#!/bin/bash
# Run on each Pi after fresh OS install

sudo apt update && sudo apt upgrade -y
sudo apt install -y libfreetype6 libcamera0 rpicam-apps ntp

# Verify camera is detected
rpicam-still -n -o /tmp/test.jpg
ls -la /tmp/test.jpg  # Should be non-zero

# Set unique hostname
# Pass PI_NUMBER=1|2|3|4 as env var
sudo hostnamectl set-hostname "pi-cam-${PI_NUMBER}"
```

### Step 2: NTP Time Synchronization

Critical for multi-camera triangulation — all Pis must agree on time within ~5ms.

**File: `configs/ntp.conf`** (same for all Pis)
```
# Point all Pis to same NTP server (your router or a local NTP server)
server 192.168.1.1 iburst prefer
# Fallback
server pool.ntp.org iburst

driftfile /var/lib/ntp/ntp.drift
```

### Step 3: Install MediaMTX (per Pi)

**File: `scripts/install_mediamtx.sh`**
```bash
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
```

### Step 4: MediaMTX Configuration

**File: `configs/mediamtx.yml`** (template — deployed to each Pi)
```yaml
###############################################
# MediaMTX Configuration for RPi Camera Node
###############################################

# Logging
logLevel: info
logDestinations: [stdout]

# RTSP server
rtsp: true
rtspAddress: :8554
rtspTransports: [tcp]  # TCP for reliability, avoids UDP packet loss

# Disable protocols we don't need
rtmp: false
hls: false
webrtc: false
srt: false

# Authentication (optional but recommended)
authMethod: internal
authInternalUsers:
  - user: viewer
    pass: "${VIEWER_PASSWORD}"
    permissions:
      - action: read
        path: "cam"
  - user: any
    pass: ""
    permissions:
      - action: read
        path: "cam"

# Camera path
paths:
  cam:
    source: rpiCamera
    sourceOnDemand: false          # Always stream, don't wait for viewer
    rpiCameraWidth: 1280
    rpiCameraHeight: 720
    rpiCameraFPS: 30
    rpiCameraBitrate: 2000000      # 2 Mbps — good balance
    rpiCameraCodec: hardwareH264
    rpiCameraIDRPeriod: 30         # Keyframe every 30 frames (1 sec)
    # Adjust per physical mount:
    # rpiCameraVFlip: true
    # rpiCameraHFlip: true
```

### Step 5: Systemd Service

**File: `configs/mediamtx.service`**
```ini
[Unit]
Description=MediaMTX RTSP Camera Server
Wants=network-online.target
After=network-online.target

[Service]
User=root
WorkingDirectory=/opt/mediamtx
ExecStart=/opt/mediamtx/mediamtx /opt/mediamtx/mediamtx.yml
Restart=on-failure
RestartSec=3
SupplementaryGroups=video

[Install]
WantedBy=multi-user.target
```

**File: `scripts/enable_service.sh`**
```bash
#!/bin/bash
sudo cp configs/mediamtx.yml /opt/mediamtx/mediamtx.yml
sudo cp configs/mediamtx.service /etc/systemd/system/mediamtx.service
sudo systemctl daemon-reload
sudo systemctl enable mediamtx
sudo systemctl start mediamtx
sudo systemctl status mediamtx
```

### Step 6: Verification Script (run from central server)

**File: `scripts/verify_streams.sh`**
```bash
#!/bin/bash
# Verify all 4 RTSP streams are accessible

PI_IPS=("192.168.1.11" "192.168.1.12" "192.168.1.13" "192.168.1.14")

for i in "${!PI_IPS[@]}"; do
    IP="${PI_IPS[$i]}"
    STREAM="rtsp://${IP}:8554/cam"
    echo "Testing Pi $((i+1)) at ${STREAM}..."

    # Use ffprobe to check stream health
    timeout 10 ffprobe -v quiet -show_streams -i "$STREAM" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo "  ✓ Pi $((i+1)) OK"
    else
        echo "  ✗ Pi $((i+1)) FAILED"
    fi
done
```

### Step 7: Multi-Stream Capture Module (Python — used by Concern 2)

**File: `src/streaming/multi_stream_reader.py`**
```python
"""
Multi-camera RTSP stream reader.
Provides synchronized frame access from all 4 cameras.
Used by the triangulation pipeline (Concern 2).
"""
import cv2
import threading
import time
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class CameraConfig:
    id: int
    ip: str
    port: int = 8554
    path: str = "cam"

    @property
    def rtsp_url(self) -> str:
        return f"rtsp://{self.ip}:{self.port}/{self.path}"


@dataclass
class TimestampedFrame:
    frame: np.ndarray
    timestamp: float
    camera_id: int


class RTSPReader:
    """Reads a single RTSP stream in a background thread."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[TimestampedFrame] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        if not self._cap.isOpened():
            raise ConnectionError(f"Cannot open {self.config.rtsp_url}")
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                ts = time.time()
                with self._lock:
                    self._frame = TimestampedFrame(
                        frame=frame, timestamp=ts, camera_id=self.config.id
                    )
            else:
                time.sleep(0.01)

    def get_frame(self) -> Optional[TimestampedFrame]:
        with self._lock:
            return self._frame

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()


class MultiCameraReader:
    """Manages all 4 camera streams and provides quasi-synchronized frames."""

    def __init__(self, cameras: List[CameraConfig]):
        self.readers = [RTSPReader(cam) for cam in cameras]

    def start_all(self):
        for r in self.readers:
            r.start()

    def get_synced_frames(
        self, max_time_diff: float = 0.05
    ) -> Optional[List[TimestampedFrame]]:
        """Get frames from all cameras within max_time_diff seconds of each other."""
        frames = [r.get_frame() for r in self.readers]
        if any(f is None for f in frames):
            return None

        timestamps = [f.timestamp for f in frames]
        if max(timestamps) - min(timestamps) > max_time_diff:
            return None  # Frames too far apart

        return frames

    def stop_all(self):
        for r in self.readers:
            r.stop()
```

---

## File Structure

```
concern_01_streaming/
├── scripts/
│   ├── setup_pi_base.sh          # Base OS setup per Pi
│   ├── install_mediamtx.sh       # Download and install MediaMTX binary
│   ├── enable_service.sh         # Deploy config and enable systemd service
│   ├── verify_streams.sh         # Test all 4 streams from central server
│   └── deploy_all.sh             # Ansible/SSH loop to set up all 4 Pis
├── configs/
│   ├── mediamtx.yml              # MediaMTX RTSP config (template)
│   ├── mediamtx.service          # Systemd unit file
│   └── ntp.conf                  # NTP config for time sync
└── src/
    └── streaming/
        ├── __init__.py
        └── multi_stream_reader.py  # Python RTSP reader (used by Concern 2)
```

---

## Testing Checklist

- [ ] Each Pi camera produces image via `rpicam-still`
- [ ] MediaMTX starts without errors on each Pi
- [ ] Each stream viewable in VLC: `rtsp://<ip>:8554/cam`
- [ ] All 4 streams viewable simultaneously on central server
- [ ] NTP drift between Pis is < 5ms (`ntpq -p` on each)
- [ ] `verify_streams.sh` passes for all 4 cameras
- [ ] `MultiCameraReader` can pull synchronized frames in Python
- [ ] Streams recover after Pi reboot (systemd restart)
- [ ] Latency from camera to central server < 200ms

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| "Camera not available" | Check `rpicam-hello --list-cameras`, ensure ribbon cable seated |
| High latency | Reduce resolution to 640×480, lower bitrate to 1Mbps |
| Frame drops | Switch to Ethernet, or increase `rpiCameraBitrate` |
| VLC won't connect | Ensure `rtspTransports: [tcp]` is set, check firewall |
| Streams out of sync | Verify NTP, consider PTP if < 1ms needed |
