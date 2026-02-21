# Master Plan — Ball Tracking to Animated Character Pipeline

## Project Overview

A real-time pipeline that captures a ball's 3D position from 4 Raspberry Pi cameras, triangulates it into world-space coordinates, and drives a character animation using neural motion synthesis (AI4Animation-style).

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        SYSTEM ARCHITECTURE                              │
│                                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐               │
│  │  RPi #1  │  │  RPi #2  │  │  RPi #3  │  │  RPi #4  │               │
│  │ Camera   │  │ Camera   │  │ Camera   │  │ Camera   │               │
│  │ MediaMTX │  │ MediaMTX │  │ MediaMTX │  │ MediaMTX │               │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘               │
│       │ RTSP         │ RTSP        │ RTSP        │ RTSP                │
│       └──────────┬───┴─────────────┴───┬─────────┘                     │
│                  ▼                     ▼                                │
│         ┌────────────────────────────────────┐                         │
│         │       CONCERN 2: TRIANGULATION     │                         │
│         │  ┌──────────┐  ┌────────────────┐  │                         │
│         │  │ OpenCV   │  │ Ball Detector  │  │                         │
│         │  │ Calibrate│  │ (per-camera)   │  │                         │
│         │  └──────────┘  └───────┬────────┘  │                         │
│         │                        ▼           │                         │
│         │              ┌──────────────┐      │                         │
│         │              │ Multi-View   │      │                         │
│         │              │ Triangulator │      │                         │
│         │              └──────┬───────┘      │                         │
│         └─────────────────────┼──────────────┘                         │
│                               ▼                                        │
│                     (x, y, z) + velocity                               │
│                               │                                        │
│         ┌─────────────────────┼──────────────┐                         │
│         │    CONCERN 3: AI ANIMATION         │                         │
│         │              ┌──────▼───────┐      │                         │
│         │              │ Trajectory   │      │                         │
│         │              │ Smoother     │      │                         │
│         │              └──────┬───────┘      │                         │
│         │              ┌──────▼───────┐      │                         │
│         │              │ Motion Net   │      │                         │
│         │              │ (PFNN/MANN)  │      │                         │
│         │              └──────┬───────┘      │                         │
│         │              ┌──────▼───────┐      │                         │
│         │              │ Unity/Godot  │      │                         │
│         │              │ Runtime      │      │                         │
│         │              └──────────────┘      │                         │
│         └────────────────────────────────────┘                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Concern Breakdown

| # | Concern | Plan File | Language/Stack | Runs On |
|---|---------|-----------|---------------|---------|
| 1 | Camera Capture & Streaming | `PLAN_01_CAMERA_STREAMING.md` | Bash, YAML, systemd | 4× Raspberry Pi |
| 2 | Calibration & Triangulation | `PLAN_02_BALL_TRIANGULATION.md` | Python, OpenCV, NumPy | Central Server (GPU optional) |
| 3 | AI Motion Synthesis | `PLAN_03_AI_ANIMATION.md` | Python/PyTorch + C#/Unity | Central Server + Unity Runtime |

## Inter-Concern Interfaces

### Interface A: Camera → Triangulation
- **Protocol:** RTSP over TCP
- **Endpoints:** `rtsp://<pi-N-ip>:8554/cam` for N ∈ {1,2,3,4}
- **Format:** H.264, 1280×720, 30fps
- **Sync:** NTP time-sync across all Pis (< 5ms drift target)

### Interface B: Triangulation → Animation
- **Protocol:** ZeroMQ PUB/SUB or WebSocket
- **Message format (JSON):**
```json
{
  "timestamp": 1708000000.123,
  "position": [1.23, 0.45, 3.67],
  "velocity": [0.5, 0.1, -0.3],
  "confidence": 0.95
}
```
- **Rate:** 30 Hz (matching camera fps)

## Shared Dependencies

```
shared/
├── config.yaml              # All IPs, ports, calibration paths
├── coordinate_system.md     # World coordinate convention (right-hand, Y-up)
└── proto/
    └── ball_position.proto  # Optional protobuf for binary perf
```

## Build Order

1. **Phase 1:** Get Concern 1 working — all 4 cameras streaming reliably
2. **Phase 2:** Calibrate and verify triangulation with known positions
3. **Phase 3:** Integrate real-time ball detection + triangulation
4. **Phase 4:** Train/load motion model and connect animation pipeline
5. **Phase 5:** End-to-end integration and latency optimization

## Hardware Requirements

- 4× Raspberry Pi (3B+/4/5) with CSI camera modules
- 1× Central server (Linux, ideally with NVIDIA GPU for inference)
- Reliable local network (Ethernet preferred, WiFi 5 minimum)
- Printed calibration pattern (ChArUco board recommended, A2 size)
- Colored ball (bright, solid color — orange/yellow for contrast)
