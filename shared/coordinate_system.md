# World Coordinate Convention

The Ball Tracking to Animated Character Pipeline uses a **right-hand coordinate system** with **Y-up**, consistent with common 3D graphics and game engines (Unity, Godot, OpenGL).

## Axes

| Axis | Direction | Typical Use |
|------|-----------|-------------|
| **X** | Right | Horizontal (court width) |
| **Y** | Up | Vertical (height) |
| **Z** | Forward (out of screen) | Depth (court length) |

## Right-Hand Rule

- **X** × **Y** = **Z**
- **Y** × **Z** = **X**
- **Z** × **X** = **Y**

Point your right hand: thumb = X, index = Y, middle = Z.

## Origin

- Origin (0, 0, 0) is defined during calibration (Concern 2).
- Typically placed at court center or a known reference point (e.g., ChArUco board center).

## Units

- **Meters** for world-space positions.
- Triangulation output and animation input use meters.

## Camera Coordinates

- Each camera has its own camera-space (OpenCV convention: X right, Y down, Z forward).
- Calibration matrices transform from camera-space to world-space.
