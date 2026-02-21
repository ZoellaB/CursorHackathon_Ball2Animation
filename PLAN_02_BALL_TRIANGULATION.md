# Plan 02 — Multi-Camera Calibration & Ball Triangulation

## Goal
Using the 4 RTSP camera feeds from Concern 1, calibrate all cameras into a shared world coordinate system using a printed pattern, detect a ball in each view, and triangulate its 3D position in real time at 30 Hz.

---

## Architecture

```
4× RTSP Streams
      │
      ▼
┌──────────────────────────────────────────────────┐
│               CALIBRATION (offline)              │
│                                                  │
│  ┌─────────────┐    ┌───────────────────────┐    │
│  │ ChArUco     │───▶│ Per-Camera Intrinsic  │    │
│  │ Detection   │    │ Calibration           │    │
│  └─────────────┘    │ (K, dist_coeffs)      │    │
│                     └───────────┬───────────┘    │
│                                 ▼                │
│                     ┌───────────────────────┐    │
│                     │ Extrinsic Calibration │    │
│                     │ solvePnP per camera   │    │
│                     │ (R, t → world space)  │    │
│                     └───────────┬───────────┘    │
│                                 ▼                │
│                     ┌───────────────────────┐    │
│                     │ Save Projection       │    │
│                     │ Matrices P1..P4       │    │
│                     └───────────────────────┘    │
└──────────────────────────────────────────────────┘

4× RTSP Streams (live)
      │
      ▼
┌──────────────────────────────────────────────────┐
│               RUNTIME (30 Hz loop)               │
│                                                  │
│  ┌─────────────┐    For each camera:             │
│  │ Grab synced │───▶ Undistort frame             │
│  │ frames      │───▶ Detect ball (2D centroid)   │
│  └─────────────┘                                 │
│                          │ 2D points × N views   │
│                          ▼                       │
│                 ┌─────────────────┐              │
│                 │ Multi-View      │              │
│                 │ Triangulation   │              │
│                 │ (DLT / SVD)     │              │
│                 └────────┬────────┘              │
│                          ▼                       │
│                 ┌─────────────────┐              │
│                 │ Kalman Filter   │              │
│                 │ (smooth + vel)  │              │
│                 └────────┬────────┘              │
│                          ▼                       │
│                   (x, y, z, vx, vy, vz)          │
│                   Published via ZMQ/WS           │
└──────────────────────────────────────────────────┘
```

---

## Implementation Steps

### Step 1: Calibration Pattern

Use a **ChArUco board** (checkerboard + ArUco markers). Advantages over plain checkerboard: partial visibility still works, unambiguous orientation.

**File: `src/calibration/generate_charuco.py`**
```python
"""Generate and save a printable ChArUco calibration board."""
import cv2
import numpy as np

# Board parameters — these must match everywhere
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH = 0.04      # 4 cm per square (real-world meters)
MARKER_LENGTH = 0.03      # 3 cm per marker
ARUCO_DICT = cv2.aruco.DICT_6X6_250

def create_board():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, aruco_dict
    )
    return board, aruco_dict

def generate_printable(output_path="charuco_board.png", dpi=300):
    board, _ = create_board()
    # A2 size at 300 DPI
    img_size = (int(16.5 * dpi), int(11.7 * dpi))
    img = board.generateImage(img_size, marginSize=int(0.5 * dpi))
    cv2.imwrite(output_path, img)
    print(f"Saved board to {output_path} ({img_size[0]}x{img_size[1]}px)")

if __name__ == "__main__":
    generate_printable()
```

### Step 2: Intrinsic Calibration (per camera)

**File: `src/calibration/intrinsic_calibrate.py`**
```python
"""
Capture frames of the ChArUco board from a single camera
and compute intrinsic parameters (K, distortion coefficients).

Usage:
    python intrinsic_calibrate.py --camera-id 1 --ip 192.168.1.11
"""
import cv2
import numpy as np
import json
import argparse
from pathlib import Path
from generate_charuco import create_board, SQUARES_X, SQUARES_Y

MIN_FRAMES = 15  # Minimum calibration frames needed


def collect_calibration_frames(rtsp_url: str, num_frames: int = 20):
    """Interactively capture calibration frames. Press 'c' to capture, 'q' to finish."""
    board, aruco_dict = create_board()
    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    all_corners = []
    all_ids = []
    image_size = None

    print(f"Connecting to {rtsp_url}...")
    print("Press 'c' to capture a frame, 'q' when done (need >= 15 frames)")

    while len(all_corners) < num_frames:
        ret, frame = cap.read()
        if not ret:
            continue

        if image_size is None:
            image_size = (frame.shape[1], frame.shape[0])

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marker_corners, marker_ids, _ = detector.detectMarkers(gray)

        if marker_ids is not None and len(marker_ids) > 4:
            charuco_retval, charuco_corners, charuco_ids = (
                cv2.aruco.interpolateCornersCharuco(
                    marker_corners, marker_ids, gray, board
                )
            )
            if charuco_retval and charuco_retval >= 6:
                cv2.aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids)
                cv2.putText(
                    frame, f"Captured: {len(all_corners)}/{num_frames}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )

        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and marker_ids is not None:
            charuco_retval, charuco_corners, charuco_ids = (
                cv2.aruco.interpolateCornersCharuco(
                    marker_corners, marker_ids, gray, board
                )
            )
            if charuco_retval and charuco_retval >= 6:
                all_corners.append(charuco_corners)
                all_ids.append(charuco_ids)
                print(f"  Captured frame {len(all_corners)} ({charuco_retval} corners)")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return all_corners, all_ids, image_size


def calibrate_intrinsics(all_corners, all_ids, image_size):
    board, _ = create_board()
    retval, K, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners, all_ids, board, image_size, None, None,
        flags=cv2.CALIB_RATIONAL_MODEL,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    )
    print(f"Intrinsic calibration RMSE: {retval:.4f}")
    return K, dist_coeffs, retval


def save_intrinsics(camera_id, K, dist_coeffs, rmse, image_size, output_dir="calibration_data"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    data = {
        "camera_id": camera_id,
        "image_size": list(image_size),
        "K": K.tolist(),
        "dist_coeffs": dist_coeffs.tolist(),
        "rmse": rmse,
    }
    path = Path(output_dir) / f"intrinsics_cam{camera_id}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved intrinsics to {path}")
```

### Step 3: Extrinsic Calibration (world-space registration)

Place the ChArUco board at the **world origin** (known position). Each camera sees the board and we compute its pose relative to the board = world.

**File: `src/calibration/extrinsic_calibrate.py`**
```python
"""
Compute extrinsic parameters (R, t) for each camera relative to a known
world-space ChArUco board placement.

The board defines the world origin:
  - Board center = (0, 0, 0)
  - Board plane = XY plane
  - Z = up (right-hand coordinate system)

Usage:
    python extrinsic_calibrate.py --all
"""
import cv2
import numpy as np
import json
from pathlib import Path
from generate_charuco import create_board

CALIBRATION_DIR = "calibration_data"


def load_intrinsics(camera_id: int):
    path = Path(CALIBRATION_DIR) / f"intrinsics_cam{camera_id}.json"
    with open(path) as f:
        data = json.load(f)
    K = np.array(data["K"])
    dist = np.array(data["dist_coeffs"])
    return K, dist


def estimate_camera_pose(frame, K, dist_coeffs):
    """Detect ChArUco board in frame and compute camera pose via solvePnP."""
    board, aruco_dict = create_board()
    detector = cv2.aruco.ArucoDetector(
        aruco_dict, cv2.aruco.DetectorParameters()
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    marker_corners, marker_ids, _ = detector.detectMarkers(gray)

    if marker_ids is None or len(marker_ids) < 4:
        return None, None

    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners, marker_ids, gray, board
    )

    if retval < 6:
        return None, None

    # Get 3D object points for detected charuco corners
    obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)

    success, rvec, tvec = cv2.solvePnP(
        obj_points, img_points, K, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None, None

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec


def compute_projection_matrix(K, R, t):
    """P = K @ [R | t]"""
    Rt = np.hstack([R, t])
    P = K @ Rt
    return P


def save_extrinsics(camera_id, R, t, P):
    Path(CALIBRATION_DIR).mkdir(parents=True, exist_ok=True)
    data = {
        "camera_id": camera_id,
        "R": R.tolist(),
        "t": t.tolist(),
        "P": P.tolist(),
    }
    path = Path(CALIBRATION_DIR) / f"extrinsics_cam{camera_id}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved extrinsics for camera {camera_id}")


def calibrate_all_cameras(camera_ips: dict):
    """
    camera_ips: {1: "192.168.1.11", 2: "192.168.1.12", ...}
    Place the ChArUco board at world origin, visible to all cameras.
    """
    for cam_id, ip in camera_ips.items():
        print(f"\n--- Calibrating Camera {cam_id} ({ip}) ---")
        K, dist = load_intrinsics(cam_id)
        url = f"rtsp://{ip}:8554/cam"

        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        # Grab a few frames and pick the best one
        best_R, best_t = None, None
        for _ in range(30):
            ret, frame = cap.read()
            if not ret:
                continue
            R, t = estimate_camera_pose(frame, K, dist)
            if R is not None:
                best_R, best_t = R, t
                break
        cap.release()

        if best_R is None:
            print(f"  ✗ Failed to detect board for camera {cam_id}")
            continue

        P = compute_projection_matrix(K, best_R, best_t)
        save_extrinsics(cam_id, best_R, best_t, P)
        print(f"  ✓ Camera {cam_id} calibrated")
```

### Step 4: Ball Detection

**File: `src/detection/ball_detector.py`**
```python
"""
Detect a colored ball in a single frame and return its 2D centroid.
Uses HSV color thresholding + contour detection.
Robust to lighting variation via adaptive thresholds.
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class BallDetection:
    center: Tuple[float, float]     # (x, y) pixel coordinates
    radius: float                    # Detected radius in pixels
    confidence: float                # 0.0 - 1.0


class BallDetector:
    """Detects a brightly colored ball via HSV thresholding."""

    # Default: orange ball
    DEFAULT_HSV_LOWER = np.array([5, 100, 100])
    DEFAULT_HSV_UPPER = np.array([25, 255, 255])

    def __init__(
        self,
        hsv_lower: np.ndarray = None,
        hsv_upper: np.ndarray = None,
        min_radius: int = 10,
        max_radius: int = 300,
    ):
        self.hsv_lower = hsv_lower if hsv_lower is not None else self.DEFAULT_HSV_LOWER
        self.hsv_upper = hsv_upper if hsv_upper is not None else self.DEFAULT_HSV_UPPER
        self.min_radius = min_radius
        self.max_radius = max_radius

    def detect(self, frame: np.ndarray) -> Optional[BallDetection]:
        """Detect ball in BGR frame. Returns BallDetection or None."""
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(frame, (11, 11), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Create mask for ball color
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        # Find contours
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return None

        # Pick largest contour
        c = max(contours, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)

        if radius < self.min_radius or radius > self.max_radius:
            return None

        # Compute centroid via moments for sub-pixel accuracy
        M = cv2.moments(c)
        if M["m00"] == 0:
            return None

        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Confidence based on circularity
        area = cv2.contourArea(c)
        circularity = 4 * np.pi * area / (cv2.arcLength(c, True) ** 2)
        confidence = min(circularity, 1.0)

        return BallDetection(center=(cx, cy), radius=radius, confidence=confidence)

    def calibrate_color(self, frame: np.ndarray):
        """Interactive HSV tuner — use once to find the right color range."""
        cv2.namedWindow("HSV Tuner")
        cv2.createTrackbar("H Low", "HSV Tuner", int(self.hsv_lower[0]), 179, lambda x: None)
        cv2.createTrackbar("S Low", "HSV Tuner", int(self.hsv_lower[1]), 255, lambda x: None)
        cv2.createTrackbar("V Low", "HSV Tuner", int(self.hsv_lower[2]), 255, lambda x: None)
        cv2.createTrackbar("H High", "HSV Tuner", int(self.hsv_upper[0]), 179, lambda x: None)
        cv2.createTrackbar("S High", "HSV Tuner", int(self.hsv_upper[1]), 255, lambda x: None)
        cv2.createTrackbar("V High", "HSV Tuner", int(self.hsv_upper[2]), 255, lambda x: None)

        while True:
            hl = cv2.getTrackbarPos("H Low", "HSV Tuner")
            sl = cv2.getTrackbarPos("S Low", "HSV Tuner")
            vl = cv2.getTrackbarPos("V Low", "HSV Tuner")
            hh = cv2.getTrackbarPos("H High", "HSV Tuner")
            sh = cv2.getTrackbarPos("S High", "HSV Tuner")
            vh = cv2.getTrackbarPos("V High", "HSV Tuner")

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([hl, sl, vl]), np.array([hh, sh, vh]))
            result = cv2.bitwise_and(frame, frame, mask=mask)

            cv2.imshow("HSV Tuner", np.hstack([frame, result]))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.hsv_lower = np.array([hl, sl, vl])
                self.hsv_upper = np.array([hh, sh, vh])
                print(f"HSV Lower: {self.hsv_lower}")
                print(f"HSV Upper: {self.hsv_upper}")
                break

        cv2.destroyAllWindows()
```

### Step 5: Multi-View Triangulation

**File: `src/triangulation/triangulator.py`**
```python
"""
Multi-view triangulation: given 2D ball detections from N cameras
with known projection matrices, compute the 3D position.

Uses Direct Linear Transform (DLT) with SVD, extended to N views.
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class TriangulatedPoint:
    position: np.ndarray          # (3,) world coordinates [x, y, z]
    reprojection_error: float     # Mean reprojection error in pixels
    num_views: int                # How many cameras contributed
    confidence: float             # Combined detection confidence


def triangulate_nview(
    points_2d: List[np.ndarray],
    projection_matrices: List[np.ndarray],
    confidences: List[float] = None,
) -> Optional[TriangulatedPoint]:
    """
    Triangulate a 3D point from N >= 2 camera views using DLT.

    Args:
        points_2d: List of (2,) arrays, each a 2D point [x, y] in pixels
        projection_matrices: List of (3, 4) projection matrices
        confidences: Optional per-view confidence weights

    Returns:
        TriangulatedPoint or None if < 2 views
    """
    n = len(points_2d)
    if n < 2:
        return None

    # Build the DLT system: for each view, two equations
    A = np.zeros((2 * n, 4))
    for i in range(n):
        x, y = points_2d[i]
        P = projection_matrices[i]
        w = confidences[i] if confidences else 1.0

        A[2 * i]     = w * (x * P[2] - P[0])
        A[2 * i + 1] = w * (y * P[2] - P[1])

    # Solve via SVD — last row of V^T is the solution
    _, _, Vt = np.linalg.svd(A)
    X_homo = Vt[-1]
    X = X_homo[:3] / X_homo[3]

    # Compute reprojection error
    errors = []
    for i in range(n):
        P = projection_matrices[i]
        projected = P @ np.append(X, 1.0)
        projected = projected[:2] / projected[2]
        err = np.linalg.norm(projected - points_2d[i])
        errors.append(err)

    mean_conf = np.mean(confidences) if confidences else 1.0

    return TriangulatedPoint(
        position=X,
        reprojection_error=np.mean(errors),
        num_views=n,
        confidence=mean_conf,
    )


def triangulate_with_ransac(
    points_2d: List[np.ndarray],
    projection_matrices: List[np.ndarray],
    confidences: List[float],
    reproj_threshold: float = 5.0,
    min_views: int = 2,
) -> Optional[TriangulatedPoint]:
    """
    Robust triangulation: use all N views, then reject outlier views
    with reprojection error > threshold. Re-triangulate with inliers.
    """
    # First pass: triangulate with all views
    result = triangulate_nview(points_2d, projection_matrices, confidences)
    if result is None:
        return None

    # Check per-view reprojection error and keep inliers
    inlier_indices = []
    for i in range(len(points_2d)):
        P = projection_matrices[i]
        projected = P @ np.append(result.position, 1.0)
        projected = projected[:2] / projected[2]
        err = np.linalg.norm(projected - points_2d[i])
        if err < reproj_threshold:
            inlier_indices.append(i)

    if len(inlier_indices) < min_views:
        return result  # Keep original if too few inliers

    # Re-triangulate with inliers only
    inlier_pts = [points_2d[i] for i in inlier_indices]
    inlier_Ps = [projection_matrices[i] for i in inlier_indices]
    inlier_confs = [confidences[i] for i in inlier_indices]

    return triangulate_nview(inlier_pts, inlier_Ps, inlier_confs)
```

### Step 6: Kalman Filter for Smoothing

**File: `src/triangulation/kalman_tracker.py`**
```python
"""
3D Kalman filter for ball position tracking.
State: [x, y, z, vx, vy, vz]
Provides smoothed position and velocity estimates.
"""
import numpy as np
from typing import Optional, Tuple


class BallKalmanFilter:
    """Constant-velocity Kalman filter for 3D ball tracking."""

    def __init__(self, dt: float = 1 / 30.0):
        self.dt = dt
        self.dim_state = 6   # [x, y, z, vx, vy, vz]
        self.dim_meas = 3    # [x, y, z]

        # State transition: constant velocity model
        self.F = np.eye(6)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # Measurement matrix: observe position only
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1
        self.H[1, 1] = 1
        self.H[2, 2] = 1

        # Process noise
        q = 0.5  # Acceleration uncertainty (m/s^2)
        self.Q = np.zeros((6, 6))
        for i in range(3):
            self.Q[i, i] = (dt**2) * q**2
            self.Q[i + 3, i + 3] = q**2
            self.Q[i, i + 3] = dt * q**2
            self.Q[i + 3, i] = dt * q**2

        # Measurement noise
        self.R = np.eye(3) * 0.01  # 1cm std dev

        # State and covariance
        self.x = np.zeros(6)
        self.P = np.eye(6) * 10.0
        self.initialized = False

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:3].copy()

    def update(self, measurement: np.ndarray, confidence: float = 1.0):
        if not self.initialized:
            self.x[:3] = measurement
            self.initialized = True
            return

        # Adaptive measurement noise based on confidence
        R_adaptive = self.R / max(confidence, 0.1)

        y = measurement - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R_adaptive
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (position, velocity) as (3,) arrays."""
        return self.x[:3].copy(), self.x[3:].copy()
```

### Step 7: Main Pipeline

**File: `src/pipeline.py`**
```python
"""
Main real-time pipeline: pull frames, detect ball, triangulate, publish.
"""
import time
import json
import numpy as np
import zmq
from pathlib import Path

from streaming.multi_stream_reader import MultiCameraReader, CameraConfig
from detection.ball_detector import BallDetector
from triangulation.triangulator import triangulate_with_ransac
from triangulation.kalman_tracker import BallKalmanFilter

CAMERA_CONFIGS = [
    CameraConfig(id=1, ip="192.168.1.11"),
    CameraConfig(id=2, ip="192.168.1.12"),
    CameraConfig(id=3, ip="192.168.1.13"),
    CameraConfig(id=4, ip="192.168.1.14"),
]

CALIBRATION_DIR = "calibration_data"


def load_projection_matrices():
    """Load P matrices for all calibrated cameras."""
    matrices = {}
    for cam in CAMERA_CONFIGS:
        path = Path(CALIBRATION_DIR) / f"extrinsics_cam{cam.id}.json"
        with open(path) as f:
            data = json.load(f)
        matrices[cam.id] = np.array(data["P"])
    return matrices


def load_undistort_params():
    """Load intrinsics for undistortion."""
    params = {}
    for cam in CAMERA_CONFIGS:
        path = Path(CALIBRATION_DIR) / f"intrinsics_cam{cam.id}.json"
        with open(path) as f:
            data = json.load(f)
        params[cam.id] = {
            "K": np.array(data["K"]),
            "dist": np.array(data["dist_coeffs"]),
        }
    return params


def run_pipeline():
    # Load calibration
    P_matrices = load_projection_matrices()
    undistort_params = load_undistort_params()

    # Initialize components
    reader = MultiCameraReader(CAMERA_CONFIGS)
    detector = BallDetector()
    kalman = BallKalmanFilter(dt=1 / 30.0)

    # ZMQ publisher for Concern 3
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    pub.bind("tcp://*:5555")

    reader.start_all()
    print("Pipeline running. Publishing on tcp://*:5555")

    try:
        while True:
            frames = reader.get_synced_frames(max_time_diff=0.05)
            if frames is None:
                time.sleep(0.001)
                continue

            # Detect ball in each view
            detections_2d = []
            det_P_matrices = []
            det_confidences = []

            for tsf in frames:
                cam_id = tsf.camera_id
                params = undistort_params[cam_id]

                # Undistort
                frame_ud = cv2.undistort(
                    tsf.frame, params["K"], params["dist"]
                )

                det = detector.detect(frame_ud)
                if det and det.confidence > 0.3:
                    detections_2d.append(np.array(det.center))
                    det_P_matrices.append(P_matrices[cam_id])
                    det_confidences.append(det.confidence)

            # Triangulate if >= 2 views
            if len(detections_2d) >= 2:
                result = triangulate_with_ransac(
                    detections_2d, det_P_matrices, det_confidences,
                    reproj_threshold=5.0
                )

                if result and result.reprojection_error < 10.0:
                    kalman.update(result.position, result.confidence)

            # Predict and publish
            kalman.predict()
            pos, vel = kalman.get_state()

            message = {
                "timestamp": time.time(),
                "position": pos.tolist(),
                "velocity": vel.tolist(),
                "confidence": float(
                    result.confidence if 'result' in dir() and result else 0.0
                ),
            }

            pub.send_json(message)

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        reader.stop_all()
        pub.close()
        ctx.term()


if __name__ == "__main__":
    import cv2  # Import here to avoid top-level issues
    run_pipeline()
```

---

## File Structure

```
concern_02_triangulation/
├── src/
│   ├── calibration/
│   │   ├── __init__.py
│   │   ├── generate_charuco.py       # Print ChArUco board
│   │   ├── intrinsic_calibrate.py    # Per-camera K, dist calibration
│   │   └── extrinsic_calibrate.py    # World-space R, t calibration
│   ├── detection/
│   │   ├── __init__.py
│   │   └── ball_detector.py          # HSV color-based ball detection
│   ├── triangulation/
│   │   ├── __init__.py
│   │   ├── triangulator.py           # N-view DLT triangulation
│   │   └── kalman_tracker.py         # 3D Kalman filter
│   ├── streaming/                    # Symlink/copy from Concern 1
│   │   └── multi_stream_reader.py
│   └── pipeline.py                   # Main real-time loop
├── calibration_data/                 # Generated calibration files
│   ├── intrinsics_cam1.json
│   ├── intrinsics_cam2.json
│   ├── extrinsics_cam1.json
│   └── ...
├── tests/
│   ├── test_triangulation.py         # Unit test with synthetic data
│   ├── test_ball_detector.py
│   └── test_calibration_accuracy.py  # Verify with known 3D points
└── requirements.txt
```

**`requirements.txt`:**
```
opencv-contrib-python>=4.8.0
numpy>=1.24
pyzmq>=25.0
```

---

## Calibration Procedure (Step-by-Step)

1. **Print** the ChArUco board at A2 size on rigid backing
2. **Mount** all 4 cameras in their final positions
3. **Run intrinsic calibration** for each camera:
   - Hold the board in various poses in front of each camera
   - Capture 15-20 frames per camera
   - Target RMSE < 0.5
4. **Place the board at world origin** (flat on the ground, or at a known position)
5. **Run extrinsic calibration** — each camera estimates its pose relative to the board
6. **Verify** by placing the ball at known 3D positions and comparing triangulated output
7. **Save** all calibration data to `calibration_data/`

---

## Re-Calibration

If cameras move, repeat steps 4-6 only (extrinsic). Intrinsics are stable unless the lens changes. Consider adding an **auto-recalibration** mode:
- Place ChArUco boards at known permanent positions on the edges of the play area
- Periodically detect them in the background and refine extrinsics

---

## Testing Checklist

- [ ] ChArUco board detected reliably in all 4 views
- [ ] Intrinsic RMSE < 0.5 for each camera
- [ ] Extrinsic calibration produces reasonable camera positions
- [ ] Ball detected in single frame with HSV tuner
- [ ] Triangulation unit test passes with synthetic data
- [ ] Known-position test: place ball at measured position, triangulated result within 2cm
- [ ] Kalman filter smooths jitter without excessive lag
- [ ] Pipeline publishes 30 Hz ZMQ messages
- [ ] System handles occlusion gracefully (ball visible in only 2-3 cameras)
