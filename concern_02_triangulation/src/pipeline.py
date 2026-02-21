"""
Main real-time pipeline: pull frames, detect ball, triangulate, publish.
Uses shared/config.yaml for camera IPs when available.
"""
import sys
from pathlib import Path

# Ensure src/ is in path for imports when run from project root
_src_dir = Path(__file__).resolve().parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

import cv2
import time
import json
import numpy as np
import zmq

from streaming.multi_stream_reader import MultiCameraReader, CameraConfig
from detection.ball_detector import BallDetector
from triangulation.triangulator import triangulate_with_ransac
from triangulation.kalman_tracker import BallKalmanFilter

# Default camera IPs; overridden by shared/config.yaml if present
_DEFAULT_CAMERAS = {
    1: "192.168.1.11",
    2: "192.168.1.12",
    3: "192.168.1.13",
    4: "192.168.1.14",
}

# Calibration data lives in concern_02_triangulation/calibration_data/
CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "calibration_data"


def _load_camera_configs():
    """Load camera configs from shared/config.yaml or use defaults."""
    config_path = (
        Path(__file__).resolve().parent.parent.parent / "shared" / "config.yaml"
    )
    if config_path.exists():
        try:
            import yaml
            with open(config_path) as f:
                cfg = yaml.safe_load(f)
            cameras = cfg.get("cameras", _DEFAULT_CAMERAS)
        except (ImportError, Exception):
            cameras = _DEFAULT_CAMERAS
    else:
        cameras = _DEFAULT_CAMERAS
    return [
        CameraConfig(id=cam_id, ip=ip)
        for cam_id, ip in sorted(cameras.items())
    ]


CAMERA_CONFIGS = _load_camera_configs()


def load_projection_matrices():
    """Load P matrices for all calibrated cameras."""
    matrices = {}
    for cam in CAMERA_CONFIGS:
        path = CALIBRATION_DIR / f"extrinsics_cam{cam.id}.json"
        with open(path) as f:
            data = json.load(f)
        matrices[cam.id] = np.array(data["P"])
    return matrices


def load_undistort_params():
    """Load intrinsics for undistortion."""
    params = {}
    for cam in CAMERA_CONFIGS:
        path = CALIBRATION_DIR / f"intrinsics_cam{cam.id}.json"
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

            # Triangulate if >= 2 views; track confidence for message
            confidence = 0.0
            if len(detections_2d) >= 2:
                result = triangulate_with_ransac(
                    detections_2d,
                    det_P_matrices,
                    det_confidences,
                    reproj_threshold=5.0,
                )

                if result and result.reprojection_error < 10.0:
                    kalman.update(result.position, result.confidence)
                    confidence = float(result.confidence)

            # Predict and publish
            kalman.predict()
            pos, vel = kalman.get_state()

            message = {
                "timestamp": time.time(),
                "position": pos.tolist(),
                "velocity": vel.tolist(),
                "confidence": confidence,
            }

            pub.send_json(message)

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        reader.stop_all()
        pub.close()
        ctx.term()


if __name__ == "__main__":
    run_pipeline()
