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

try:
    from .generate_charuco import create_board
except ImportError:
    from generate_charuco import create_board

CALIBRATION_DIR = "calibration_data"


def load_intrinsics(camera_id: int, calibration_dir: str = None):
    cal_dir = calibration_dir or CALIBRATION_DIR
    path = Path(cal_dir) / f"intrinsics_cam{camera_id}.json"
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
        obj_points, img_points, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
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


def save_extrinsics(camera_id, R, t, P, calibration_dir: str = None):
    cal_dir = calibration_dir or CALIBRATION_DIR
    Path(cal_dir).mkdir(parents=True, exist_ok=True)
    data = {
        "camera_id": camera_id,
        "R": R.tolist(),
        "t": t.tolist(),
        "P": P.tolist(),
    }
    path = Path(cal_dir) / f"extrinsics_cam{camera_id}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved extrinsics for camera {camera_id}")


def calibrate_all_cameras(camera_ips: dict, calibration_dir: str = None):
    """
    camera_ips: {1: "192.168.1.11", 2: "192.168.1.12", ...}
    Place the ChArUco board at world origin, visible to all cameras.
    """
    cal_dir = calibration_dir or CALIBRATION_DIR
    for cam_id, ip in camera_ips.items():
        print(f"\n--- Calibrating Camera {cam_id} ({ip}) ---")
        K, dist = load_intrinsics(cam_id, cal_dir)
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
        save_extrinsics(cam_id, best_R, best_t, P, cal_dir)
        print(f"  ✓ Camera {cam_id} calibrated")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Calibrate all cameras")
    parser.add_argument(
        "--calibration-dir",
        type=str,
        default="calibration_data",
        help="calibration data directory",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="192.168.1.11,192.168.1.12,192.168.1.13,192.168.1.14",
        help="Comma-separated camera IPs",
    )
    args = parser.parse_args()

    if args.all:
        ips = [ip.strip() for ip in args.cameras.split(",")]
        camera_ips = {i + 1: ip for i, ip in enumerate(ips)}
        calibrate_all_cameras(camera_ips, args.calibration_dir)
