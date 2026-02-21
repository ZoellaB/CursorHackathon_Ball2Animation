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

try:
    from .generate_charuco import create_board
except ImportError:
    from generate_charuco import create_board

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
                cv2.aruco.drawDetectedCornersCharuco(
                    frame, charuco_corners, charuco_ids
                )
                cv2.putText(
                    frame,
                    f"Captured: {len(all_corners)}/{num_frames}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("c") and marker_ids is not None:
            charuco_retval, charuco_corners, charuco_ids = (
                cv2.aruco.interpolateCornersCharuco(
                    marker_corners, marker_ids, gray, board
                )
            )
            if charuco_retval and charuco_retval >= 6:
                all_corners.append(charuco_corners)
                all_ids.append(charuco_ids)
                print(f"  Captured frame {len(all_corners)} ({charuco_retval} corners)")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return all_corners, all_ids, image_size


def calibrate_intrinsics(all_corners, all_ids, image_size):
    board, _ = create_board()
    retval, K, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners,
        all_ids,
        board,
        image_size,
        None,
        None,
        flags=cv2.CALIB_RATIONAL_MODEL,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
    )
    print(f"Intrinsic calibration RMSE: {retval:.4f}")
    return K, dist_coeffs, retval


def save_intrinsics(
    camera_id, K, dist_coeffs, rmse, image_size, output_dir="calibration_data"
):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-id", type=int, required=True)
    parser.add_argument("--ip", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="calibration_data")
    args = parser.parse_args()

    url = f"rtsp://{args.ip}:8554/cam"
    all_corners, all_ids, image_size = collect_calibration_frames(url)

    if len(all_corners) < MIN_FRAMES:
        print(f"Need at least {MIN_FRAMES} frames, got {len(all_corners)}")
        exit(1)

    K, dist_coeffs, rmse = calibrate_intrinsics(all_corners, all_ids, image_size)
    save_intrinsics(
        args.camera_id, K, dist_coeffs, rmse, image_size, args.output_dir
    )
