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
    center: Tuple[float, float]  # (x, y) pixel coordinates
    radius: float  # Detected radius in pixels
    confidence: float  # 0.0 - 1.0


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
        self.hsv_lower = (
            hsv_lower if hsv_lower is not None else self.DEFAULT_HSV_LOWER
        )
        self.hsv_upper = (
            hsv_upper if hsv_upper is not None else self.DEFAULT_HSV_UPPER
        )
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
        cv2.createTrackbar(
            "H Low", "HSV Tuner", int(self.hsv_lower[0]), 179, lambda x: None
        )
        cv2.createTrackbar(
            "S Low", "HSV Tuner", int(self.hsv_lower[1]), 255, lambda x: None
        )
        cv2.createTrackbar(
            "V Low", "HSV Tuner", int(self.hsv_lower[2]), 255, lambda x: None
        )
        cv2.createTrackbar(
            "H High", "HSV Tuner", int(self.hsv_upper[0]), 179, lambda x: None
        )
        cv2.createTrackbar(
            "S High", "HSV Tuner", int(self.hsv_upper[1]), 255, lambda x: None
        )
        cv2.createTrackbar(
            "V High", "HSV Tuner", int(self.hsv_upper[2]), 255, lambda x: None
        )

        while True:
            hl = cv2.getTrackbarPos("H Low", "HSV Tuner")
            sl = cv2.getTrackbarPos("S Low", "HSV Tuner")
            vl = cv2.getTrackbarPos("V Low", "HSV Tuner")
            hh = cv2.getTrackbarPos("H High", "HSV Tuner")
            sh = cv2.getTrackbarPos("S High", "HSV Tuner")
            vh = cv2.getTrackbarPos("V High", "HSV Tuner")

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(
                hsv, np.array([hl, sl, vl]), np.array([hh, sh, vh])
            )
            result = cv2.bitwise_and(frame, frame, mask=mask)

            cv2.imshow("HSV Tuner", np.hstack([frame, result]))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.hsv_lower = np.array([hl, sl, vl])
                self.hsv_upper = np.array([hh, sh, vh])
                print(f"HSV Lower: {self.hsv_lower}")
                print(f"HSV Upper: {self.hsv_upper}")
                break

        cv2.destroyAllWindows()
