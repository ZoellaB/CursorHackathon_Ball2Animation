"""Unit tests for ball detection."""
import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(src_dir))

import numpy as np
import cv2
from detection.ball_detector import BallDetector, BallDetection


def test_ball_detector_detects_orange_circle():
    """Test that detector finds an orange circle in a synthetic image."""
    # Create 400x400 image with orange circle
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(frame, (200, 200), 50, (0, 128, 255), -1)  # BGR orange

    detector = BallDetector()
    result = detector.detect(frame)

    assert result is not None
    assert isinstance(result, BallDetection)
    # Center should be near (200, 200)
    np.testing.assert_allclose(
        result.center, (200, 200), rtol=0.1, atol=20
    )
    assert result.radius > 40
    assert 0 <= result.confidence <= 1.0


def test_ball_detector_returns_none_for_empty_frame():
    """Test that empty/dark frame returns None."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)

    detector = BallDetector()
    result = detector.detect(frame)

    assert result is None


def test_ball_detector_ignores_small_blobs():
    """Test that very small detections are filtered out."""
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.circle(frame, (100, 100), 3, (0, 128, 255), -1)  # Tiny circle

    detector = BallDetector(min_radius=10)
    result = detector.detect(frame)

    # May or may not detect - if detected, radius should be filtered
    if result:
        assert result.radius >= 10
