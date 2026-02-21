"""Unit tests for multi-view triangulation."""
import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(src_dir))

import numpy as np
from triangulation.triangulator import triangulate_nview, triangulate_with_ransac


def test_triangulate_nview_two_cameras():
    """Test basic triangulation with 2 cameras and known 3D point."""
    # Synthetic setup: two cameras looking at point (1, 2, 3)
    X = np.array([1.0, 2.0, 3.0])

    # Camera 1 at origin, looking along Z
    P1 = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=float,
    )

    # Camera 2 at (5, 0, 0), looking toward -X
    P2 = np.array(
        [
            [-1, 0, 0, 5],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=float,
    )

    # Project 3D point to 2D
    X_homo = np.append(X, 1.0)
    p1 = (P1 @ X_homo)[:2] / (P1 @ X_homo)[2]
    p2 = (P2 @ X_homo)[:2] / (P2 @ X_homo)[2]

    result = triangulate_nview(
        [p1, p2],
        [P1, P2],
        confidences=[1.0, 1.0],
    )

    assert result is not None
    np.testing.assert_allclose(result.position, X, rtol=1e-5, atol=1e-5)
    assert result.num_views == 2


def test_triangulate_nview_insufficient_views():
    """Test that < 2 views returns None."""
    P = np.eye(3, 4)
    p = np.array([100.0, 100.0])

    result = triangulate_nview([p], [P])
    assert result is None


def test_triangulate_with_ransac():
    """Test RANSAC triangulation with inlier/outlier handling."""
    X = np.array([0.5, 1.0, 2.0])
    P1 = np.eye(3, 4)
    P2 = np.array(
        [
            [1, 0, 0, -2],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ],
        dtype=float,
    )

    X_homo = np.append(X, 1.0)
    p1 = (P1 @ X_homo)[:2] / (P1 @ X_homo)[2]
    p2 = (P2 @ X_homo)[:2] / (P2 @ X_homo)[2]

    result = triangulate_with_ransac(
        [p1, p2],
        [P1, P2],
        confidences=[1.0, 1.0],
        reproj_threshold=10.0,
    )

    assert result is not None
    np.testing.assert_allclose(result.position, X, rtol=1e-4, atol=1e-4)
