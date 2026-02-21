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
    position: np.ndarray  # (3,) world coordinates [x, y, z]
    reprojection_error: float  # Mean reprojection error in pixels
    num_views: int  # How many cameras contributed
    confidence: float  # Combined detection confidence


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

        A[2 * i] = w * (x * P[2] - P[0])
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
