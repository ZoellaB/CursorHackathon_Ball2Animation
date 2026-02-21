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
        self.dim_state = 6  # [x, y, z, vx, vy, vz]
        self.dim_meas = 3  # [x, y, z]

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
