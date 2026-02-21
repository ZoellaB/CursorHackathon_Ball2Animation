"""
Trajectory preprocessing for the motion network.
Maintains a sliding window of ball positions and computes
trajectory features compatible with PFNN/MANN-style inputs.
"""
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class TrajectoryFeatures:
    """Features extracted from the ball trajectory for the motion network."""
    # Current state
    position: np.ndarray        # (3,) current ball position
    velocity: np.ndarray        # (3,) current ball velocity
    speed: float                # Scalar speed

    # Trajectory (future prediction / past context)
    future_positions: np.ndarray   # (T, 2) future XZ positions relative to current
    future_directions: np.ndarray  # (T, 2) future facing directions (XZ)

    # Phase (cyclical locomotion variable)
    phase: float                # 0.0 - 1.0, estimated gait phase

    # Character-relative
    target_direction: np.ndarray   # (2,) XZ direction character should face
    target_speed: float            # Desired movement speed


class TrajectoryProcessor:
    """
    Processes raw ball positions into trajectory features
    suitable for neural motion synthesis.

    The character follows the ball, so the ball trajectory
    defines the character's intended path.
    """

    def __init__(
        self,
        history_length: int = 60,      # ~2 seconds at 30Hz
        future_points: int = 6,         # Number of future trajectory samples
        future_spacing: int = 10,       # Frames between future samples
    ):
        self.history = deque(maxlen=history_length)
        self.future_points = future_points
        self.future_spacing = future_spacing

        # Phase estimation
        self._phase = 0.0
        self._phase_freq = 2.0  # Hz — steps per second at walk speed

        # Character state (updated each frame)
        self.char_position = np.zeros(3)
        self.char_facing = np.array([0.0, 0.0, 1.0])  # XZ facing direction

    def update(self, ball_position: np.ndarray, ball_velocity: np.ndarray,
               dt: float = 1/30.0) -> TrajectoryFeatures:
        """Process new ball observation and return trajectory features."""
        self.history.append({
            'pos': ball_position.copy(),
            'vel': ball_velocity.copy(),
            'time': len(self.history) * dt,
        })

        speed = np.linalg.norm(ball_velocity[:3])

        # Update character position (lerp toward ball with lag)
        follow_speed = min(speed * 1.2, 5.0)  # Slightly faster than ball
        to_ball = ball_position - self.char_position
        dist = np.linalg.norm(to_ball)
        if dist > 0.01:
            direction = to_ball / dist
            move = min(follow_speed * dt, dist)
            self.char_position += direction * move

        # Update facing direction (smooth turn)
        if speed > 0.1:
            target_facing = ball_velocity.copy()
            target_facing[1] = 0  # Project to XZ
            norm = np.linalg.norm(target_facing)
            if norm > 0.01:
                target_facing /= norm
                # Slerp-like smooth turn
                self.char_facing = self._smooth_direction(
                    self.char_facing, target_facing, dt * 5.0
                )

        # Phase estimation — increases with speed
        self._phase += self._phase_freq * (speed / 1.4) * dt  # 1.4 m/s = walk
        self._phase %= 1.0

        # Future trajectory prediction (linear extrapolation from velocity)
        future_positions = np.zeros((self.future_points, 2))
        future_directions = np.zeros((self.future_points, 2))
        for i in range(self.future_points):
            t = (i + 1) * self.future_spacing * dt
            future_pos = ball_position + ball_velocity * t
            # Relative to current character position, XZ only
            rel = future_pos - self.char_position
            future_positions[i] = [rel[0], rel[2]]
            if speed > 0.1:
                future_directions[i] = [self.char_facing[0], self.char_facing[2]]
            else:
                future_directions[i] = [self.char_facing[0], self.char_facing[2]]

        # Target for character
        target_dir_xz = np.array([self.char_facing[0], self.char_facing[2]])
        target_speed = min(speed, 5.0)

        return TrajectoryFeatures(
            position=ball_position,
            velocity=ball_velocity,
            speed=speed,
            future_positions=future_positions,
            future_directions=future_directions,
            phase=self._phase,
            target_direction=target_dir_xz,
            target_speed=target_speed,
        )

    def _smooth_direction(self, current, target, factor):
        blended = current + (target - current) * min(factor, 1.0)
        norm = np.linalg.norm(blended)
        return blended / norm if norm > 0.01 else current
