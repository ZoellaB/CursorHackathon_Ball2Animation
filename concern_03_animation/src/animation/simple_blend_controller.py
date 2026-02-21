"""
Simplified animation controller that blends pre-made animation clips
based on ball trajectory speed and direction. No neural network needed.

Uses: idle, walk, run, reach animations (e.g., from Mixamo)
Blends between them based on speed thresholds.
"""
import numpy as np
from enum import Enum


class MotionState(Enum):
    IDLE = "idle"
    WALK = "walk"
    RUN = "run"
    REACH = "reach"


class SimpleBlendController:
    """
    Maps ball trajectory to animation blend weights.
    Output can drive a Unity Animator blend tree.
    """

    WALK_SPEED = 0.5    # m/s
    RUN_SPEED = 2.0     # m/s
    REACH_DIST = 0.5    # m — when character is close to ball

    def __init__(self):
        self.state = MotionState.IDLE
        self.blend_weights = {"idle": 1.0, "walk": 0.0, "run": 0.0, "reach": 0.0}

    def update(self, char_speed: float, dist_to_ball: float,
               ball_speed: float) -> dict:
        """
        Returns blend weights for animation states.

        Args:
            char_speed: Current character movement speed (m/s)
            dist_to_ball: Distance from character to ball (m)
            ball_speed: Ball speed (m/s)

        Returns:
            Dict of animation clip → blend weight (sums to ~1.0)
        """
        # Determine dominant state
        if dist_to_ball < self.REACH_DIST and ball_speed < 0.3:
            self.state = MotionState.REACH
        elif char_speed > self.RUN_SPEED:
            self.state = MotionState.RUN
        elif char_speed > self.WALK_SPEED:
            self.state = MotionState.WALK
        else:
            self.state = MotionState.IDLE

        # Smooth blend weights
        target = {s.value: 0.0 for s in MotionState}
        target[self.state.value] = 1.0

        blend_speed = 5.0  # Transition speed
        dt = 1 / 30.0
        for key in self.blend_weights:
            diff = target[key] - self.blend_weights[key]
            self.blend_weights[key] += diff * min(blend_speed * dt, 1.0)

        return self.blend_weights.copy()
