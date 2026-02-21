"""
Phase-Functioned Neural Network (PFNN) — Holden et al. 2017.

The phase variable (gait cycle) modulates network weights via
cubic Catmull-Rom interpolation between 4 phase-specific weight sets.

Input:  Trajectory features + previous pose
Output: Joint positions/rotations + root velocity for next frame
"""
import torch
import torch.nn as nn
import numpy as np


class PFNN(nn.Module):
    """
    Phase-Functioned Neural Network for locomotion synthesis.

    Architecture:
        Input (trajectory + prev_pose) → 512 → 512 → Output (next_pose + root_vel)
        All weights are interpolated from 4 control points based on phase.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 512,
                 num_phases: int = 4):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_phases = num_phases

        # 4 sets of weights for cubic interpolation
        # Layer 0: input → hidden
        self.W0 = nn.Parameter(torch.randn(num_phases, hidden_dim, input_dim) * 0.01)
        self.b0 = nn.Parameter(torch.zeros(num_phases, hidden_dim))

        # Layer 1: hidden → hidden
        self.W1 = nn.Parameter(torch.randn(num_phases, hidden_dim, hidden_dim) * 0.01)
        self.b1 = nn.Parameter(torch.zeros(num_phases, hidden_dim))

        # Layer 2: hidden → output
        self.W2 = nn.Parameter(torch.randn(num_phases, output_dim, hidden_dim) * 0.01)
        self.b2 = nn.Parameter(torch.zeros(num_phases, output_dim))

    def _cubic_interpolate(self, params, phase):
        """Catmull-Rom spline interpolation of weight matrices."""
        # phase in [0, 1) → index into 4 control points
        t = phase * self.num_phases
        k = int(t) % self.num_phases

        # 4 control point indices
        i0 = (k - 1) % self.num_phases
        i1 = k % self.num_phases
        i2 = (k + 1) % self.num_phases
        i3 = (k + 2) % self.num_phases

        mu = t - int(t)  # Fractional part
        mu2 = mu * mu
        mu3 = mu2 * mu

        # Catmull-Rom coefficients
        c0 = -0.5 * mu3 + mu2 - 0.5 * mu
        c1 = 1.5 * mu3 - 2.5 * mu2 + 1.0
        c2 = -1.5 * mu3 + 2.0 * mu2 + 0.5 * mu
        c3 = 0.5 * mu3 - 0.5 * mu2

        return c0 * params[i0] + c1 * params[i1] + c2 * params[i2] + c3 * params[i3]

    def forward(self, x, phase):
        """
        Args:
            x: (batch, input_dim) input features
            phase: (batch,) phase values in [0, 1)
        """
        # For simplicity, use first element's phase (batch=1 at runtime)
        p = phase[0].item()

        W0 = self._cubic_interpolate(self.W0, p)
        b0 = self._cubic_interpolate(self.b0, p)
        W1 = self._cubic_interpolate(self.W1, p)
        b1 = self._cubic_interpolate(self.b1, p)
        W2 = self._cubic_interpolate(self.W2, p)
        b2 = self._cubic_interpolate(self.b2, p)

        h = torch.relu(x @ W0.T + b0)
        h = torch.relu(h @ W1.T + b1)
        y = h @ W2.T + b2

        return y
