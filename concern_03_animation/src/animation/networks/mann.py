"""
Mode-Adaptive Neural Network (MANN) — Zhang & Starke et al. 2018.

A gating network dynamically blends multiple expert weight sets
based on the current motion context. More flexible than PFNN as
it doesn't require an explicit phase variable.

Input:  Trajectory features + previous pose
Output: Joint rotations + root velocity + contacts
"""
import torch
import torch.nn as nn


class GatingNetwork(nn.Module):
    """Learns to blend expert weights based on input features."""

    def __init__(self, input_dim: int, num_experts: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.net(x)


class ExpertLayer(nn.Module):
    """A single layer with N expert weight sets, blended by gating."""

    def __init__(self, num_experts: int, in_features: int, out_features: int):
        super().__init__()
        self.num_experts = num_experts
        self.in_features = in_features
        self.out_features = out_features
        # W: (num_experts, out_features, in_features) for y = x @ W^T
        self.W = nn.Parameter(torch.randn(num_experts, out_features, in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(num_experts, out_features))

    def forward(self, x, weights):
        """
        x: (batch, in_features)
        weights: (batch, num_experts) — blending weights from gating network
        """
        # Blend expert parameters: weights (B,E), W (E,O,I), b (E,O)
        W_blend = torch.einsum('be,eoi->boi', weights, self.W)
        b_blend = torch.einsum('be,eo->bo', weights, self.b)

        # Apply blended layer: output = x @ W^T + b
        # W_blend (B,O,I) -> for each batch: y = x @ W_blend.T
        # Use einsum for correct batch handling: (B,O,I) with x (B,I) -> (B,O)
        return torch.einsum('boi,bi->bo', W_blend, x) + b_blend


class MANN(nn.Module):
    """
    Mode-Adaptive Neural Network.

    Uses a gating network to blend 8 expert networks based on
    the current motion mode (idle, walk, run, reach, etc.)
    """

    def __init__(self, input_dim: int, output_dim: int,
                 hidden_dim: int = 512, num_experts: int = 8):
        super().__init__()

        self.gating = GatingNetwork(input_dim, num_experts)

        self.layer0 = ExpertLayer(num_experts, input_dim, hidden_dim)
        self.layer1 = ExpertLayer(num_experts, hidden_dim, hidden_dim)
        self.layer2 = ExpertLayer(num_experts, hidden_dim, output_dim)

        self.elu = nn.ELU()

    def forward(self, x):
        """
        x: (batch, input_dim)
        Returns: (batch, output_dim)
        """
        # Compute expert blending weights
        w = self.gating(x)

        # Forward through blended expert layers
        h = self.elu(self.layer0(x, w))
        h = self.elu(self.layer1(h, w))
        y = self.layer2(h, w)

        return y
