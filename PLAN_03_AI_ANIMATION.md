# Plan 03 — AI-Driven Character Animation from Ball Trajectory

## Goal
Take the real-time 3D ball position stream from Concern 2 and drive a character animation that realistically moves in response — using neural motion synthesis techniques inspired by AI4Animation (Starke et al., University of Edinburgh / SIGGRAPH 2017-2024).

---

## Relevant AI4Animation Research

| Paper | Key Technique | Our Use |
|-------|---------------|---------|
| **SIGGRAPH 2017** — Phase-Functioned Neural Networks (PFNN) | Phase variable modulates network weights for locomotion | Base locomotion controller |
| **SIGGRAPH 2018** — Mode-Adaptive Neural Networks (MANN) | Gating network blends expert weights by motion mode | Transition between idle/walk/run/reach |
| **SIGGRAPH 2020** — Local Motion Phases | Per-bone phase for asynchronous body part motion | Ball interaction (arms vs. legs) |
| **SIGGRAPH 2024** — Codebook Matching | Three-point tracking → full body via learned codebook | Sparse input (ball position) → full body |

**GitHub:** https://github.com/sebastianstarke/AI4Animation (Unity3D / PyTorch)

---

## Architecture

```
ZMQ SUB (from Concern 2)
         │
         ▼
┌────────────────────────────────────────────────────────┐
│              PYTHON MOTION SERVER                       │
│                                                         │
│  ┌──────────────────┐                                   │
│  │ Trajectory Buffer│  Ring buffer of last ~60 frames   │
│  │ + Preprocessor   │  Computes: direction, speed,      │
│  │                  │  phase, curvature                  │
│  └────────┬─────────┘                                   │
│           ▼                                             │
│  ┌──────────────────┐                                   │
│  │ Motion Network   │  PFNN / MANN / Custom MLP         │
│  │ (PyTorch)        │  Input: trajectory features        │
│  │                  │  Output: joint rotations + root    │
│  └────────┬─────────┘                                   │
│           ▼                                             │
│  ┌──────────────────┐                                   │
│  │ Pose Publisher   │  Sends skeleton pose via TCP/WS   │
│  └────────┬─────────┘                                   │
└───────────┼────────────────────────────────────────────┘
            ▼
┌────────────────────────────────────────────────────────┐
│              UNITY / GODOT RUNTIME                      │
│                                                         │
│  ┌──────────────────┐    ┌─────────────────────────┐   │
│  │ Pose Receiver    │───▶│ Character Controller    │   │
│  │ (TCP Client)     │    │ Apply joint rotations   │   │
│  └──────────────────┘    │ IK corrections          │   │
│                          └─────────────────────────┘   │
└────────────────────────────────────────────────────────┘
```

---

## Implementation Steps

### Step 1: Trajectory Preprocessor

Converts raw ball (x,y,z) + velocity into features the motion network expects.

**File: `src/animation/trajectory.py`**
```python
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
```

### Step 2: Motion Network (PyTorch)

Two options depending on available motion capture data:

#### Option A: Phase-Functioned Neural Network (PFNN) — Simpler

**File: `src/animation/networks/pfnn.py`**
```python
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
```

#### Option B: Mode-Adaptive Neural Network (MANN) — More Flexible

**File: `src/animation/networks/mann.py`**
```python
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
        self.W = nn.Parameter(torch.randn(num_experts, out_features, in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(num_experts, out_features))

    def forward(self, x, weights):
        """
        x: (batch, in_features)
        weights: (batch, num_experts) — blending weights from gating network
        """
        # Blend expert parameters
        # W_blend: (batch, out, in)
        W_blend = torch.einsum('be,eoi->boi', weights, self.W)
        b_blend = torch.einsum('be,eo->bo', weights, self.b)

        # Apply blended layer
        return torch.bmm(W_blend, x.unsqueeze(-1)).squeeze(-1) + b_blend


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
```

### Step 3: Skeleton & Pose Representation

**File: `src/animation/skeleton.py`**
```python
"""
Skeleton definition and pose representation.
Compatible with standard humanoid rigs (Mixamo / Unity Humanoid).
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict


# Standard humanoid joint names (22 joints)
JOINT_NAMES = [
    "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
]

JOINT_PARENTS = [
    -1, 0, 1, 2, 3, 4,        # Spine chain
    3, 6, 7, 8,                 # Left arm
    3, 10, 11, 12,              # Right arm
    0, 14, 15, 16,              # Left leg
    0, 18, 19, 20,              # Right leg
]

NUM_JOINTS = len(JOINT_NAMES)


@dataclass
class Pose:
    """A single frame of character animation."""
    root_position: np.ndarray       # (3,) world position
    root_rotation: np.ndarray       # (4,) quaternion [w, x, y, z]
    joint_rotations: np.ndarray     # (NUM_JOINTS, 4) local quaternions
    root_velocity: np.ndarray       # (3,) world velocity
    foot_contacts: np.ndarray       # (2,) left/right foot contact [0, 1]

    def to_dict(self) -> dict:
        """Serialize for network transmission."""
        return {
            "root_position": self.root_position.tolist(),
            "root_rotation": self.root_rotation.tolist(),
            "joint_rotations": self.joint_rotations.tolist(),
            "root_velocity": self.root_velocity.tolist(),
            "foot_contacts": self.foot_contacts.tolist(),
        }

    @staticmethod
    def from_network_output(output: np.ndarray, prev_pose: 'Pose') -> 'Pose':
        """
        Decode network output into a Pose.

        Network output layout (example, ~200 dims):
            [0:3]     root velocity (x, y, z)
            [3:7]     root rotation delta (quaternion)
            [7:95]    joint rotations (22 joints × 4 quat components)
            [95:97]   foot contacts (left, right)
        """
        idx = 0

        root_vel = output[idx:idx+3]; idx += 3
        root_rot_delta = output[idx:idx+4]; idx += 4
        joint_rots = output[idx:idx+NUM_JOINTS*4].reshape(NUM_JOINTS, 4); idx += NUM_JOINTS*4
        foot_contacts = output[idx:idx+2]; idx += 2

        # Integrate root position
        new_root_pos = prev_pose.root_position + root_vel * (1/30.0)

        # Normalize quaternions
        root_rot_delta /= np.linalg.norm(root_rot_delta) + 1e-8
        for j in range(NUM_JOINTS):
            joint_rots[j] /= np.linalg.norm(joint_rots[j]) + 1e-8

        return Pose(
            root_position=new_root_pos,
            root_rotation=root_rot_delta,
            joint_rotations=joint_rots,
            root_velocity=root_vel,
            foot_contacts=foot_contacts,
        )
```

### Step 4: Motion Server (connects everything)

**File: `src/animation/motion_server.py`**
```python
"""
Real-time motion synthesis server.
- Subscribes to ball position from Concern 2 (ZMQ)
- Runs trajectory preprocessing
- Feeds through motion network
- Publishes skeleton poses for the game engine
"""
import time
import json
import zmq
import torch
import numpy as np

from trajectory import TrajectoryProcessor, TrajectoryFeatures
from skeleton import Pose, NUM_JOINTS
from networks.mann import MANN  # or PFNN

# Network dimensions
# Input: trajectory (future_pos 6×2 + future_dir 6×2 + speed 1 + phase 1 + target_dir 2)
#       + previous pose (joint_rots 22×4 + root_vel 3 + foot_contacts 2)
INPUT_DIM = 6*2 + 6*2 + 1 + 1 + 2 + NUM_JOINTS*4 + 3 + 2  # = 123
OUTPUT_DIM = 3 + 4 + NUM_JOINTS*4 + 2  # root_vel + root_rot + joints + contacts = 97


def features_to_tensor(features: TrajectoryFeatures, prev_pose: Pose) -> torch.Tensor:
    """Flatten trajectory features and previous pose into network input."""
    parts = [
        features.future_positions.flatten(),    # 12
        features.future_directions.flatten(),   # 12
        np.array([features.speed]),             # 1
        np.array([features.phase]),             # 1
        features.target_direction,              # 2
        prev_pose.joint_rotations.flatten(),    # 88
        prev_pose.root_velocity,                # 3
        prev_pose.foot_contacts,                # 2
    ]
    vec = np.concatenate(parts)
    return torch.FloatTensor(vec).unsqueeze(0)


def run_motion_server(
    model_path: str = "weights/mann_locomotion.pt",
    ball_sub_addr: str = "tcp://localhost:5555",
    pose_pub_addr: str = "tcp://*:5556",
):
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MANN(INPUT_DIM, OUTPUT_DIM).to(device)

    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ZMQ sockets
    ctx = zmq.Context()
    ball_sub = ctx.socket(zmq.SUB)
    ball_sub.connect(ball_sub_addr)
    ball_sub.setsockopt_string(zmq.SUBSCRIBE, "")

    pose_pub = ctx.socket(zmq.PUB)
    pose_pub.bind(pose_pub_addr)

    # Initialize
    trajectory = TrajectoryProcessor()
    prev_pose = Pose(
        root_position=np.zeros(3),
        root_rotation=np.array([1, 0, 0, 0], dtype=float),
        joint_rotations=np.tile([1, 0, 0, 0], (NUM_JOINTS, 1)).astype(float),
        root_velocity=np.zeros(3),
        foot_contacts=np.array([1, 1], dtype=float),
    )

    print(f"Motion server running. Subscribing to {ball_sub_addr}")
    print(f"Publishing poses on {pose_pub_addr}")

    try:
        while True:
            # Receive ball position
            try:
                msg = ball_sub.recv_json(flags=zmq.NOBLOCK)
            except zmq.Again:
                time.sleep(0.001)
                continue

            ball_pos = np.array(msg["position"])
            ball_vel = np.array(msg["velocity"])

            # Preprocess trajectory
            features = trajectory.update(ball_pos, ball_vel)

            # Build input tensor
            x = features_to_tensor(features, prev_pose).to(device)

            # Inference
            with torch.no_grad():
                y = model(x)

            output = y.cpu().numpy().squeeze()

            # Decode pose
            pose = Pose.from_network_output(output, prev_pose)
            prev_pose = pose

            # Publish pose
            pose_msg = {
                "timestamp": msg["timestamp"],
                "pose": pose.to_dict(),
            }
            pose_pub.send_json(pose_msg)

    except KeyboardInterrupt:
        print("\nShutting down motion server...")
    finally:
        ball_sub.close()
        pose_pub.close()
        ctx.term()


if __name__ == "__main__":
    run_motion_server()
```

### Step 5: Unity Runtime Receiver

**File: `unity/Assets/Scripts/PoseReceiver.cs`**
```csharp
using System;
using System.Collections.Generic;
using UnityEngine;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json.Linq;

/// <summary>
/// Receives skeleton poses from the Python motion server via ZMQ
/// and applies them to a Unity Humanoid character.
/// </summary>
public class PoseReceiver : MonoBehaviour
{
    [Header("Network")]
    public string serverAddress = "tcp://localhost:5556";

    [Header("Character")]
    public Animator animator;
    public Transform rootBone;

    // Joint mapping: network index → Unity HumanBodyBones
    private static readonly HumanBodyBones[] BoneMap = new HumanBodyBones[]
    {
        HumanBodyBones.Hips,
        HumanBodyBones.Spine,
        HumanBodyBones.Chest,
        HumanBodyBones.UpperChest,
        HumanBodyBones.Neck,
        HumanBodyBones.Head,
        HumanBodyBones.LeftShoulder,
        HumanBodyBones.LeftUpperArm,
        HumanBodyBones.LeftLowerArm,
        HumanBodyBones.LeftHand,
        HumanBodyBones.RightShoulder,
        HumanBodyBones.RightUpperArm,
        HumanBodyBones.RightLowerArm,
        HumanBodyBones.RightHand,
        HumanBodyBones.LeftUpperLeg,
        HumanBodyBones.LeftLowerLeg,
        HumanBodyBones.LeftFoot,
        HumanBodyBones.LeftToes,
        HumanBodyBones.RightUpperLeg,
        HumanBodyBones.RightLowerLeg,
        HumanBodyBones.RightFoot,
        HumanBodyBones.RightToes,
    };

    private SubscriberSocket _subscriber;
    private bool _running;
    private PoseData _latestPose;
    private readonly object _poseLock = new object();

    [Serializable]
    private class PoseData
    {
        public float[] rootPosition;
        public float[] rootRotation;
        public float[][] jointRotations;
        public float[] rootVelocity;
        public float[] footContacts;
    }

    void Start()
    {
        AsyncIO.ForceDotNet.Force();
        _subscriber = new SubscriberSocket();
        _subscriber.Connect(serverAddress);
        _subscriber.SubscribeToAnyTopic();
        _running = true;

        // Run receiver on background thread
        System.Threading.Thread t = new System.Threading.Thread(ReceiveLoop);
        t.IsBackground = true;
        t.Start();
    }

    void ReceiveLoop()
    {
        while (_running)
        {
            try
            {
                string msg = _subscriber.ReceiveFrameString();
                JObject json = JObject.Parse(msg);
                JObject pose = (JObject)json["pose"];

                PoseData pd = new PoseData
                {
                    rootPosition = pose["root_position"].ToObject<float[]>(),
                    rootRotation = pose["root_rotation"].ToObject<float[]>(),
                    jointRotations = pose["joint_rotations"].ToObject<float[][]>(),
                    footContacts = pose["foot_contacts"].ToObject<float[]>(),
                };

                lock (_poseLock) { _latestPose = pd; }
            }
            catch (Exception) { }
        }
    }

    void LateUpdate()
    {
        PoseData pose;
        lock (_poseLock)
        {
            pose = _latestPose;
            if (pose == null) return;
        }

        // Apply root position
        rootBone.position = Vector3.Lerp(
            rootBone.position,
            new Vector3(pose.rootPosition[0], pose.rootPosition[1], pose.rootPosition[2]),
            Time.deltaTime * 15f
        );

        // Apply root rotation
        rootBone.rotation = Quaternion.Slerp(
            rootBone.rotation,
            new Quaternion(
                pose.rootRotation[1], pose.rootRotation[2],
                pose.rootRotation[3], pose.rootRotation[0]  // w,x,y,z → x,y,z,w
            ),
            Time.deltaTime * 10f
        );

        // Apply joint rotations
        for (int i = 0; i < BoneMap.Length && i < pose.jointRotations.Length; i++)
        {
            Transform bone = animator.GetBoneTransform(BoneMap[i]);
            if (bone == null) continue;

            float[] q = pose.jointRotations[i];
            Quaternion rot = new Quaternion(q[1], q[2], q[3], q[0]);
            bone.localRotation = Quaternion.Slerp(bone.localRotation, rot, Time.deltaTime * 15f);
        }
    }

    void OnDestroy()
    {
        _running = false;
        _subscriber?.Close();
        NetMQConfig.Cleanup();
    }
}
```

### Step 6: Training Data Pipeline (if training from scratch)

**File: `src/animation/training/prepare_data.py`**
```python
"""
Prepare training data for the motion network.

Options:
  A) Use AI4Animation's existing mocap data (BVH/FBX format)
  B) Use CMU Motion Capture Database (free, BVH format)
  C) Use Mixamo animations (free with Adobe account)

This script converts BVH motion capture files into the
trajectory → pose pairs needed for supervised training.
"""
import numpy as np
from pathlib import Path

# BVH parsing (use the `bvh` pip package or custom parser)
# pip install bvh


def extract_training_pairs(bvh_path: str, output_dir: str):
    """
    For each frame in a BVH motion clip:
    1. Extract the root trajectory (past + future)
    2. Extract all joint rotations
    3. Compute phase from foot contacts
    4. Save as (input_features, output_pose) pair
    """
    # TODO: Implementation depends on chosen motion data format
    # See AI4Animation's data processing pipeline in Unity for reference
    #
    # Key steps:
    # - Parse BVH → joint positions & rotations per frame
    # - Compute root velocity (position delta / dt)
    # - Compute foot contacts (foot velocity < threshold)
    # - Build sliding window of trajectory features
    # - Pair with next-frame pose as supervision target
    pass


def create_dataset(motion_dir: str, output_path: str):
    """
    Process all motion clips and create training dataset.

    Saved as NPZ:
      X: (N, input_dim) trajectory + prev_pose features
      Y: (N, output_dim) next_pose targets
    """
    all_X = []
    all_Y = []

    for bvh_file in Path(motion_dir).glob("*.bvh"):
        pairs = extract_training_pairs(str(bvh_file), "")
        if pairs:
            all_X.extend([p[0] for p in pairs])
            all_Y.extend([p[1] for p in pairs])

    X = np.array(all_X, dtype=np.float32)
    Y = np.array(all_Y, dtype=np.float32)

    # Normalize
    X_mean, X_std = X.mean(axis=0), X.std(axis=0) + 1e-8
    Y_mean, Y_std = Y.mean(axis=0), Y.std(axis=0) + 1e-8

    np.savez(
        output_path,
        X=(X - X_mean) / X_std,
        Y=(Y - Y_mean) / Y_std,
        X_mean=X_mean, X_std=X_std,
        Y_mean=Y_mean, Y_std=Y_std,
    )
    print(f"Saved {len(X)} training pairs to {output_path}")
```

---

## Simpler Alternative: Pre-Baked Animation Blending

If training a neural network from scratch is too complex for the initial version, use a **state-machine + animation blending** approach:

**File: `src/animation/simple_blend_controller.py`**
```python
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
```

---

## File Structure

```
concern_03_animation/
├── src/
│   └── animation/
│       ├── __init__.py
│       ├── trajectory.py              # Ball → trajectory features
│       ├── skeleton.py                # Joint definitions, pose format
│       ├── motion_server.py           # Main ZMQ-based motion server
│       ├── simple_blend_controller.py # Fallback: animation blending
│       ├── networks/
│       │   ├── __init__.py
│       │   ├── pfnn.py                # Phase-Functioned Neural Network
│       │   └── mann.py                # Mode-Adaptive Neural Network
│       └── training/
│           ├── __init__.py
│           ├── prepare_data.py        # BVH → training pairs
│           ├── train.py               # Training loop
│           └── evaluate.py            # Visualization & metrics
├── unity/
│   └── Assets/
│       └── Scripts/
│           ├── PoseReceiver.cs        # ZMQ subscriber
│           └── BallVisualizer.cs      # Debug: show tracked ball in scene
├── weights/                           # Pre-trained model weights
│   ├── mann_locomotion.pt
│   └── normalization_stats.npz
├── motion_data/                       # Raw BVH / FBX motion clips
│   └── README.md                      # Where to download mocap data
└── requirements.txt
```

**`requirements.txt`:**
```
torch>=2.0
numpy>=1.24
pyzmq>=25.0
scipy
```

---

## Recommended Approach (Phased)

1. **Phase A — Simple Blend Controller** (days)
   - Use `SimpleBlendController` with Mixamo animations
   - Unity Animator blend tree driven by speed/direction parameters
   - Get end-to-end pipeline working first

2. **Phase B — PFNN Locomotion** (weeks)
   - Train PFNN on CMU mocap walking/running data
   - Replace blend controller with neural output
   - Character follows ball with natural gait variation

3. **Phase C — MANN with Interactions** (months)
   - Train MANN with multiple motion modes
   - Add reaching, catching, kicking interactions
   - Local motion phases for upper/lower body separation

---

## Data Sources for Training

| Source | License | Format | Content |
|--------|---------|--------|---------|
| [CMU MoCap](http://mocap.cs.cmu.edu/) | Free / research | BVH | Walk, run, sports, etc. |
| [Mixamo](https://www.mixamo.com/) | Free (Adobe account) | FBX | Rigged characters + animations |
| [AI4Animation MoCap](https://github.com/sebastianstarke/AI4Animation) | Research | BVH | Paper-specific data |
| [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | CC-BY-NC | BVH | High-quality locomotion |

---

## Testing Checklist

- [ ] TrajectoryProcessor produces stable features from synthetic ball path
- [ ] MANN forward pass works with correct dimensions (no crashes)
- [ ] Pose serialization/deserialization round-trips correctly
- [ ] SimpleBlendController outputs correct weights for speed thresholds
- [ ] Motion server receives ball data and publishes poses
- [ ] Unity PoseReceiver connects and applies rotations to character
- [ ] Character visually follows a scripted ball path
- [ ] End-to-end: real ball → cameras → triangulation → animation (real time)
- [ ] Latency from ball movement to character response < 100ms
