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
from pathlib import Path

from .trajectory import TrajectoryProcessor, TrajectoryFeatures
from .skeleton import Pose, NUM_JOINTS
from .networks.mann import MANN

# Network dimensions - must match features_to_tensor and Pose.from_network_output
# Input: trajectory (future_pos 6×2 + future_dir 6×2 + speed 1 + phase 1 + target_dir 2)
#       + previous pose (joint_rots 22×4 + root_vel 3 + foot_contacts 2)
# = 12 + 12 + 1 + 1 + 2 + 88 + 3 + 2 = 121
INPUT_DIM = 6*2 + 6*2 + 1 + 1 + 2 + NUM_JOINTS*4 + 3 + 2  # 121

# Output: root_vel 3 + root_rot 4 + joint_rots 22×4 + foot_contacts 2 = 97
OUTPUT_DIM = 3 + 4 + NUM_JOINTS*4 + 2  # 97


def features_to_tensor(features: TrajectoryFeatures, prev_pose: Pose) -> torch.Tensor:
    """Flatten trajectory features and previous pose into network input."""
    parts = [
        features.future_positions.flatten(),    # 12
        features.future_directions.flatten(),   # 12
        np.array([features.speed]),             # 1
        np.array([features.phase]),             # 1
        features.target_direction,             # 2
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

    weights_file = Path(model_path) if model_path else None
    if weights_file and weights_file.exists():
        model.load_state_dict(torch.load(weights_file, map_location=device))
        print(f"Loaded weights from {weights_file}")
    else:
        print("No trained weights found - using randomly initialized model for structure test")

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
            ball_vel = np.array(msg.get("velocity", [0.0, 0.0, 0.0]))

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
                "timestamp": msg.get("timestamp", time.time()),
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
