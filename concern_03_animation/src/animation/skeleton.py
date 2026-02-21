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

        Network output layout:
            [0:3]     root velocity (x, y, z)
            [3:7]     root rotation delta (quaternion)
            [7:95]    joint rotations (22 joints × 4 quat components)
            [95:97]   foot contacts (left, right)
        """
        idx = 0

        root_vel = output[idx:idx+3].astype(np.float64); idx += 3
        root_rot_delta = output[idx:idx+4].astype(np.float64); idx += 4
        joint_rots = output[idx:idx+NUM_JOINTS*4].reshape(NUM_JOINTS, 4).astype(np.float64); idx += NUM_JOINTS*4
        foot_contacts = output[idx:idx+2].astype(np.float64); idx += 2

        # Integrate root position
        new_root_pos = prev_pose.root_position + root_vel * (1/30.0)

        # Normalize quaternions
        root_rot_norm = np.linalg.norm(root_rot_delta) + 1e-8
        root_rot_delta = root_rot_delta / root_rot_norm
        for j in range(NUM_JOINTS):
            joint_norm = np.linalg.norm(joint_rots[j]) + 1e-8
            joint_rots[j] = joint_rots[j] / joint_norm

        return Pose(
            root_position=new_root_pos,
            root_rotation=root_rot_delta,
            joint_rotations=joint_rots,
            root_velocity=root_vel,
            foot_contacts=foot_contacts,
        )
