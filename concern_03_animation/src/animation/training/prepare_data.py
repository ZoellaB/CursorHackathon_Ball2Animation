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
    return []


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

    if not all_X or not all_Y:
        print("No training pairs extracted. Add BVH files and implement extract_training_pairs.")
        return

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
