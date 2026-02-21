#!/usr/bin/env python3
"""
Entry point for the motion server.
Run from concern_03_animation directory:
  python run_motion_server.py

Or with module:
  python -m run_motion_server
"""
import sys
from pathlib import Path

# Add src to path so we can import animation package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from animation.motion_server import run_motion_server

if __name__ == "__main__":
    base_dir = Path(__file__).parent
    weights_path = base_dir / "weights" / "mann_locomotion.pt"
    run_motion_server(model_path=str(weights_path))
