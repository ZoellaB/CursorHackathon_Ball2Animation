# Motion Data Sources

This directory is for raw motion capture data used to train the neural motion synthesis models.

## Recommended Data Sources

| Source | License | Format | Content |
|--------|---------|--------|---------|
| [CMU MoCap](http://mocap.cs.cmu.edu/) | Free / research | BVH | Walk, run, sports, etc. |
| [Mixamo](https://www.mixamo.com/) | Free (Adobe account) | FBX | Rigged characters + animations |
| [AI4Animation MoCap](https://github.com/sebastianstarke/AI4Animation) | Research | BVH | Paper-specific data |
| [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | CC-BY-NC | BVH | High-quality locomotion |

## Usage

1. Download BVH or FBX motion clips
2. Place them in this directory (or a subdirectory)
3. Run `prepare_data.py` to extract trajectory → pose training pairs
4. Train the MANN/PFNN model

## Skeleton Compatibility

The pipeline expects a standard humanoid skeleton with 22 joints:
- Hips, Spine, Spine1, Spine2, Neck, Head
- Left/Right: Shoulder, Arm, ForeArm, Hand
- Left/Right: UpLeg, Leg, Foot, ToeBase

Mixamo and CMU BVH files typically use compatible naming. You may need to map bone names in `prepare_data.py` for your specific data source.
