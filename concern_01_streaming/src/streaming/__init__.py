"""
Camera streaming module for multi-camera RTSP capture.
"""

from .multi_stream_reader import (
    CameraConfig,
    TimestampedFrame,
    RTSPReader,
    MultiCameraReader,
)

__all__ = [
    "CameraConfig",
    "TimestampedFrame",
    "RTSPReader",
    "MultiCameraReader",
]
