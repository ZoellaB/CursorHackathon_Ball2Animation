"""
Multi-camera RTSP stream reader.
Provides synchronized frame access from all 4 cameras.
Used by the triangulation pipeline (Concern 2).
"""
import cv2
import threading
import time
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class CameraConfig:
    id: int
    ip: str
    port: int = 8554
    path: str = "cam"

    @property
    def rtsp_url(self) -> str:
        return f"rtsp://{self.ip}:{self.port}/{self.path}"


@dataclass
class TimestampedFrame:
    frame: np.ndarray
    timestamp: float
    camera_id: int


class RTSPReader:
    """Reads a single RTSP stream in a background thread."""

    def __init__(self, config: CameraConfig):
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[TimestampedFrame] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
        if not self._cap.isOpened():
            raise ConnectionError(f"Cannot open {self.config.rtsp_url}")
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while self._running:
            ret, frame = self._cap.read()
            if ret:
                ts = time.time()
                with self._lock:
                    self._frame = TimestampedFrame(
                        frame=frame, timestamp=ts, camera_id=self.config.id
                    )
            else:
                time.sleep(0.01)

    def get_frame(self) -> Optional[TimestampedFrame]:
        with self._lock:
            return self._frame

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap:
            self._cap.release()


class MultiCameraReader:
    """Manages all 4 camera streams and provides quasi-synchronized frames."""

    def __init__(self, cameras: List[CameraConfig]):
        self.readers = [RTSPReader(cam) for cam in cameras]

    def start_all(self):
        for r in self.readers:
            r.start()

    def get_synced_frames(
        self, max_time_diff: float = 0.05
    ) -> Optional[List[TimestampedFrame]]:
        """Get frames from all cameras within max_time_diff seconds of each other."""
        frames = [r.get_frame() for r in self.readers]
        if any(f is None for f in frames):
            return None

        timestamps = [f.timestamp for f in frames]
        if max(timestamps) - min(timestamps) > max_time_diff:
            return None  # Frames too far apart

        return frames

    def stop_all(self):
        for r in self.readers:
            r.stop()
