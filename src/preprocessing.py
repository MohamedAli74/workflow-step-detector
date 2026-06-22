import cv2
import numpy as np
from typing import Dict, List, Optional


class VideoPreprocessor:
    """Extracts and preprocesses frames from an egocentric video."""

    def __init__(self, video_path: str, target_fps: Optional[int] = None, max_dim: Optional[int] = 720):
        self.video_path = video_path
        self.target_fps = target_fps
        self.max_dim = max_dim

    def extract_frames(self) -> List[Dict]:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.video_path}")

        native_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_step = max(1, int(native_fps / self.target_fps)) if self.target_fps else 1

        frames = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_step == 0:
                frames.append({
                    "frame": self._preprocess(frame),
                    "index": idx,
                    "time": idx / native_fps,
                })
            idx += 1

        cap.release()
        return frames

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        return self._adjust_colors(self._reduce_noise(self._resize(frame)))

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        if not self.max_dim:
            return frame
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= self.max_dim:
            return frame
        scale = self.max_dim / longest
        new_size = (int(round(w * scale)), int(round(h * scale)))
        return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

    def _reduce_noise(self, frame: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(frame, (5, 5), 0)

    def _adjust_colors(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a, b))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)