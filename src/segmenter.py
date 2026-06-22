import cv2
import numpy as np
from pathlib import Path
from scipy.signal import find_peaks
from typing import Dict, List, Tuple

Segment = Tuple[float, float]  # (start_sec, end_sec)


class TemporalSegmenter:
    """
    Splits the video into procedural steps by detecting valleys in the motion signal.

    A valley represents a pause or transition between active-work bursts, which
    corresponds to the boundary between two consecutive workflow steps.
    """

    def __init__(self, min_step_duration: float = 2.0, valley_prominence: float = 0.15):
        self.min_step_duration = min_step_duration
        self.valley_prominence = valley_prominence

    def segment(self, motion_signal: List[Dict]) -> List[Segment]:
        if not motion_signal:
            return []

        times = np.array([s["time"] for s in motion_signal])
        values = np.array([s.get("smoothed", s["combined"]) for s in motion_signal])

        # Normalize to [0, 1]
        v_range = values.max() - values.min()
        if v_range > 0:
            values = (values - values.min()) / v_range

        # Detect valleys as peaks in the inverted signal
        valleys, _ = find_peaks(-values, prominence=self.valley_prominence)

        boundaries = [times[0]]
        for v in valleys:
            t = times[v]
            if t - boundaries[-1] >= self.min_step_duration:
                boundaries.append(t)
        boundaries.append(times[-1])

        return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]

    def export_segments(self, video_path: str, segments: List[Segment], output_dir: str):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        for i, (start, end) in enumerate(segments):
            stem = f"step_{i + 1:02d}_{start:.1f}s-{end:.1f}s"
            writer, out_path = self._open_writer(output_dir, stem, fps, (w, h))
            if writer is None:
                print(f"      WARNING: could not open a video writer; skipping clip {stem}")
                continue

            max_frames = int((end - start) * fps) + fps * 2  # safety cap on the seek loop
            written = 0
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            while written < max_frames:
                if cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 >= end:
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                written += 1
            writer.release()

        cap.release()

    @staticmethod
    def _open_writer(output_dir: Path, stem: str, fps: float, size: Tuple[int, int]):
        # Try codecs in order; some are unavailable depending on the OpenCV/FFmpeg build.
        candidates = [("mp4v", ".mp4"), ("avc1", ".mp4"), ("XVID", ".avi")]
        for fourcc_str, ext in candidates:
            out_path = str(output_dir / f"{stem}{ext}")
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(out_path, fourcc, fps, size)
            if writer.isOpened():
                return writer, out_path
            writer.release()
        return None, None