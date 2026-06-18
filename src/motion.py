import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from typing import Dict, List, Optional, Tuple


class MotionAnalyzer:
    """
    Computes a 1D motion intensity signal from tracked frames.

    The signal combines:
      - Regional kinetic energy  : mean optical-flow magnitude inside tracked bboxes.
      - Bounding-box overlap     : average IoU across all bbox pairs (interaction proxy).
    """

    def __init__(self, smoothing_sigma: float = 5.0, energy_weight: float = 0.7):
        self.smoothing_sigma = smoothing_sigma
        self.energy_weight = energy_weight

    def compute_signal(self, tracked_frames: List[Dict]) -> List[Dict]:
        if len(tracked_frames) < 2:
            return []

        prev_gray = cv2.cvtColor(tracked_frames[0]["frame"], cv2.COLOR_BGR2GRAY)
        signal = []

        for fd in tracked_frames[1:]:
            gray = cv2.cvtColor(fd["frame"], cv2.COLOR_BGR2GRAY)
            bboxes = fd.get("bboxes", [])

            flow = self._optical_flow(prev_gray, gray)
            energy = self._regional_energy(flow, bboxes, gray.shape)
            overlap = self._bbox_overlap(bboxes)
            combined = self.energy_weight * energy + (1 - self.energy_weight) * overlap

            signal.append({
                "time": fd["time"],
                "energy": energy,
                "overlap": overlap,
                "combined": combined,
            })
            prev_gray = gray

        # Smooth the raw combined signal
        raw = np.array([s["combined"] for s in signal])
        smoothed = gaussian_filter1d(raw, sigma=self.smoothing_sigma)
        for i, s in enumerate(signal):
            s["smoothed"] = float(smoothed[i])

        return signal

    def _optical_flow(self, prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )

    def _regional_energy(self, flow: np.ndarray, bboxes: List, shape: Tuple) -> float:
        valid = [b for b in bboxes if b is not None]
        if not valid:
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            return float(np.mean(mag))

        total = 0.0
        for bbox in valid:
            x, y, w, h = (int(v) for v in bbox)
            x, y = max(0, x), max(0, y)
            x2, y2 = min(shape[1], x + w), min(shape[0], y + h)
            if x2 > x and y2 > y:
                mag, _ = cv2.cartToPolar(flow[y:y2, x:x2, 0], flow[y:y2, x:x2, 1])
                total += float(np.mean(mag))

        return total / len(valid)

    def _bbox_overlap(self, bboxes: List) -> float:
        valid = [b for b in bboxes if b is not None]
        if len(valid) < 2:
            return 0.0

        pairs, total_iou = 0, 0.0
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                total_iou += self._iou(valid[i], valid[j])
                pairs += 1

        return total_iou / pairs if pairs else 0.0

    @staticmethod
    def _iou(b1: Tuple, b2: Tuple) -> float:
        ix = max(b1[0], b2[0])
        iy = max(b1[1], b2[1])
        ix2 = min(b1[0] + b1[2], b2[0] + b2[2])
        iy2 = min(b1[1] + b1[3], b2[1] + b2[3])
        inter = max(0, ix2 - ix) * max(0, iy2 - iy)
        union = b1[2] * b1[3] + b2[2] * b2[3] - inter
        return inter / union if union > 0 else 0.0