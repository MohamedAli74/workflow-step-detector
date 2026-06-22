import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple

BBox = Tuple[int, int, int, int]  # x, y, w, h


class HandToolTracker:
    """
    Tracks the operator's hands and tools across video frames.

    Strategy:
      1. Detect initial regions via skin-color segmentation (HSV).
      2. Fall back to background-subtraction motion detection if no skin found.
      3. Maintain bounding boxes using CSRT trackers for temporal consistency.
    """

    SKIN_LOWER = np.array([0, 20, 70], dtype=np.uint8)
    SKIN_UPPER = np.array([20, 255, 255], dtype=np.uint8)
    MIN_REGION_AREA = 1500

    def __init__(self, max_trackers: int = 3):
        self.max_trackers = max_trackers
        self._trackers: List[cv2.TrackerCSRT] = []
        self._bboxes: List[Optional[BBox]] = []

    def track(self, frames: List[Dict]) -> List[Dict]:
        if not frames:
            return []

        init_bboxes = self._detect_skin_regions(frames[0]["frame"])
        if not init_bboxes:
            init_bboxes = self._detect_motion_regions(frames)

        if init_bboxes and self._tracker_available():
            self._init_trackers(frames[0]["frame"], init_bboxes)
        elif init_bboxes:
            print("      NOTE: CSRT tracker unavailable (install opencv-contrib-python); "
                  "falling back to full-frame motion analysis.")

        tracked = []
        for fd in frames:
            bboxes = self._update(fd["frame"])
            tracked.append({**fd, "bboxes": bboxes})

        return tracked

    @staticmethod
    def _tracker_available() -> bool:
        return any((
            hasattr(cv2, "TrackerCSRT_create"),
            hasattr(cv2, "TrackerCSRT"),
            hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"),
        ))

    @staticmethod
    def _create_tracker():
        # OpenCV moved the tracker API around across versions; try each spelling.
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "TrackerCSRT"):
            return cv2.TrackerCSRT.create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        raise RuntimeError("No CSRT tracker available in this OpenCV build")

    def _init_trackers(self, frame: np.ndarray, bboxes: List[BBox]):
        self._trackers = []
        self._bboxes = []
        for bbox in bboxes[: self.max_trackers]:
            t = self._create_tracker()
            t.init(frame, bbox)
            self._trackers.append(t)
            self._bboxes.append(bbox)

    def _update(self, frame: np.ndarray) -> List[Optional[BBox]]:
        updated = []
        for tracker in self._trackers:
            ok, bbox = tracker.update(frame)
            updated.append(tuple(int(v) for v in bbox) if ok else None)
        self._bboxes = updated
        return updated

    def _detect_skin_regions(self, frame: np.ndarray) -> List[BBox]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.SKIN_LOWER, self.SKIN_UPPER)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((7, 7), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(cnt) >= self.MIN_REGION_AREA:
                bboxes.append(cv2.boundingRect(cnt))
        return bboxes

    def _detect_motion_regions(self, frames: List[Dict]) -> List[BBox]:
        subtractor = cv2.createBackgroundSubtractorMOG2(history=50, detectShadows=False)
        mask = None
        for fd in frames[: min(20, len(frames))]:
            mask = subtractor.apply(fd["frame"])

        if mask is None:
            return []

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(cnt) >= self.MIN_REGION_AREA:
                bboxes.append(cv2.boundingRect(cnt))
        return bboxes