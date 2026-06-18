import numpy as np
import pytest

from src.motion import MotionAnalyzer


def _solid_frame(color=(100, 100, 100), h=120, w=160):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = color
    return frame


def _rand_tracked_frames(n=10, with_bboxes=False):
    return [
        {
            "frame": np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8),
            "index": i,
            "time": i / 30.0,
            "bboxes": [(10, 10, 40, 40)] if with_bboxes else [],
        }
        for i in range(n)
    ]


class TestMotionAnalyzer:
    def test_signal_length_is_frames_minus_one(self):
        signal = MotionAnalyzer().compute_signal(_rand_tracked_frames(10))
        assert len(signal) == 9

    def test_required_keys_present(self):
        signal = MotionAnalyzer().compute_signal(_rand_tracked_frames(5))
        for s in signal:
            for key in ("time", "energy", "overlap", "combined", "smoothed"):
                assert key in s

    def test_static_scene_has_low_energy(self):
        frames = [
            {"frame": _solid_frame(), "index": i, "time": i / 30.0, "bboxes": []}
            for i in range(5)
        ]
        signal = MotionAnalyzer(smoothing_sigma=1.0).compute_signal(frames)
        assert all(s["energy"] < 0.5 for s in signal)

    def test_combined_value_non_negative(self):
        signal = MotionAnalyzer().compute_signal(_rand_tracked_frames(8, with_bboxes=True))
        assert all(s["combined"] >= 0.0 for s in signal)

    def test_iou_identical_boxes_is_one(self):
        assert MotionAnalyzer._iou((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)

    def test_iou_non_overlapping_is_zero(self):
        assert MotionAnalyzer._iou((0, 0, 10, 10), (20, 20, 10, 10)) == pytest.approx(0.0)

    def test_iou_is_symmetric(self):
        b1, b2 = (0, 0, 30, 30), (15, 15, 30, 30)
        assert MotionAnalyzer._iou(b1, b2) == pytest.approx(MotionAnalyzer._iou(b2, b1))

    def test_iou_partial_overlap_in_range(self):
        iou = MotionAnalyzer._iou((0, 0, 20, 20), (10, 10, 20, 20))
        assert 0.0 < iou < 1.0