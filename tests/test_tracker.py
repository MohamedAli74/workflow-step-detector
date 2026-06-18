import numpy as np
import pytest

from src.tracker import HandToolTracker


def _rand_frame(h=240, w=320):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def _frame_dicts(n=10):
    return [{"frame": _rand_frame(), "index": i, "time": i / 30.0} for i in range(n)]


class TestHandToolTracker:
    def test_output_length_matches_input(self):
        tracked = HandToolTracker().track(_frame_dicts(10))
        assert len(tracked) == 10

    def test_each_frame_has_bboxes_key(self):
        tracked = HandToolTracker().track(_frame_dicts(5))
        for tf in tracked:
            assert "bboxes" in tf

    def test_empty_input_returns_empty(self):
        assert HandToolTracker().track([]) == []

    def test_original_keys_preserved(self):
        frames = _frame_dicts(4)
        tracked = HandToolTracker().track(frames)
        for tf in tracked:
            assert "frame" in tf and "index" in tf and "time" in tf