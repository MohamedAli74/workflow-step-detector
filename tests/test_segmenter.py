import pytest

from src.segmenter import TemporalSegmenter


def _signal(values, fps=10.0):
    return [
        {"time": i / fps, "combined": v, "smoothed": v}
        for i, v in enumerate(values)
    ]


class TestTemporalSegmenter:
    def test_empty_signal_returns_empty(self):
        assert TemporalSegmenter().segment([]) == []

    def test_flat_signal_gives_one_segment(self):
        segments = TemporalSegmenter().segment(_signal([0.8] * 50))
        assert len(segments) == 1

    def test_two_peaks_gives_two_segments(self):
        # high — valley — high  →  two steps
        values = [0.9] * 30 + [0.02] * 10 + [0.9] * 30
        segments = TemporalSegmenter(min_step_duration=1.0, valley_prominence=0.3).segment(_signal(values))
        assert len(segments) >= 2

    def test_segments_span_full_duration(self):
        values = [0.8] * 20 + [0.02] * 5 + [0.8] * 20
        sig = _signal(values)
        segments = TemporalSegmenter(min_step_duration=0.5).segment(sig)
        assert segments[0][0] == pytest.approx(sig[0]["time"], abs=0.2)
        assert segments[-1][1] == pytest.approx(sig[-1]["time"], abs=0.2)

    def test_segments_are_non_overlapping(self):
        values = [0.9] * 20 + [0.01] * 5 + [0.9] * 20 + [0.01] * 5 + [0.9] * 20
        segments = TemporalSegmenter(min_step_duration=0.5, valley_prominence=0.2).segment(_signal(values))
        for i in range(len(segments) - 1):
            assert segments[i][1] <= segments[i + 1][0] + 1e-9

    def test_min_duration_prevents_short_splits(self):
        # Valley at ~5s but min_step_duration=10s → should stay as 1 segment
        values = [0.9] * 5 + [0.0] * 2 + [0.9] * 5
        segments = TemporalSegmenter(min_step_duration=10.0).segment(_signal(values, fps=1.0))
        assert len(segments) == 1