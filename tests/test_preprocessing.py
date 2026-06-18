import numpy as np
import pytest
import cv2

from src.preprocessing import VideoPreprocessor


def _make_test_video(path: str, n_frames: int = 30, fps: int = 30):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    for _ in range(n_frames):
        frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        writer.write(frame)
    writer.release()


class TestVideoPreprocessor:
    def test_extract_all_frames(self, tmp_path):
        video = str(tmp_path / "test.mp4")
        _make_test_video(video, n_frames=30, fps=30)
        frames = VideoPreprocessor(video).extract_frames()
        assert len(frames) == 30

    def test_target_fps_subsampling(self, tmp_path):
        video = str(tmp_path / "test.mp4")
        _make_test_video(video, n_frames=60, fps=30)
        frames = VideoPreprocessor(video, target_fps=15).extract_frames()
        assert len(frames) == pytest.approx(30, abs=2)

    def test_frame_dict_keys(self, tmp_path):
        video = str(tmp_path / "test.mp4")
        _make_test_video(video, n_frames=5, fps=30)
        frames = VideoPreprocessor(video).extract_frames()
        for fd in frames:
            assert "frame" in fd and "index" in fd and "time" in fd
            assert isinstance(fd["frame"], np.ndarray)
            assert fd["frame"].ndim == 3

    def test_invalid_path_raises(self):
        with pytest.raises(IOError):
            VideoPreprocessor("nonexistent.mp4").extract_frames()

    def test_output_shape_preserved(self, tmp_path):
        video = str(tmp_path / "test.mp4")
        _make_test_video(video, n_frames=1, fps=1)
        frames = VideoPreprocessor(video).extract_frames()
        assert frames[0]["frame"].shape == (240, 320, 3)