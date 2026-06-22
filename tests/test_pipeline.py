import json

import cv2
import numpy as np
import pytest

from main import run_pipeline


def _make_synthetic_video(path, fps=10, n_frames=120, size=(240, 320)):
    """
    Build a tiny clip with motion bursts separated by still pauses, so the
    segmenter has clear valleys to split on:
        move (0-3s) -> pause (3-5s) -> move (5-8s) -> pause (8-12s)
    """
    h, w = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), "could not open writer for synthetic video"

    for i in range(n_frames):
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        t = i / fps
        moving = (t < 3.0) or (5.0 <= t < 8.0)
        # A skin-toned box so the tracker can latch onto something.
        x = 40 + (int(t * 60) % 160 if moving else 0)
        cv2.rectangle(frame, (x, 90), (x + 50, 150), (90, 130, 200), -1)
        writer.write(frame)
    writer.release()


def test_pipeline_runs_end_to_end(tmp_path):
    video = tmp_path / "synthetic.mp4"
    _make_synthetic_video(video)
    out_dir = tmp_path / "out"

    segments = run_pipeline(str(video), str(out_dir), target_fps=10, max_dim=240, visualize=True)

    assert isinstance(segments, list)
    assert len(segments) >= 1

    summary = out_dir / "run_summary.json"
    assert summary.exists()
    data = json.loads(summary.read_text())
    assert data["stats"]["step_count"] == len(segments)

    clips = list(out_dir.glob("step_*.mp4")) + list(out_dir.glob("step_*.avi"))
    assert clips, "expected at least one exported step clip"
    assert all(c.stat().st_size > 0 for c in clips)
