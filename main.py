import argparse
import sys
from pathlib import Path

from src.preprocessing import VideoPreprocessor
from src.tracker import HandToolTracker
from src.motion import MotionAnalyzer
from src.segmenter import TemporalSegmenter
from src.visualizer import Visualizer


def run_pipeline(
    video_path: str,
    output_dir: str,
    target_fps: int = 5,
    max_dim: int = 720,
    visualize: bool = False,
):
    print(f"[1/4] Preprocessing: {video_path}")
    preprocessor = VideoPreprocessor(video_path, target_fps=target_fps, max_dim=max_dim)
    frames = preprocessor.extract_frames()
    print(f"      Extracted {len(frames)} frames")

    print("[2/4] Tracking hands and tools...")
    tracker = HandToolTracker()
    tracked_frames = tracker.track(frames)

    print("[3/4] Analyzing motion signals...")
    analyzer = MotionAnalyzer()
    motion_signal = analyzer.compute_signal(tracked_frames)

    print("[4/4] Segmenting video...")
    segmenter = TemporalSegmenter()
    segments = segmenter.segment(motion_signal)
    segmenter.export_segments(video_path, segments, output_dir)

    viz = Visualizer()
    viz.write_summary(
        segments,
        output_dir,
        params={
            "fps": target_fps,
            "max_dim": max_dim,
            "valley_prominence": segmenter.valley_prominence,
            "min_step_duration": segmenter.min_step_duration,
        },
    )
    if visualize:
        viz.plot_motion_signal(motion_signal, segments, output_dir)

    print(f"\nFound {len(segments)} steps:")
    for i, (start, end) in enumerate(segments):
        print(f"  Step {i + 1:2d}: {start:7.2f}s - {end:7.2f}s  ({end - start:.2f}s)")

    return segments


def main():
    parser = argparse.ArgumentParser(
        description="Automated Temporal Segmentation of Video Workflows",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("video", help="Path to input egocentric video")
    parser.add_argument("--output", "-o", default="output/", help="Output directory (default: output/)")
    parser.add_argument("--fps", type=int, default=5, help="Target processing FPS (default: 5; use 0 for native FPS)")
    parser.add_argument("--max-dim", type=int, default=720, help="Downscale longest frame side to this many px for analysis (default: 720; 0 to disable)")
    parser.add_argument("--visualize", "-v", action="store_true", help="Save motion signal plot")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    run_pipeline(
        str(video_path),
        args.output,
        target_fps=(args.fps or None),
        max_dim=(args.max_dim or None),
        visualize=args.visualize,
    )


if __name__ == "__main__":
    main()