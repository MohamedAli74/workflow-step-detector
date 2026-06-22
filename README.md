# Workflow Step Detector

Automated **temporal segmentation** of egocentric (first-person) hardware-workflow videos.
Given a continuous video of an operator performing maintenance/assembly, the system splits it
into distinct procedural **steps** based on physical interaction patterns.

It detects *when* steps start and end. It does **not** label or recognize *what* action is performed.

## How it works

Pipeline (`main.py`):

1. **Preprocess** (`src/preprocessing.py`) — extract frames (optional FPS downsample + resize),
   Gaussian denoise, CLAHE contrast normalization.
2. **Track** (`src/tracker.py`) — locate hands/tools via skin-color (HSV) or motion fallback,
   follow up to 3 bounding boxes with CSRT trackers.
3. **Motion** (`src/motion.py`) — Farneback optical-flow kinetic energy inside boxes + bbox IoU
   overlap → one smoothed 1D motion signal.
4. **Segment** (`src/segmenter.py`) — valleys in the signal = step boundaries; export each step
   as its own clip.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Add a video and run

Drop your video into `data/`, then run:

```bash
python main.py data/my_run.mp4 -o output/ -v
```

### Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `video` | — | Path to input egocentric video (required) |
| `--output`, `-o` | `output/` | Output directory |
| `--fps` | `5` | Frames/sec to analyze. Use `0` for native FPS (slower, more RAM) |
| `--max-dim` | `720` | Downscale longest frame side to this many px for analysis. `0` disables |
| `--visualize`, `-v` | off | Also save the motion-signal plot |

`--fps` and `--max-dim` only affect **analysis** — exported step clips keep the original resolution.

## Output (`output/`)

- `step_NN_<start>s-<end>s.mp4` — one clip per detected step.
- `run_summary.json` / `run_summary.txt` — step count, per-step times, durations, run params.
- `motion_signal.json` and `motion_signal.png` (with `-v`) — the motion signal + boundaries.

## Tuning

If the video over- or under-splits, adjust the segmenter constructor args in `src/segmenter.py`:

- `valley_prominence` (default `0.15`) — higher = fewer, more confident splits.
- `min_step_duration` (default `2.0`s) — minimum length of a step.

## Tests

```bash
pytest -q
```

## C++ frame extractor (optional)

`cpp/` contains a standalone C++ tool that does **frame extraction + preprocessing only**
(Gaussian blur + CLAHE), mirroring step 1. It is not part of the Python pipeline. Build with CMake:

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build
cpp/build/frame_extractor <video_path> <output_dir> [target_fps]
```
