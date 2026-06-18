import json
from pathlib import Path
from typing import Dict, List, Tuple


class Visualizer:
    """Saves motion signal data and segment annotations to the output directory."""

    def plot_motion_signal(
        self,
        motion_signal: List[Dict],
        segments: List[Tuple[float, float]],
        output_dir: str,
    ):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        data = {
            "signal": [
                {
                    "time": s["time"],
                    "raw": s["combined"],
                    "smoothed": s.get("smoothed", s["combined"]),
                }
                for s in motion_signal
            ],
            "segments": [{"start": start, "end": end} for start, end in segments],
        }
        with open(output_dir / "motion_signal.json", "w") as f:
            json.dump(data, f, indent=2)

        try:
            import matplotlib.pyplot as plt

            times = [s["time"] for s in motion_signal]
            raw = [s["combined"] for s in motion_signal]
            smoothed = [s.get("smoothed", s["combined"]) for s in motion_signal]

            fig, ax = plt.subplots(figsize=(14, 4))
            ax.plot(times, raw, alpha=0.35, color="steelblue", label="Raw signal")
            ax.plot(times, smoothed, color="royalblue", linewidth=2, label="Smoothed signal")

            for i, (start, end) in enumerate(segments):
                ax.axvspan(start, end, alpha=0.08, color=f"C{i % 10}")
                ax.axvline(start, color="red", linestyle="--", linewidth=0.8)
            if segments:
                ax.axvline(segments[-1][1], color="red", linestyle="--", linewidth=0.8)

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Motion intensity")
            ax.set_title("Temporal Segmentation — Motion Signal")
            ax.legend()
            plt.tight_layout()
            plt.savefig(output_dir / "motion_signal.png", dpi=150)
            plt.close()
        except ImportError:
            pass