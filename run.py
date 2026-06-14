"""One-command pipeline: pose -> contact -> angles -> annotated video -> report.

Usage:
    python run.py videos/raw/forehand1.mp4
    python run.py videos/raw/serve1.mp4 serve
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import annotate          # noqa: E402
import report            # noqa: E402


def main():
    if len(sys.argv) < 2:
        print("usage: python run.py <video_path> [stroke=forehand|backhand|serve]")
        sys.exit(1)
    video_path = Path(sys.argv[1])
    stroke = sys.argv[2] if len(sys.argv) > 2 else "forehand"
    if not video_path.exists():
        print(f"video not found: {video_path}")
        sys.exit(1)

    result = annotate.annotate(video_path, stroke)
    report.print_summary(stroke, result["metrics"], result["flags"])
    report.log_session(video_path, stroke, result["metrics"], result["flags"])
    report.plot_progress(stroke)

    print("Outputs:")
    print(f"  annotated : {result['full_out']}")
    print(f"  slow-mo   : {result['slow_out']}")


if __name__ == "__main__":
    main()
