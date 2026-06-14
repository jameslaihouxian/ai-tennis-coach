"""Build a reference profile from a pro clip (e.g. Alcaraz forehand).

Extracts pose, segments strokes, computes the average forehand angles, and saves them
to data/reference_<name>.json — used by compare.py as your personal target instead of
the placeholder IDEAL_RANGES. All detected strokes are treated as forehands (point it at
a forehand-only clip).

Usage:  python make_reference.py "videos/raw/alcaraz_back.mp4" alcaraz
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import compute_angles   # noqa: E402
import config           # noqa: E402
import extract_pose     # noqa: E402
import segment          # noqa: E402

METRIC_KEYS = ["elbow_angle", "knee_flexion", "trunk_lean_deg",
               "x_factor_deg", "contact_forward_m"]


def build(video_path: Path, name: str):
    video_path = Path(video_path)
    data = extract_pose.load(video_path)
    n = data["world"].shape[0]
    detected = int(np.sum(~np.isnan(data["world"][:, 0, 0])))
    print(f"[reference] {video_path.name}: {detected}/{n} frames with pose "
          f"({100*detected/max(n,1):.0f}%)")

    strokes = segment.detect_strokes(video_path, data)
    reps = []
    for s in strokes:
        m = compute_angles.metrics_at_contact(data, s["contact_frame"])
        if not m:
            continue
        reps.append({"contact_frame": s["contact_frame"], "window": list(s["window"]),
                     **{k: m[k] for k in METRIC_KEYS}})
    if not reps:
        print("No strokes found in reference clip.")
        return

    means = {k: round(float(np.mean([r[k] for r in reps])), 1) for k in METRIC_KEYS}
    # Representative rep = the one closest to the means (least total z-distance).
    arr = {k: np.array([r[k] for r in reps]) for k in METRIC_KEYS}
    stds = {k: (arr[k].std() or 1.0) for k in METRIC_KEYS}
    dist = sum(((arr[k] - means[k]) / stds[k]) ** 2 for k in METRIC_KEYS)
    rep = reps[int(np.argmin(dist))]

    out = {"name": name, "video": str(video_path), "fps": data["fps"],
           "n_strokes": len(reps), "forehand_mean": means,
           "representative": {"contact_frame": rep["contact_frame"],
                              "window": rep["window"]}}
    ref_path = config.DATA_DIR / f"reference_{name}.json"
    ref_path.write_text(json.dumps(out, indent=2))
    print(f"[reference] {len(reps)} forehands. Average angles:")
    for k in METRIC_KEYS:
        print(f"    {k:18s} {means[k]}")
    print(f"[reference] saved -> {ref_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print('usage: python make_reference.py <video_path> <name>')
        sys.exit(1)
    build(Path(sys.argv[1]), sys.argv[2])
