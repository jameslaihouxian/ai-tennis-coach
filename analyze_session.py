"""Long-footage analyzer — split a 10-min session into strokes, analyze every one,
and produce per-stroke + aggregate (mean / consistency) reports.

Usage:
    python analyze_session.py videos/raw/diagonal.mp4 diagonal
    python analyze_session.py videos/raw/back.mp4 back

The 2nd arg is just a label for the view (used in filenames / the session log).
Stroke type (forehand/backhand) is auto-classified per stroke; correct it in the
generated <clip>_strokes.csv if needed.
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import annotate          # noqa: E402
import compute_angles    # noqa: E402
import config            # noqa: E402
import extract_pose      # noqa: E402
import report            # noqa: E402
import segment           # noqa: E402

METRIC_KEYS = ["elbow_angle", "knee_flexion", "trunk_lean_deg",
               "x_factor_deg", "contact_forward_m"]


def analyze(video_path: Path, view: str = "view"):
    video_path = Path(video_path)
    print(f"\n=== analyzing {video_path.name} (view: {view}) ===")
    print("[1/4] pose extraction over full clip (slow, cached after first run)...")
    data = extract_pose.load(video_path)

    print("[2/4] detecting strokes...")
    strokes = segment.detect_strokes(video_path, data)
    if not strokes:
        print("No strokes detected. Try lowering STROKE_SPEED_PERCENTILE in config.py.")
        return

    print("[3/4] computing per-stroke metrics...")
    rows = []
    for s in strokes:
        m = compute_angles.metrics_at_contact(data, s["contact_frame"])
        if not m:
            continue
        world = data["world"][m["_used_frame"]]
        stype = compute_angles.classify_forehand_backhand(
            world, config.fh_positive_for(video_path.stem))
        row = {"stroke_no": s["stroke_no"], "time_s": s["time_s"], "type": stype,
               "contact_frame": s["contact_frame"],
               "audio_refined": s["contact_from_audio"]}
        for k in METRIC_KEYS:
            row[k] = m.get(k)
        row["_window"] = s["window"]
        rows.append(row)

    df = pd.DataFrame(rows)
    strokes_csv = config.DATA_DIR / f"{video_path.stem}_strokes.csv"
    df.drop(columns=["_window"]).to_csv(strokes_csv, index=False)
    print(f"      per-stroke table -> {strokes_csv}")

    # ---- aggregate: mean +/- std (consistency) and count, per stroke type ----
    print("\n================ SESSION AGGREGATE ================")
    print(f" view: {view}   total strokes: {len(df)}")
    for stype, g in df.groupby("type"):
        print(f"\n  {stype.upper()}  (n={len(g)})")
        ranges = config.IDEAL_RANGES.get(stype, {})
        for k in METRIC_KEYS:
            mean, std = g[k].mean(), g[k].std()
            rng = ranges.get(k)
            rng_txt = f"  ideal {rng[0]}-{rng[1]}" if rng else ""
            flag = ""
            if rng and not np.isnan(mean):
                flag = "OK" if rng[0] <= mean <= rng[1] else ("LOW" if mean < rng[0] else "HI")
            print(f"    {k:18s} mean {mean:6.1f}  +/-{std:5.1f} (consistency){rng_txt}  {flag}")
    print("===================================================\n")

    # Log one session row per stroke type so report.plot_progress charts trends over time.
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for stype, g in df.groupby("type"):
        rec = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"),
               "clip": f"{video_path.name} [{view}]", "stroke": stype}
        for k in METRIC_KEYS:
            rec[k] = round(g[k].mean(), 2)
        pd.DataFrame([rec]).to_csv(
            config.SESSIONS_CSV, mode="a", index=False,
            header=not config.SESSIONS_CSV.exists())
    print(f"      session means appended -> {config.SESSIONS_CSV}")

    # ---- render a sample of annotated stroke clips for visual sanity-check ----
    print("[4/4] rendering sample annotated stroke clips...")
    n = len(df)
    if config.RENDER_ALL_STROKES:
        sample_idx = range(n)
    else:
        k = min(config.RENDER_SAMPLE, n)
        sample_idx = np.unique(np.linspace(0, n - 1, k).astype(int)) if n else []
    out_dir = config.VIDEOS_OUT / f"{video_path.stem}_strokes"
    for i in sample_idx:
        r = df.iloc[i]
        label = f"#{int(r['stroke_no'])} {r['type']} t={r['time_s']}s"
        out = out_dir / f"stroke_{int(r['stroke_no']):03d}_{r['type']}.mp4"
        annotate.render_stroke(video_path, data, int(r["contact_frame"]),
                               r["_window"], label, out)
    print(f"      sample clips -> {out_dir}")
    report.plot_progress()
    print("\nDone. Review the per-stroke CSV (fix any mislabeled FH/BH) and the sample clips.")


def main():
    if len(sys.argv) < 2:
        print("usage: python analyze_session.py <video_path> [view_label]")
        sys.exit(1)
    video_path = Path(sys.argv[1])
    view = sys.argv[2] if len(sys.argv) > 2 else "view"
    if not video_path.exists():
        print(f"video not found: {video_path}")
        sys.exit(1)
    analyze(video_path, view)


if __name__ == "__main__":
    main()
