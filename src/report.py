"""Phase 6 — Session logging, summary, and progress charts.

Appends each analysed clip's contact-frame metrics to data/sessions.csv and renders
a chart of each metric across all logged sessions so you can see improvement.
"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

import config

METRIC_KEYS = ["elbow_angle", "knee_flexion", "trunk_lean_deg",
               "x_factor_deg", "contact_forward_m"]


def log_session(video_path: Path, stroke: str, metrics: dict, flags: dict):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "clip": Path(video_path).name,
        "stroke": stroke,
    }
    for k in METRIC_KEYS:
        row[k] = metrics.get(k)
    df_row = pd.DataFrame([row])
    if config.SESSIONS_CSV.exists():
        df_row.to_csv(config.SESSIONS_CSV, mode="a", header=False, index=False)
    else:
        df_row.to_csv(config.SESSIONS_CSV, index=False)
    print(f"[report] logged session -> {config.SESSIONS_CSV}")


def print_summary(stroke: str, metrics: dict, flags: dict):
    print("\n================ SESSION SUMMARY ================")
    print(f" stroke: {stroke}")
    ranges = config.IDEAL_RANGES.get(stroke, {})
    for k in METRIC_KEYS:
        v = metrics.get(k)
        if v is None:
            continue
        tag = flags.get(k, "")
        rng = ranges.get(k)
        rng_txt = f"  ideal {rng[0]}-{rng[1]}" if rng else ""
        mark = {"ok": "OK ", "low": "LOW", "high": "HI ", "-": "   "}.get(tag, "   ")
        print(f"  [{mark}] {k:18s} {v}{rng_txt}")
    print("=================================================\n")


def plot_progress(stroke: str | None = None):
    if not config.SESSIONS_CSV.exists():
        print("[report] no sessions logged yet")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(config.SESSIONS_CSV)
    if stroke:
        df = df[df["stroke"] == stroke]
    if df.empty:
        print("[report] no rows for that stroke")
        return

    fig, axes = plt.subplots(len(METRIC_KEYS), 1, figsize=(9, 12), sharex=True)
    for ax, key in zip(axes, METRIC_KEYS):
        ax.plot(range(len(df)), df[key], marker="o")
        ax.set_ylabel(key, fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("session #")
    fig.suptitle(f"Progress over sessions{f' — {stroke}' if stroke else ''}")
    fig.tight_layout()
    out = config.DATA_DIR / f"progress_{stroke or 'all'}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[report] progress chart -> {out}")


if __name__ == "__main__":
    plot_progress(sys.argv[1] if len(sys.argv) > 1 else None)
