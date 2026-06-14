"""Phase 5 — Annotation & visualization.

Writes an annotated full-speed video with the skeleton overlay + a live angle HUD,
flashes the contact frame, and writes a separate slowed-down clip of the impact window.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import config
import compute_angles
import detect_contact
import extract_pose

LM = config.LM

# Minimal BlazePose skeleton connections (index pairs) — enough to read posture.
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),       # arms + shoulders
    (11, 23), (12, 24), (23, 24),                            # torso
    (23, 25), (25, 27), (24, 26), (26, 28),                  # legs
    (27, 31), (28, 32),                                      # feet
]


def _draw_skeleton(frame, norm, w, h):
    pts = []
    for lm in norm:
        x, y = int(lm[0] * w), int(lm[1] * h)
        pts.append((x, y))
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for (x, y) in pts:
        cv2.circle(frame, (x, y), 3, (0, 200, 255), -1)
    return pts


def _draw_hud(frame, lines, origin=(15, 30)):
    x, y = origin
    for i, text in enumerate(lines):
        yy = y + i * 26
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 1, cv2.LINE_AA)


def render_stroke(video_path: Path, data: dict, contact_frame: int, window, label: str,
                  out_path: Path):
    """Render one slowed-down annotated clip for a single stroke window from long footage."""
    lo, hi = window
    fps, w, h = data["fps"], data["width"], data["height"]
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(1.0, fps / config.SLOWMO_FACTOR), (w, h))
    norm_all, world_all = data["norm"], data["world"]
    for idx in range(lo, hi + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if idx < norm_all.shape[0] and not np.isnan(norm_all[idx]).any():
            _draw_skeleton(frame, norm_all[idx], w, h)
            if not np.isnan(world_all[idx]).any():
                m = compute_angles.metrics_for_frame(world_all[idx])
                _draw_hud(frame, [label, f"frame {idx}",
                                  f"elbow {m['elbow_angle']:.0f}",
                                  f"knee  {m['knee_flexion']:.0f}",
                                  f"x-fac {m['x_factor_deg']:.0f}"])
        if abs(idx - contact_frame) <= 1:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
            _draw_hud(frame, ["*** CONTACT ***"], origin=(w // 2 - 120, 50))
        writer.write(frame)
    cap.release()
    writer.release()
    return str(out_path)


def annotate(video_path: Path, stroke: str = "forehand"):
    video_path = Path(video_path)
    data = extract_pose.load(video_path)
    contact = detect_contact.detect(video_path, data)
    cframe = contact["contact_frame"]
    win_lo, win_hi = contact["window"]

    contact_metrics = compute_angles.metrics_at_contact(data, cframe)
    flags = compute_angles.flag(stroke, contact_metrics)
    print(f"[annotate] contact metrics: {contact_metrics}")
    print(f"[annotate] flags vs ideal: {flags}")

    cap = cv2.VideoCapture(str(video_path))
    fps = data["fps"]
    w, h = data["width"], data["height"]

    config.VIDEOS_OUT.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    full_out = config.VIDEOS_OUT / f"{video_path.stem}_annotated.mp4"
    slow_out = config.VIDEOS_OUT / f"{video_path.stem}_impact_slowmo.mp4"
    writer_full = cv2.VideoWriter(str(full_out), fourcc, fps, (w, h))
    writer_slow = cv2.VideoWriter(str(slow_out), fourcc,
                                  max(1.0, fps / config.SLOWMO_FACTOR), (w, h))

    norm_all, world_all = data["norm"], data["world"]
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx < norm_all.shape[0] and not np.isnan(norm_all[idx]).any():
            _draw_skeleton(frame, norm_all[idx], w, h)
            if not np.isnan(world_all[idx]).any():
                m = compute_angles.metrics_for_frame(world_all[idx])
                _draw_hud(frame, [
                    f"frame {idx}",
                    f"elbow {m['elbow_angle']:.0f}",
                    f"knee  {m['knee_flexion']:.0f}",
                    f"trunk {m['trunk_lean_deg']:.0f}",
                    f"x-fac {m['x_factor_deg']:.0f}",
                ])

        # Highlight contact frame and a couple frames around it.
        if abs(idx - cframe) <= 1:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
            _draw_hud(frame, ["*** CONTACT ***"], origin=(w // 2 - 120, 50))

        writer_full.write(frame)
        if win_lo <= idx <= win_hi:
            writer_slow.write(frame)
        idx += 1

    cap.release()
    writer_full.release()
    writer_slow.release()
    print(f"[annotate] wrote {full_out}")
    print(f"[annotate] wrote {slow_out}")
    return {"contact": contact, "metrics": contact_metrics, "flags": flags,
            "full_out": str(full_out), "slow_out": str(slow_out)}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python annotate.py <video_path> [stroke]")
        sys.exit(1)
    stroke = sys.argv[2] if len(sys.argv) > 2 else "forehand"
    annotate(Path(sys.argv[1]), stroke)
