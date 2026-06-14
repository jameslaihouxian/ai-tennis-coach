"""Side-by-side coaching visualization: YOUR forehand next to a reference (e.g. Alcaraz),
both with skeleton overlays, time-aligned at contact, with a coaching panel that calls out
the differences as the stroke plays.

Only the in-plane metrics (elbow, knee, trunk) drive coaching cues. Depth-dependent metrics
(x-factor, contact-in-front) are shown marked "~approx" and never drive a cue, because a
single camera can't measure them reliably (verified: Alcaraz and amateurs read the same).

Usage:
    python compare.py "videos/raw/Back angle.MOV" back alcaraz
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import annotate         # noqa: E402
import compute_angles   # noqa: E402
import config           # noqa: E402
import extract_pose     # noqa: E402

N_OUT = 56          # output frames in the swing window (contact centered)
HALF_SEC = 0.6      # seconds kept each side of contact
DISP_H = 560        # display height per panel (px)
OUT_FPS = 12        # slow, easy-to-watch playback

RELIABLE = {"elbow_angle": "Elbow (extension)", "knee_flexion": "Knee bend",
            "trunk_lean_deg": "Trunk lean"}
APPROX = {"x_factor_deg": "Hip-shoulder sep", "contact_forward_m": "Contact in front"}


def _window_frames(video_path, data, contact, half):
    """Read [contact-half, contact+half] frames, draw skeleton, return list (BGR)."""
    lo, hi = max(0, contact - half), min(data["world"].shape[0] - 1, contact + half)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
    w, h = data["width"], data["height"]
    norm = data["norm"]
    frames, contact_local = [], contact - lo
    for idx in range(lo, hi + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if not np.isnan(norm[idx]).any():
            annotate._draw_skeleton(fr, norm[idx], w, h)
        frames.append(fr)
    cap.release()
    return frames, contact_local


def _resample(frames, contact_local, n_out):
    """Time-normalize a window to n_out frames with contact at the center frame."""
    out = []
    half = n_out // 2
    L = len(frames)
    pre = max(contact_local, 1)
    post = max(L - 1 - contact_local, 1)
    for k in range(n_out):
        if k <= half:
            src = contact_local - round((half - k) / half * pre)
        else:
            src = contact_local + round((k - half) / (n_out - 1 - half) * post)
        out.append(frames[int(np.clip(src, 0, L - 1))])
    return out, half


def _fit(frame, h):
    sc = h / frame.shape[0]
    return cv2.resize(frame, (int(frame.shape[1] * sc), h))


def _label(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def _cue(metric, you, pro):
    d = you - pro
    if metric == "knee_flexion":
        if d > 12:
            return f"-> Bend knees MORE (you stand {abs(d):.0f}deg taller)", (0, 165, 255)
        if d < -12:
            return f"-> deeper than Carlos by {abs(d):.0f}deg", (0, 200, 0)
        return "-> good leg load", (0, 200, 0)
    if metric == "elbow_angle":
        return ("-> close" if abs(d) < 20 else f"-> differs {abs(d):.0f}deg"), \
               ((0, 200, 0) if abs(d) < 20 else (0, 165, 255))
    if metric == "trunk_lean_deg":
        return ("-> close" if abs(d) < 10 else f"-> differs {abs(d):.0f}deg"), \
               ((0, 200, 0) if abs(d) < 10 else (0, 165, 255))
    return "", (200, 200, 200)


def _panel(width, you_m, pro_m):
    h = 250
    p = np.full((h, width, 3), 25, np.uint8)
    cv2.putText(p, "FOREHAND  -  YOU vs ALCARAZ", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    y = 62
    for metric, name in RELIABLE.items():
        you, pro = you_m[metric], pro_m[metric]
        cue, col = _cue(metric, you, pro)
        cv2.putText(p, f"{name:16s} you {you:5.0f}   carlos {pro:5.0f}", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p, cue, (470, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        y += 34
    for metric, name in APPROX.items():
        you, pro = you_m[metric], pro_m[metric]
        cv2.putText(p, f"{name:16s} you {you:5.1f}   carlos {pro:5.1f}   (~approx, single-cam: ignore)",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 140), 1, cv2.LINE_AA)
        y += 30
    return p


def compare(user_video, user_view, ref_name):
    user_video = Path(user_video)
    ref = json.loads((config.DATA_DIR / f"reference_{ref_name}.json").read_text())

    # --- pick a representative USER forehand from the strokes CSV ---
    df = pd.read_csv(config.DATA_DIR / f"{user_video.stem}_strokes.csv")
    fh = df[df["type"] == "forehand"].reset_index(drop=True)
    if fh.empty:
        print("No forehands in user CSV."); return
    keys = list(RELIABLE) + list(APPROX)
    means = {k: fh[k].mean() for k in keys}
    stds = {k: (fh[k].std() or 1.0) for k in keys}
    dist = sum(((fh[k] - means[k]) / stds[k]) ** 2 for k in keys)
    urow = fh.iloc[int(dist.idxmin())]
    you_m = {k: float(urow[k]) for k in keys}
    pro_m = ref["forehand_mean"]

    print(f"[compare] user rep forehand: frame {int(urow['contact_frame'])} (t={urow['time_s']}s)")
    print(f"[compare] you {you_m}\n[compare] carlos {pro_m}")

    # --- build the two swing strips, time-aligned at contact ---
    udata = extract_pose.load(user_video)
    rdata = extract_pose.load(Path(ref["video"]))
    uf, uc = _window_frames(user_video, udata, int(urow["contact_frame"]),
                            int(HALF_SEC * udata["fps"]))
    rf, rc = _window_frames(Path(ref["video"]), rdata, ref["representative"]["contact_frame"],
                            int(HALF_SEC * rdata["fps"]))
    us, mid = _resample(uf, uc, N_OUT)
    rs, _ = _resample(rf, rc, N_OUT)

    left0 = _fit(us[0], DISP_H)
    right0 = _fit(rs[0], DISP_H)
    width = left0.shape[1] + right0.shape[1]
    panel = _panel(width, you_m, pro_m)
    out_h = DISP_H + panel.shape[0]

    out_path = config.VIDEOS_OUT / f"compare_{user_video.stem}_vs_{ref_name}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             OUT_FPS, (width, out_h))
    for k in range(N_OUT):
        L = _fit(us[k], DISP_H); R = _fit(rs[k], DISP_H)
        # pad widths to the canvas (in case rounding differs)
        canvas = np.full((out_h, width, 3), 25, np.uint8)
        canvas[0:DISP_H, 0:L.shape[1]] = L
        canvas[0:DISP_H, L.shape[1]:L.shape[1] + R.shape[1]] = R
        is_contact = abs(k - mid) <= 1
        _label(canvas[0:DISP_H, 0:L.shape[1]], "YOU",
               (0, 0, 255) if is_contact else (255, 255, 255))
        _label(canvas[0:DISP_H, L.shape[1]:L.shape[1] + R.shape[1]], "ALCARAZ",
               (0, 0, 255) if is_contact else (255, 255, 255))
        if is_contact:
            cv2.putText(canvas, "CONTACT", (width // 2 - 90, DISP_H - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
        canvas[DISP_H:out_h, :] = panel
        # hold a few extra frames at contact so the eye can catch it
        writer.write(canvas)
        if is_contact:
            for _ in range(6):
                writer.write(canvas)
    writer.release()
    print(f"[compare] wrote -> {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print('usage: python compare.py <user_video> <user_view> <reference_name>')
        sys.exit(1)
    compare(sys.argv[1], sys.argv[2], sys.argv[3])
