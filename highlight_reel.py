"""Styled highlight reel — a continuous ~45s cut of you PURELY hitting forehands, with a
real-time analysis HUD in the style of the soccer-analysis screenshot, tailored to tennis.

Square 1080x1080:
  * TOP    : your full (uncropped) swing video + live green skeleton + a red CONTACT flash.
  * BOTTOM : three stat cards (orange headers / big numbers) — SWING SPEED, KNEE BEND,
             FORM CHECK — plus a "POSE AT CONTACT" mini-skeleton, a Left/Right JOINT ANGLES
             table, and a SESSION INSIGHT box that aggregates the whole reel.

Design choices driven by feedback:
  * No cropping  -> consistent, non-abrupt framing (full court visible throughout).
  * Breaks removed -> forehands are grouped into continuous "hitting runs" (gaps < BREAK_SEC);
    runs play smoothly end-to-end and the dead time / breaks between them are cut.
  * Real-time playback, no freeze-frames -> smooth, not stuttery.

Honesty: only knee / elbow / trunk drive cues (depth metrics are unreliable on one camera).
"Swing speed" = dominant-wrist WORLD-landmark speed (m/s) x3.6 -> HAND speed estimate, not a
faked racket or ball speed.

Usage:
    python highlight_reel.py
    python highlight_reel.py --clip "Back angle" --seconds 45 --reference alcaraz
"""
import argparse
import json
import shutil
import subprocess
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

# ---- canvas geometry -------------------------------------------------------
CANVAS = 1080
VIDEO_H = 608                 # 16:9 video scaled to 1080 wide
HUD_Y = VIDEO_H              # HUD strip starts here
SRC_W, SRC_H = 1920, 1080

# ---- behaviour -------------------------------------------------------------
BREAK_SEC = 3.0              # gap larger than this between forehands = a break -> cut it out
RUN_MIN_STROKES = 4         # ignore tiny isolated runs (keeps it from feeling choppy)
EDGE_SEC = 0.8              # padding kept before the first / after the last shot in a run
KNEE_TOL = 12              # deg within Alcaraz = "good"

# ---- colours (BGR) ---------------------------------------------------------
ORANGE = (40, 120, 255)
GREY = (150, 150, 150)
HUD_BG = (28, 28, 32)
CARD_BG = (44, 44, 50)
GREEN = (70, 200, 70)
RED = (50, 50, 240)
WHITE = (245, 245, 245)

LM = config.LM


def both_side_angles(world):
    """Elbow / Knee / Hip angle for each side from one frame's world landmarks."""
    out = {}
    for side in ("left", "right"):
        out[side] = {
            "Elbow": compute_angles.angle(world[LM[f"{side}_shoulder"]],
                                          world[LM[f"{side}_elbow"]], world[LM[f"{side}_wrist"]]),
            "Knee": compute_angles.angle(world[LM[f"{side}_hip"]], world[LM[f"{side}_knee"]],
                                         world[LM[f"{side}_ankle"]]),
            "Hip": compute_angles.angle(world[LM[f"{side}_shoulder"]], world[LM[f"{side}_hip"]],
                                        world[LM[f"{side}_knee"]]),
        }
    return out


def draw_mini_skeleton(canvas, norm_row, box):
    bx, by, bw, bh = box
    cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), CARD_BG, -1)
    cv2.putText(canvas, "POSE AT CONTACT", (bx + 8, by + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, ORANGE, 1, cv2.LINE_AA)
    vis = norm_row[:, 3] > 0.3
    xs, ys = norm_row[vis, 0], norm_row[vis, 1]
    if len(xs) < 4:
        return
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = 30
    s = min((bw - 24) / max(x1 - x0, 1e-3), (bh - pad - 16) / max(y1 - y0, 1e-3))
    ox = bx + (bw - (x1 - x0) * s) / 2
    oy = by + pad + (bh - pad - (y1 - y0) * s) / 2

    def pt(i):
        return (int(ox + (norm_row[i, 0] - x0) * s), int(oy + (norm_row[i, 1] - y0) * s))

    for a, b in annotate.CONNECTIONS:
        if norm_row[a, 3] > 0.3 and norm_row[b, 3] > 0.3:
            cv2.line(canvas, pt(a), pt(b), (200, 60, 220), 2, cv2.LINE_AA)
    for i in range(33):
        if norm_row[i, 3] > 0.3:
            cv2.circle(canvas, pt(i), 3, (230, 120, 255), -1, cv2.LINE_AA)


def draw_angle_table(canvas, angles, box):
    x, y, w, h = box
    cv2.rectangle(canvas, (x, y), (x + w, y + h), CARD_BG, -1)
    cv2.putText(canvas, "JOINT ANGLES (deg)", (x + 8, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, ORANGE, 1, cv2.LINE_AA)
    cv2.putText(canvas, "Left", (x + 120, y + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1,
                cv2.LINE_AA)
    cv2.putText(canvas, "Right", (x + 185, y + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1,
                cv2.LINE_AA)
    yy = y + 76
    for r in ("Elbow", "Knee", "Hip"):
        cv2.putText(canvas, r, (x + 10, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{angles['left'][r]:3.0f}", (x + 120, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 230, 170), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{angles['right'][r]:3.0f}", (x + 185, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 230, 170), 1, cv2.LINE_AA)
        yy += 30


def stat_card(canvas, x, y, w, h, header, big, sub, big_color=WHITE, sub_color=GREY):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), CARD_BG, -1)
    cv2.putText(canvas, header, (x + 14, y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.58, ORANGE, 1,
                cv2.LINE_AA)
    cv2.putText(canvas, big, (x + 12, y + 96), cv2.FONT_HERSHEY_DUPLEX, 1.55, big_color, 3,
                cv2.LINE_AA)
    yy = y + 126
    for line in sub:
        cv2.putText(canvas, line, (x + 14, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sub_color, 1,
                    cv2.LINE_AA)
        yy += 24


def draw_insight(canvas, box, lines):
    x, y, w, h = box
    cv2.rectangle(canvas, (x, y), (x + w, y + h), CARD_BG, -1)
    cv2.putText(canvas, "SESSION INSIGHT", (x + 12, y + 26), cv2.FONT_HERSHEY_DUPLEX, 0.58,
                ORANGE, 1, cv2.LINE_AA)
    yy = y + 58
    for text, col in lines:
        cv2.putText(canvas, text, (x + 12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1,
                    cv2.LINE_AA)
        yy += 30


def build_runs(contacts, fps):
    """Group sorted contact frames into continuous hitting runs (gap < BREAK_SEC),
    keeping only runs with >= RUN_MIN_STROKES. Returns list of (lo, hi, [contact_frames])."""
    break_frames = BREAK_SEC * fps
    runs, cur = [], [contacts[0]]
    for c in contacts[1:]:
        if c - cur[-1] > break_frames:
            runs.append(cur); cur = [c]
        else:
            cur.append(c)
    runs.append(cur)
    edge = int(EDGE_SEC * fps)
    out = []
    for r in runs:
        if len(r) >= RUN_MIN_STROKES:
            out.append((max(0, r[0] - edge), r[-1] + edge, r))
    return out


def render(clip_stem, seconds, ref_name):
    raw = config.VIDEOS_RAW
    video_path = next((raw / f"{clip_stem}{e}" for e in (".MOV", ".mp4", ".mov", ".MP4")
                       if (raw / f"{clip_stem}{e}").exists()), None)
    if video_path is None:
        print(f"Could not find a video for '{clip_stem}' in {raw}"); return
    data = extract_pose.load(video_path)
    norm, world = data["norm"], data["world"]
    fps = float(data["fps"])
    N = norm.shape[0]
    wrist = LM[f"{config.DOMINANT_HAND}_wrist"]
    ref = json.loads((config.DATA_DIR / f"reference_{ref_name}.json").read_text())["forehand_mean"]
    ref_knee = ref["knee_flexion"]

    # ---- clean forehands, in time order ------------------------------------
    df = pd.read_csv(config.DATA_DIR / f"{clip_stem}_strokes.csv")
    fh = df[df["type"] == "forehand"].copy()
    fh = fh[(fh["knee_flexion"] > 120) & (fh["knee_flexion"] < 175)]
    fh = fh[fh["contact_frame"].apply(lambda f: 0 <= int(f) < N
                                      and not np.isnan(world[int(f)]).any())]
    fh = fh.sort_values("time_s").reset_index(drop=True)
    if fh.empty:
        print("No clean forehands found."); return
    contacts = [int(c) for c in fh["contact_frame"]]
    runs = build_runs(contacts, fps)
    if not runs:
        print("No continuous hitting runs found."); return

    # per-contact stats (knee, both-side angles, peak hand speed, verdict)
    half = int(EDGE_SEC * fps)
    cstats = {}
    for c in contacts:
        m = compute_angles.metrics_for_frame(world[c])
        spd = 0.0
        for idx in range(max(1, c - half), min(N, c + half)):
            if not np.isnan(world[idx]).any() and not np.isnan(world[idx - 1]).any():
                spd = max(spd, np.linalg.norm(world[idx][wrist] - world[idx - 1][wrist]) * fps * 3.6)
        gap = m["knee_flexion"] - ref_knee
        cstats[c] = {"knee": m["knee_flexion"], "angles": both_side_angles(world[c]),
                     "peak": spd, "solid": gap <= KNEE_TOL}

    # ---- pick runs (chronological) until we have ~`seconds` of footage ------
    target = int(seconds * fps)
    chosen, total = [], 0
    for run in runs:
        chosen.append(run)
        total += run[1] - run[0] + 1
        if total >= target:
            break
    shown_contacts = [c for _, _, cs in chosen for c in cs]
    avg_knee = float(np.mean([cstats[c]["knee"] for c in shown_contacts]))
    n_solid_total = sum(cstats[c]["solid"] for c in shown_contacts)
    print(f"[reel] {video_path.name}: {len(fh)} clean forehands -> {len(runs)} hitting runs; "
          f"using {len(chosen)} runs / {len(shown_contacts)} forehands "
          f"(~{total / fps:.0f}s). avg knee {avg_knee:.0f} vs Alcaraz {ref_knee:.0f}.")

    out_path = config.VIDEOS_OUT / f"highlight_reel_{clip_stem}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (CANVAS, CANVAS))
    cap = cv2.VideoCapture(str(video_path))

    # layout boxes
    card_w, card_h, card_y, pad = (CANVAS - 4 * 14) // 3, 168, HUD_Y + 12, 14
    card_x = [pad, pad * 2 + card_w, pad * 3 + card_w * 2]
    pose_box = (14, card_y + card_h + 12, 190, 250)
    table_box = (220, card_y + card_h + 12, 250, 250)
    insight_box = (488, card_y + card_h + 12, CANVAS - 488 - 14, 250)

    shown = 0           # forehands passed so far in the reel
    solid_run = 0       # well-loaded ones so far
    written = 0
    for run_lo, run_hi, run_cs in chosen:
        if written >= target:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, run_lo)
        ci = 0          # index into run_cs of the next upcoming contact
        cur = cstats[run_cs[0]]
        for idx in range(run_lo, run_hi + 1):
            if written >= target:
                break
            ok, frame = cap.read()
            if not ok:
                break
            # advance the "current stroke" as we pass each contact
            while ci < len(run_cs) and idx >= run_cs[ci]:
                cur = cstats[run_cs[ci]]
                shown += 1
                solid_run += int(cur["solid"])
                ci += 1
            if not np.isnan(norm[idx]).any():
                annotate._draw_skeleton(frame, norm[idx], SRC_W, SRC_H)
            vid = cv2.resize(frame, (CANVAS, VIDEO_H))

            canvas = np.full((CANVAS, CANVAS, 3), HUD_BG, np.uint8)
            canvas[:VIDEO_H] = vid

            near_contact = any(abs(idx - c) <= 2 for c in run_cs)
            if near_contact:
                cv2.rectangle(canvas, (0, 0), (CANVAS - 1, VIDEO_H - 1), RED, 8)
                cv2.putText(canvas, "CONTACT", (CANVAS // 2 - 95, 50),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, RED, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"FOREHAND {shown}", (16, 34), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                        WHITE, 2, cv2.LINE_AA)

            # live hand speed
            cur_spd = 0.0
            if idx > 0 and not np.isnan(world[idx]).any() and not np.isnan(world[idx - 1]).any():
                cur_spd = np.linalg.norm(world[idx][wrist] - world[idx - 1][wrist]) * fps * 3.6

            knee, gap = cur["knee"], cur["knee"] - ref_knee
            knee_col = RED if gap > KNEE_TOL else GREEN
            verdict, vcol = ("BEND KNEES", RED) if gap > KNEE_TOL else ("SOLID", GREEN)

            stat_card(canvas, card_x[0], card_y, card_w, card_h, "SWING SPEED",
                      f"{cur['peak']:.0f} KM/H",
                      [f"LIVE: {cur_spd:.0f} KM/H", "(hand speed, est)"])
            stat_card(canvas, card_x[1], card_y, card_w, card_h, "KNEE BEND",
                      f"{knee:.0f} deg",
                      [f"ALCARAZ: {ref_knee:.0f} deg",
                       "BEND MORE" if gap > KNEE_TOL else "good leg load"],
                      big_color=knee_col, sub_color=(RED if gap > KNEE_TOL else GREEN))
            stat_card(canvas, card_x[2], card_y, card_w, card_h, "FORM CHECK", verdict,
                      ["vs ALCARAZ", "forehand"], big_color=vcol)

            draw_mini_skeleton(canvas, norm[run_cs[max(0, ci - 1)]], pose_box)
            draw_angle_table(canvas, cur["angles"], table_box)
            draw_insight(canvas, insight_box, [
                (f"Avg knee {avg_knee:.0f} deg  vs Alcaraz {ref_knee:.0f} deg", WHITE),
                ("You stand too tall on most forehands.", (170, 200, 255)),
                ("Sit lower / load the legs for power.", (170, 200, 255)),
                (f"Well-loaded so far: {solid_run}/{max(shown,1)} reps",
                 GREEN if solid_run else GREY),
            ])

            writer.write(canvas)
            written += 1

    cap.release()
    writer.release()
    print(f"[reel] {written} frames ({written / fps:.1f}s) -> {out_path}")
    _to_h264(out_path, fps)


def _to_h264(path: Path, fps: float):
    """Re-encode the bulky mp4v output to small, universally-playable H.264 (if ffmpeg
    is on PATH). No-op fallback keeps the mp4v file if ffmpeg is unavailable."""
    if shutil.which("ffmpeg") is None:
        print("[reel] ffmpeg not found; leaving mp4v file as-is.")
        return
    tmp = path.with_name("_h264_tmp.mp4")
    try:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-r", f"{fps:.4f}", "-i", str(path),
                        "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(path)
        print(f"[reel] re-encoded to H.264 ({path.stat().st_size // (1024*1024)} MB).")
    except (subprocess.CalledProcessError, OSError) as e:
        if tmp.exists():
            tmp.unlink()
        print(f"[reel] H.264 re-encode skipped ({e}); kept mp4v file.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="Back angle", help="strokes-CSV / video filename stem")
    ap.add_argument("--seconds", type=float, default=45, help="approx reel length")
    ap.add_argument("--reference", default="alcaraz")
    a = ap.parse_args()
    render(a.clip, a.seconds, a.reference)
