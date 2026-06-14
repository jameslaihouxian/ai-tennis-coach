"""Live (or near-live) forehand coach.

Shows a window with your skeleton, a live readout of the *trustworthy* angles vs your
reference (Alcaraz), and freezes a "LAST SHOT" comparison each time it detects a swing.
Only elbow / knee / trunk drive cues — the depth-based metrics are unreliable on one camera.

Run modes:
    python live_coach.py 0                      # webcam #0, live window  (use beside the court)
    python live_coach.py "videos/raw/clip.mp4"  # play a file through it, live window
    python live_coach.py "clip.mp4" --record videos/output/live_demo.mp4   # headless test, no window

Keys (window mode): q = quit.
Tuning: --contact N  (wrist-speed threshold for shot detection; raise if it false-triggers).
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import annotate         # noqa: E402
import compute_angles   # noqa: E402
import config           # noqa: E402

CUE_METRICS = {"elbow_angle": ("Elbow", 20), "knee_flexion": ("Knee bend", 12),
               "trunk_lean_deg": ("Trunk lean", 10)}


def load_reference(name):
    p = config.DATA_DIR / f"reference_{name}.json"
    if p.exists():
        return json.loads(p.read_text())["forehand_mean"]
    print(f"(no reference_{name}.json — cues will use config IDEAL_RANGES midpoints)")
    fr = config.IDEAL_RANGES["forehand"]
    return {k: (v[0] + v[1]) / 2 for k, v in fr.items()}


def landmarker():
    base = mp_python.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH))
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.5))


def cue_text(metric, you, ref):
    d = you - ref
    name, tol = CUE_METRICS[metric]
    if metric == "knee_flexion":
        if d > tol:
            return f"{name}: {you:.0f}  -> BEND MORE (target {ref:.0f})", (0, 165, 255)
        return f"{name}: {you:.0f}  OK (target {ref:.0f})", (0, 200, 0)
    ok = abs(d) < tol
    return f"{name}: {you:.0f} vs {ref:.0f}  {'OK' if ok else 'differs'}", \
           ((0, 200, 0) if ok else (0, 165, 255))


def draw_hud(frame, metrics, ref, last_shot):
    h, w = frame.shape[:2]
    # translucent strip on the left for live readout
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (430, 150), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, "LIVE", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255), 2, cv2.LINE_AA)
    y = 58
    for m in CUE_METRICS:
        if m in metrics:
            txt, col = cue_text(m, metrics[m], ref[m])
            cv2.putText(frame, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            y += 30
    # last-shot freeze panel on the right
    if last_shot:
        ov = frame.copy()
        cv2.rectangle(ov, (w - 470, 0), (w, 180), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, "LAST SHOT", (w - 458, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255), 2, cv2.LINE_AA)
        yy = 58
        for m in CUE_METRICS:
            txt, col = cue_text(m, last_shot[m], ref[m])
            cv2.putText(frame, txt, (w - 458, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2,
                        cv2.LINE_AA)
            yy += 30


def run(source, ref_name="alcaraz", record=None, mirror=True, contact_thresh=1.6):
    ref = load_reference(ref_name)
    lmk = landmarker()
    cam_index = source.isdigit() if isinstance(source, str) else False
    cap = cv2.VideoCapture(int(source) if cam_index else str(source))
    if not cap.isOpened():
        print(f"Could not open source: {source}"); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    do_window = record is None

    writer = None
    wrist_idx = config.LM[f"{config.DOMINANT_HAND}_wrist"]
    speed_hist = deque(maxlen=7)
    last_wrist = None
    last_shot, last_shot_until = None, 0.0
    last_contact_t = -10.0
    t0 = time.time()
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror and cam_index:
            frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        metrics = {}
        if res.pose_landmarks:
            norm = np.array([[l.x, l.y, l.z, l.visibility] for l in res.pose_landmarks[0]],
                            np.float32)
            world = np.array([[l.x, l.y, l.z] for l in res.pose_world_landmarks[0]], np.float32)
            annotate._draw_skeleton(frame, norm, w, h)
            metrics = compute_angles.metrics_for_frame(world)

            # live contact detection: spike in dominant-wrist speed (normalized units/sec)
            wx, wy = norm[wrist_idx, 0], norm[wrist_idx, 1]
            if last_wrist is not None:
                spd = np.hypot(wx - last_wrist[0], wy - last_wrist[1]) * fps
                speed_hist.append(spd)
            last_wrist = (wx, wy)
            now = (frame_no / fps) if not cam_index else (time.time() - t0)
            if (len(speed_hist) == speed_hist.maxlen and speed_hist[3] == max(speed_hist)
                    and speed_hist[3] > contact_thresh and now - last_contact_t > 0.8):
                last_shot = dict(metrics)
                last_shot_until = now + 4.0
                last_contact_t = now
                print(f"[shot] t={now:.1f}s  knee {metrics['knee_flexion']:.0f} "
                      f"(target {ref['knee_flexion']:.0f})  elbow {metrics['elbow_angle']:.0f}")

        now = (frame_no / fps) if not cam_index else (time.time() - t0)
        draw_hud(frame, metrics, ref, last_shot if now < last_shot_until else None)

        if do_window:
            cv2.imshow("Tennis Live Coach (q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
        else:
            if writer is None:
                writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
            writer.write(frame)
        frame_no += 1

    cap.release()
    lmk.close()
    if writer:
        writer.release()
        print(f"[live_coach] recorded -> {record}")
    if do_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="webcam index (e.g. 0) or a video path")
    ap.add_argument("--reference", default="alcaraz")
    ap.add_argument("--record", default=None, help="write to this mp4 instead of a window")
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--contact", type=float, default=1.6, help="shot-detection speed threshold")
    a = ap.parse_args()
    run(a.source, a.reference, a.record, not a.no_mirror, a.contact)
