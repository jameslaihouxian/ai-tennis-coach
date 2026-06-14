"""Phase 2 — Pose extraction.

Runs MediaPipe Tasks PoseLandmarker over a video in VIDEO mode and caches per-frame
landmarks to data/<clip>_landmarks.npz so the slow step runs once.

Cache layout (compact NumPy arrays; scales to 100k+ frames):
  norm  : float32 [N, 33, 4]  normalized image landmarks x,y,z,visibility (for drawing)
  world : float32 [N, 33, 3]  metric 3D landmarks x,y,z in metres, hip-centred (for angles)
Frames where no pose was found are stored as all-NaN rows. Use frame_has_pose().
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config


def frame_has_pose(world_row) -> bool:
    """True if this frame's world landmarks are present (not the all-NaN sentinel)."""
    return not bool(np.isnan(world_row).any())


def _build_landmarker():
    if not config.POSE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pose model not found at {config.POSE_MODEL_PATH}.\n"
            "Run:  python setup_model.py   (downloads the configured pose model)"
        )
    base = mp_python.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH))
    # IMAGE mode: we detect each frame independently so the moving crop can change
    # freely frame-to-frame (VIDEO mode's internal ROI tracking fights our crop).
    options = vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _clamp_box(x, y, w, h, W, H):
    """Clamp a pixel box to frame bounds; returns ints (x, y, w, h)."""
    w = min(int(round(w)), W)
    h = min(int(round(h)), H)
    x = int(round(min(max(0, x), W - w)))
    y = int(round(min(max(0, y), H - h)))
    return x, y, w, h


def _player_box_from_norm(norm_full, W, H):
    """Bounding box (px) of visible landmarks, given full-frame-normalized landmarks."""
    vis = norm_full[:, 3] > 0.3
    pts = norm_full[vis] if vis.sum() >= 8 else norm_full
    xs = pts[:, 0] * W
    ys = pts[:, 1] * H
    return xs.min(), ys.min(), xs.max(), ys.max()


def _next_crop(bx, by, bx2, by2, W, H):
    """Padded crop around a player bbox, enforcing minimum size, clamped to frame."""
    cw = max((bx2 - bx) * config.CROP_PAD, config.CROP_MIN_W)
    ch = max((by2 - by) * config.CROP_PAD, config.CROP_MIN_H)
    cx = (bx + bx2) / 2
    cy = (by + by2) / 2
    return _clamp_box(cx - cw / 2, cy - ch / 2, cw, ch, W, H)


def extract(video_path: Path) -> dict:
    """Process a video, return a dict and write it to data/<clip>_landmarks.npz."""
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    landmarker = _build_landmarker()
    norm_list, world_list = [], []
    nan_norm = np.full((33, 4), np.nan, np.float32)
    nan_world = np.full((33, 3), np.nan, np.float32)
    idx = 0
    detected = 0
    # Moving crop state: (x, y, w, h) in full-res px, or None for full frame.
    seed = config.crop_for(video_path.stem)
    box = tuple(seed) if (config.AUTO_CROP and seed) else None
    print(f"[extract_pose] {video_path.name}: {fps:.2f} fps, {width}x{height}, ~{total} frames"
          f"  (auto_crop={config.AUTO_CROP})")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if config.AUTO_CROP and box is not None:
            x0, y0, cw, ch = box
        else:
            x0, y0, cw, ch = 0, 0, width, height
        crop_bgr = frame_bgr[y0:y0 + ch, x0:x0 + cw]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
        result = landmarker.detect(mp_image)

        if result.pose_landmarks:
            # Remap crop-local normalized coords back to FULL-frame normalized coords.
            nf = np.array([[(x0 + lm.x * cw) / width, (y0 + lm.y * ch) / height,
                            lm.z, lm.visibility] for lm in result.pose_landmarks[0]],
                          np.float32)
            norm_list.append(nf)
            world_list.append(np.array(
                [[lm.x, lm.y, lm.z] for lm in result.pose_world_landmarks[0]], np.float32)
                if result.pose_world_landmarks else nan_world.copy())
            detected += 1
            if config.AUTO_CROP:
                bx, by, bx2, by2 = _player_box_from_norm(nf, width, height)
                box = _next_crop(bx, by, bx2, by2, width, height)
        else:
            norm_list.append(nan_norm.copy())
            world_list.append(nan_world.copy())
            if config.AUTO_CROP:
                # Lost the player: re-acquire in the known-good seed region if one is
                # configured (much stronger than full frame); otherwise widen toward full.
                if seed:
                    box = tuple(seed)
                elif box is not None:
                    x, y, w, h = box
                    g = config.CROP_REACQUIRE_GROW
                    nb = _clamp_box(x - w * (g - 1) / 2, y - h * (g - 1) / 2,
                                    w * g, h * g, width, height)
                    box = None if (nb[2] >= width and nb[3] >= height) else nb

        idx += 1
        if idx % 300 == 0:
            pct = f" ({100*idx/total:.0f}%)" if total else ""
            print(f"  ...{idx} frames{pct}, pose in {detected}")

    cap.release()
    landmarker.close()

    norm = np.stack(norm_list) if norm_list else np.zeros((0, 33, 4), np.float32)
    world = np.stack(world_list) if world_list else np.zeros((0, 33, 3), np.float32)
    detected = int(np.sum(~np.isnan(world[:, 0, 0]))) if idx else 0
    print(f"[extract_pose] done: {idx} frames, pose found in {detected}")

    out_path = config.DATA_DIR / f"{video_path.stem}_landmarks.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, norm=norm, world=world,
                        fps=fps, width=width, height=height, n_frames=idx,
                        video=str(video_path))
    print(f"[extract_pose] saved -> {out_path} ({out_path.stat().st_size/1e6:.0f} MB)")
    return {"video": str(video_path), "fps": fps, "width": width, "height": height,
            "n_frames": idx, "norm": norm, "world": world}


def load(video_path: Path) -> dict:
    """Load cached landmarks for a clip, or extract if missing."""
    video_path = Path(video_path)
    cache = config.DATA_DIR / f"{video_path.stem}_landmarks.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {"video": str(z["video"]), "fps": float(z["fps"]),
                "width": int(z["width"]), "height": int(z["height"]),
                "n_frames": int(z["n_frames"]), "norm": z["norm"], "world": z["world"]}
    return extract(video_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python extract_pose.py <video_path>")
        sys.exit(1)
    extract(Path(sys.argv[1]))
