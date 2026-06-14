"""Phase 4 — Biomechanical angle / metric computation.

Works on the metric 3D 'world' landmarks (hip-centred, in metres) which are far less
distorted by camera perspective than raw image coordinates.
"""
import numpy as np

import config

LM = config.LM


def angle(a, b, c) -> float:
    """Interior angle ABC in degrees, at vertex b, from three (x,y,z) points."""
    a, b, c = map(np.asarray, (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _line_angle_to_vertical(p_top, p_bottom) -> float:
    """Angle (deg) of the segment p_bottom->p_top away from the vertical (y) axis."""
    v = np.asarray(p_top) - np.asarray(p_bottom)
    vertical = np.array([0.0, -1.0, 0.0])  # MediaPipe y grows downward
    cos = np.dot(v, vertical) / (np.linalg.norm(v) * np.linalg.norm(vertical) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _x_factor(world) -> float:
    """Hip-shoulder separation: angle between the shoulder line and hip line on the
    transverse (x-z) plane."""
    ls = np.array(world[LM["left_shoulder"]]); rs = np.array(world[LM["right_shoulder"]])
    lh = np.array(world[LM["left_hip"]]);      rh = np.array(world[LM["right_hip"]])
    shoulder_vec = (ls - rs)[[0, 2]]   # x,z only (top-down view)
    hip_vec = (lh - rh)[[0, 2]]
    cos = np.dot(shoulder_vec, hip_vec) / (
        np.linalg.norm(shoulder_vec) * np.linalg.norm(hip_vec) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def metrics_for_frame(world) -> dict:
    """Compute all coaching metrics from one frame's world landmarks (list of [x,y,z])."""
    h = config.DOMINANT_HAND
    elbow = angle(world[LM[f"{h}_shoulder"]], world[LM[f"{h}_elbow"]], world[LM[f"{h}_wrist"]])
    knee = angle(world[LM[f"{h}_hip"]], world[LM[f"{h}_knee"]], world[LM[f"{h}_ankle"]])

    # Trunk = midpoint of shoulders relative to midpoint of hips.
    sh_mid = (np.array(world[LM["left_shoulder"]]) + np.array(world[LM["right_shoulder"]])) / 2
    hip_mid = (np.array(world[LM["left_hip"]]) + np.array(world[LM["right_hip"]])) / 2
    trunk_lean = _line_angle_to_vertical(sh_mid, hip_mid)

    # Contact-point "in front": forward (z) distance of dominant wrist ahead of hip mid.
    wrist = np.array(world[LM[f"{h}_wrist"]])
    contact_forward = float(hip_mid[2] - wrist[2])  # +ve = wrist ahead of body

    return {
        "elbow_angle": round(elbow, 1),
        "knee_flexion": round(knee, 1),
        "trunk_lean_deg": round(trunk_lean, 1),
        "x_factor_deg": round(_x_factor(world), 1),
        "contact_forward_m": round(contact_forward, 3),
    }


def metrics_at_contact(data: dict, contact_frame: int) -> dict:
    """Pick the contact frame (or nearest frame that has pose) and compute metrics."""
    world = data["world"]
    n = world.shape[0]
    for offset in range(0, max(n, 1)):
        for cand in (contact_frame + offset, contact_frame - offset):
            if 0 <= cand < n and not np.isnan(world[cand]).any():
                m = metrics_for_frame(world[cand])
                m["_used_frame"] = cand
                return m
    return {}


def classify_forehand_backhand(world, fh_positive_x: bool | None = None) -> str:
    """Guess 'forehand'/'backhand' from which side of the body's midline the dominant
    wrist sits at contact. Camera-fixed within a clip; pass fh_positive_x per clip
    (or set config.FH_POSITIVE_X) since the +x side depends on the camera angle."""
    if fh_positive_x is None:
        fh_positive_x = config.FOREHAND_ON_WRIST_POSITIVE_X
    h = config.DOMINANT_HAND
    body_mid_x = float(np.mean([
        world[LM["left_shoulder"]][0], world[LM["right_shoulder"]][0],
        world[LM["left_hip"]][0], world[LM["right_hip"]][0],
    ]))
    wrist_x = float(world[LM[f"{h}_wrist"]][0])
    on_positive = (wrist_x - body_mid_x) > 0
    if not fh_positive_x:
        on_positive = not on_positive
    return "forehand" if on_positive else "backhand"


def flag(stroke: str, metrics: dict) -> dict:
    """Compare metrics to IDEAL_RANGES; return {metric: 'ok'|'low'|'high'|'-'}."""
    ranges = config.IDEAL_RANGES.get(stroke, {})
    out = {}
    for key, (lo, hi) in ranges.items():
        v = metrics.get(key)
        if v is None:
            out[key] = "-"
        elif v < lo:
            out[key] = "low"
        elif v > hi:
            out[key] = "high"
        else:
            out[key] = "ok"
    return out
