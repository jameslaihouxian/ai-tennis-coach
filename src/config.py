"""Central configuration: paths, the pose model, and per-stroke 'ideal' angle ranges.

Edit the IDEAL_RANGES if your coach gives you targets, or replace them with values
measured from a pro reference clip (see report.py / README Phase 6).
All angle ranges are APPROXIMATE general guidance, not gospel.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (everything is relative to the project root so it works from anywhere)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEOS_RAW = PROJECT_ROOT / "videos" / "raw"
VIDEOS_OUT = PROJECT_ROOT / "videos" / "output"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

SESSIONS_CSV = DATA_DIR / "sessions.csv"

# ---------------------------------------------------------------------------
# Pose model variant. "heavy" = most accurate (use for short single-stroke clips),
# "full" = ~2-3x faster on CPU (use for long 10-min session scans), "lite" = fastest.
# At 30fps and for diagonal/back views, "full" is the sweet spot for long footage.
# ---------------------------------------------------------------------------
MODEL_VARIANT = "full"  # "lite" | "full" | "heavy"

_MODEL_URL_TMPL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)
POSE_MODEL_PATH = MODELS_DIR / f"pose_landmarker_{MODEL_VARIANT}.task"
POSE_MODEL_URL = _MODEL_URL_TMPL.format(v=MODEL_VARIANT)

# ---------------------------------------------------------------------------
# Handedness: which hand holds the racket. Affects which wrist/elbow we read.
# ---------------------------------------------------------------------------
DOMINANT_HAND = "right"  # "right" or "left"

# ---------------------------------------------------------------------------
# Auto-crop — court footage shows the player small in frame, which wrecks pose
# detection (4% full-frame vs ~96% cropped). We follow the player with a moving
# crop so they stay large. Angles use world landmarks and are unaffected by crop.
# ---------------------------------------------------------------------------
AUTO_CROP = True
# Optional manual seed/fallback crop in full-res pixels (x, y, w, h), or None.
# Set this to roughly your play area for a fast, reliable initial lock, and as the
# region to search when tracking is lost. Strongly recommended for wide/diagonal views.
CROP = None                # default seed crop when a clip isn't in CROPS (None = full frame)
# Per-clip seed crops keyed by the video filename stem (without extension). Set this once
# per clip by eyeballing the play area in the footage. Takes precedence over CROP.
CROPS = {
    "Diagonal Angle-001": (760, 320, 940, 760),
    "Back angle": None,     # near player is large & central -> full frame seeds fine
}
CROP_PAD = 1.7              # expand the detected player's bbox by this for the working crop
CROP_MIN_W = 480           # never crop tighter than this (px) — keeps context for tracking
CROP_MIN_H = 680
CROP_REACQUIRE_GROW = 1.7  # grow the search box by this each frame while the player is lost


def crop_for(stem: str):
    """Seed/fallback crop for a clip: per-clip CROPS entry if present, else CROP."""
    return CROPS[stem] if stem in CROPS else CROP

# ---------------------------------------------------------------------------
# MediaPipe Pose landmark indices (BlazePose 33-point model).
# Reference: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
# ---------------------------------------------------------------------------
LM = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_foot_index": 31, "right_foot_index": 32,
}

# ---------------------------------------------------------------------------
# Approximate 'ideal' angle ranges at contact, per stroke (degrees).
# Used only to colour-flag the report. Tune to taste.
# ---------------------------------------------------------------------------
IDEAL_RANGES = {
    "forehand": {
        "elbow_angle":      (110, 160),   # slightly bent, not locked
        "knee_flexion":     (140, 170),   # some bend, driving up
        "trunk_lean_deg":   (0, 20),      # near-upright, slight forward
        "x_factor_deg":     (25, 50),     # hip-shoulder separation
    },
    "backhand": {
        "elbow_angle":      (150, 180),   # one-hander wants extension
        "knee_flexion":     (135, 170),
        "trunk_lean_deg":   (0, 20),
        "x_factor_deg":     (20, 45),
    },
    "serve": {
        "elbow_angle":      (160, 180),   # full extension at contact
        "knee_flexion":     (160, 180),   # legs extended after drive
        "trunk_lean_deg":   (0, 25),
        "x_factor_deg":     (20, 50),
    },
}

# Frames on each side of contact to include in the slow-mo "impact window".
IMPACT_WINDOW = 8
# How much to slow the impact window in the annotated output (e.g. 4 = 1/4 speed).
SLOWMO_FACTOR = 4

# ---------------------------------------------------------------------------
# Long-footage segmentation (analyze_session.py). A "stroke" is a peak in
# dominant-wrist speed; we then snap the contact frame to the nearest audio onset.
# ---------------------------------------------------------------------------
# Minimum time between two detected strokes (s). Rally groundstrokes are ~1.5-3s apart;
# 0.7 is a safe lower bound that avoids splitting one swing into two.
STROKE_MIN_GAP_SEC = 1.3
# A wrist-speed peak must exceed this percentile of all frames' speed to count as a swing.
# Raise toward 90 if you get false positives (idle motion); lower if real strokes are missed.
STROKE_SPEED_PERCENTILE = 80
# Half-window (s) of frames kept around each detected stroke for analysis / slow-mo.
STROKE_WINDOW_SEC = 1.0
# How close (s) an audio onset must be to the wrist-speed peak to refine the contact frame.
AUDIO_SNAP_TOL_SEC = 0.25

# FH/BH classification: side of the body the dominant wrist is on at contact.
# If your detected forehands/backhands come out swapped for a given clip, flip this.
FOREHAND_ON_WRIST_POSITIVE_X = True
# Per-clip overrides (filename stem -> bool), since the +x side depends on camera angle.
FH_POSITIVE_X = {
    "Diagonal Angle-001": False,   # diagonal view: labels were inverted -> flip
    "Back angle": True,            # back view: labels were correct
}


def fh_positive_for(stem: str) -> bool:
    """FH/BH side mapping for a clip: per-clip FH_POSITIVE_X if present, else default."""
    return FH_POSITIVE_X[stem] if stem in FH_POSITIVE_X else FOREHAND_ON_WRIST_POSITIVE_X

# Annotated slow-mo clips are rendered for a sample of detected strokes (numbers are
# always computed for ALL of them). Set RENDER_ALL_STROKES=True to render every one.
RENDER_SAMPLE = 8
RENDER_ALL_STROKES = False
