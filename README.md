# 🎾 AI Tennis Coach — Forehand / Stroke Technique Analyzer

Turn ordinary phone footage of a tennis session into stroke-technique feedback. The pipeline
tracks your body through every swing, finds the exact moment of racket–ball contact, measures
biomechanical joint angles, and compares them to a pro reference (Carlos Alcaraz) — then
renders annotated clips, a side-by-side comparison, a live coaching window, and a
broadcast-style highlight reel.

Built with **MediaPipe Pose + OpenCV + Python**. Runs on a normal PC (CPU is fine).

![Highlight reel preview](demo/poster.jpg)

▶️ **[Watch the demo reel](demo/forehand_reel.mp4)** — 45s of continuous hitting with a live HUD.

---

## What it does

| Capability | Script | Output |
|---|---|---|
| Split a long session into individual strokes + per-stroke & aggregate stats | `analyze_session.py` | per-stroke CSV, console aggregate, sample clips |
| Analyze a single short clip (one stroke) | `run.py` | annotated + slow-mo clip, angle report |
| Build a pro reference profile from a clip | `make_reference.py` | `data/reference_<name>.json` |
| Side-by-side **you vs a pro**, aligned at contact | `compare.py` | comparison video |
| **Live** coaching window (webcam or file) | `live_coach.py` | real-time skeleton + angle readout |
| Styled **highlight reel** (breaks removed, HUD overlay) | `highlight_reel.py` | shareable 1080² reel |

### What it measures (reliably)
- **Knee bend / leg load**, **trunk lean**, **arm extension** at contact
- Stroke count, forehand/backhand split, and **consistency** (std dev) across a session
- A live, frame-by-frame comparison of those angles against a pro

### What it deliberately does *not* claim — see [Limitations](#limitations).

---

## How it works

```
video ─► MediaPipe Pose ─► contact detection ─► biomechanical angles ─► reports / overlays
         (33 body         (audio "pock" +        (3-point joint
          landmarks,       wrist-speed peak)      angles on metric
          adaptive crop)                          world landmarks)
```

- **Pose** — MediaPipe Tasks `PoseLandmarker` (BlazePose, 33 points). An **adaptive crop**
  follows the player so detection survives court footage where the player is small
  (`src/extract_pose.py`). Landmarks are cached as compact `.npz` arrays so the slow pass
  runs once.
- **Contact detection** — the racket "pock" (audio onset via `librosa`) cross-checked against
  the dominant-wrist speed peak (`src/segment.py`).
- **Angles** — computed on MediaPipe's metric *world* landmarks (hip-centered 3D), which are
  far less perspective-distorted than raw pixels (`src/compute_angles.py`).

---

## Setup

1. **Python 3.10+** and a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (use source .venv/bin/activate on macOS/Linux)
   pip install -r requirements.txt
   ```
2. **ffmpeg** on your PATH (audio/video I/O):
   - Windows: `winget install Gyan.FFmpeg`
   - macOS: `brew install ffmpeg` · Linux: `apt install ffmpeg`
3. **Download the pose model:**
   ```
   python setup_model.py
   ```
4. **Smoke test:**
   ```
   python smoke_test.py path/to/a/photo_of_a_person.jpg
   ```
   Expect: `OK — pose found, 33 landmarks.`

Set your racket hand in `src/config.py` → `DOMINANT_HAND` (`"right"`/`"left"`).

---

## Usage

Drop clips into `videos/raw/`, then:

```bash
# Analyze a whole session (auto-splits into strokes, gives aggregate stats)
python analyze_session.py "videos/raw/your_session.mp4" diagonal

# Build a pro reference from a forehand-only clip
python make_reference.py "videos/raw/pro_clip.mp4" alcaraz

# Side-by-side: you vs the pro, aligned at contact
python compare.py "videos/raw/your_session.mp4" diagonal alcaraz

# Live coaching window (0 = webcam, or pass a file)
python live_coach.py 0

# Styled highlight reel — continuous hitting, breaks removed, HUD overlay
python highlight_reel.py --clip "your_session" --seconds 45
```

If auto contact-detection picks the wrong frame on a short clip, mark it by hand with
`python mark_contact.py <clip>` (`a`/`d` to step, `SPACE` to mark).

### Filming tips (these matter more than the code)
- **Slow-mo: 120 fps minimum, 240 ideal** — contact lasts ~4 ms.
- **Side-on**, square to the swing plane, lens ~waist height, **you large in frame** head-to-toe.
- Plain background, even light.

---

## Limitations

This is an honest, single-camera, body-pose tool. It is great for tracking *your own* changes
over time and spotting gross faults — not lab-grade biomechanics.

- **It tracks your body, not the racket.** Racket-specific cues — **wrist lag**, racket-face
  angle, spin, swing path of the racket head — are *not* measurable without tracking the
  racket itself.
- **One camera + typical frame rates** → front-to-back (depth) metrics are unreliable, and the
  fastest part of the swing is motion-blurred. The slow, gross stuff (knee, trunk, posture) is
  trustworthy; fine, fast mechanics are not.
- Numbers are **directional**, not absolute.

### Roadmap to unlock the rest
- **Racket tracking** (the big one): film side-on at 120–240 fps with bright tape on the racket
  throat → enables real wrist-lag / swing-path measurement.
- **Phase 7:** ball + court tracking (TrackNet + court homography) for shot placement & footwork.

---

## Project layout

```
src/                core pipeline (extract_pose, segment, compute_angles, annotate, report, config)
run.py              single-clip analysis
analyze_session.py  long-footage analysis
make_reference.py   build a pro reference profile
compare.py          you-vs-pro side-by-side
live_coach.py       real-time coaching window
highlight_reel.py   styled highlight reel
setup_model.py      download the pose model
smoke_test.py       verify the install
demo/               showcase reel + poster
```

> Raw footage, rendered outputs, the pose-model weights, and per-session data are
> **git-ignored** (private and/or large). Only the code, a single demo clip, and the
> pro-reference *numbers* are tracked.

## Acknowledgements
- [MediaPipe](https://developers.google.com/mediapipe) for pose estimation.
- Pro reference angles are derived from publicly available footage for **personal,
  non-commercial study only**; no third-party video is redistributed in this repo.

## License
MIT — see `LICENSE`.
