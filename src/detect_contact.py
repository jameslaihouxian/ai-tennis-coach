"""Phase 3 — Contact-moment detection.

Find the frame where racket meets ball. Two signals, combined:

  1. AUDIO TRANSIENT (primary): the racket-ball "pock" is a sharp, loud onset.
     We take the strongest onset and convert its time to a frame index.
  2. WRIST-SPEED PEAK (cross-check): contact happens at/just after peak hand speed.

If the two agree (within a few frames) we trust audio. If they disagree wildly, we
warn and fall back to the wrist-speed peak. You can always override manually with
mark_contact.py.
"""
import sys
from pathlib import Path

import numpy as np

import config
import extract_pose


def _audio_contact_frame(video_path: Path, fps: float):
    """Return (frame_index, confidence_note) from the loudest audio onset, or None."""
    try:
        import librosa
    except ImportError:
        return None, "librosa not installed"
    try:
        y, sr = librosa.load(str(video_path), sr=None, mono=True)
    except Exception as e:  # noqa: BLE001 - video may have no audio track
        return None, f"could not read audio ({e})"
    if y.size == 0:
        return None, "no audio track"

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if onset_env.size == 0 or float(onset_env.max()) == 0.0:
        return None, "no audio onsets found"
    peak_frame_audio = int(np.argmax(onset_env))
    times = librosa.frames_to_time(np.arange(onset_env.size), sr=sr)
    peak_time = float(times[peak_frame_audio])
    return int(round(peak_time * fps)), f"audio peak at {peak_time:.3f}s"


def _wrist_speed_peak(data: dict):
    """Return the frame index of maximum dominant-wrist speed (image coords)."""
    wrist_idx = config.LM[f"{config.DOMINANT_HAND}_wrist"]
    fps = data["fps"]
    norm = data["norm"]  # [N, 33, 4]
    if norm.shape[0] == 0:
        return None
    xs = norm[:, wrist_idx, 0]
    ys = norm[:, wrist_idx, 1]
    # Per-frame displacement -> speed. NaNs (missing pose) become 0 speed.
    dx = np.diff(xs, prepend=xs[0])
    dy = np.diff(ys, prepend=ys[0])
    speed = np.nan_to_num(np.sqrt(dx ** 2 + dy ** 2) * fps, nan=0.0)
    return int(np.argmax(speed))


def detect(video_path: Path, data: dict | None = None) -> dict:
    video_path = Path(video_path)
    if data is None:
        data = extract_pose.load(video_path)
    fps = data["fps"]
    n = data["n_frames"]

    # Manual override (from mark_contact.py) always wins.
    manual_file = config.DATA_DIR / f"{video_path.stem}_contact.txt"
    if manual_file.exists():
        chosen = int(manual_file.read_text().strip())
        print(f"[detect_contact] using MANUAL contact frame {chosen} from {manual_file.name}")
        return {
            "contact_frame": chosen, "method": "manual override",
            "audio_frame": None, "audio_note": "manual", "wrist_frame": None,
            "window": (max(0, chosen - config.IMPACT_WINDOW),
                       min(n - 1, chosen + config.IMPACT_WINDOW)),
        }

    audio_frame, audio_note = _audio_contact_frame(video_path, fps)
    wrist_frame = _wrist_speed_peak(data)

    if audio_frame is not None and 0 <= audio_frame < n:
        chosen, method = audio_frame, "audio"
        if wrist_frame is not None and abs(audio_frame - wrist_frame) > max(5, 0.05 * fps):
            method = "audio (WARNING: disagrees with wrist-speed peak)"
    elif wrist_frame is not None:
        chosen, method = wrist_frame, "wrist-speed (audio unavailable)"
    else:
        chosen, method = n // 2, "fallback: middle frame"

    result = {
        "contact_frame": int(chosen),
        "method": method,
        "audio_frame": audio_frame,
        "audio_note": audio_note,
        "wrist_frame": wrist_frame,
        "window": (max(0, chosen - config.IMPACT_WINDOW),
                   min(n - 1, chosen + config.IMPACT_WINDOW)),
    }
    print(f"[detect_contact] frame {chosen} via {method} "
          f"(audio={audio_frame} [{audio_note}], wrist={wrist_frame})")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python detect_contact.py <video_path>")
        sys.exit(1)
    detect(Path(sys.argv[1]))
