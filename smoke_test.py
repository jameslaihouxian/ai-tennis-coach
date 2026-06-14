"""Phase 0 smoke test — confirm the install works before touching video.

Runs PoseLandmarker on a single image and prints how many of the 33 landmarks were
found. Pass an image of yourself, or run with no args to generate+test a blank image
(which will simply report 'no pose found' but still proves the model loads).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config  # noqa: E402


def main():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not config.POSE_MODEL_PATH.exists():
        print("Model missing. Run:  python setup_model.py")
        sys.exit(1)

    base = mp_python.BaseOptions(model_asset_path=str(config.POSE_MODEL_PATH))
    opts = vision.PoseLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.IMAGE, num_poses=1)
    landmarker = vision.PoseLandmarker.create_from_options(opts)

    if len(sys.argv) > 1:
        img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    else:
        print("(no image given — using a blank frame; expect 'no pose found')")
        img = np.zeros((480, 640, 3), dtype=np.uint8)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img)
    result = landmarker.detect(mp_image)
    landmarker.close()

    if result.pose_landmarks:
        n = len(result.pose_landmarks[0])
        print(f"OK — pose found, {n} landmarks. MediaPipe install works.")
    else:
        print("Model loaded and ran, but no pose found in this image.")
    print("Smoke test complete.")


if __name__ == "__main__":
    main()
