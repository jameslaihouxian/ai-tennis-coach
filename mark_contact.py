"""Phase 3 fallback — manually mark the contact frame.

Opens the clip in a window. Controls:
    d / right-arrow : next frame
    a / left-arrow  : previous frame
    SPACE / s       : mark CURRENT frame as contact and save
    q / ESC         : quit without saving

Saves the chosen frame to data/<clip>_contact.txt, which run.py / detect_contact
will prefer if present.
"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print("usage: python mark_contact.py <video_path>")
        sys.exit(1)
    video_path = Path(sys.argv[1])
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    print("controls: a/d step, SPACE mark, q quit")
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            idx = max(0, idx - 1)
            continue
        cv2.putText(frame, f"frame {idx}/{n-1}  (a/d step, SPACE=mark, q=quit)",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("mark contact", frame)
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("d"), 83):
            idx = min(n - 1, idx + 1)
        elif key in (ord("a"), 81):
            idx = max(0, idx - 1)
        elif key in (ord(" "), ord("s")):
            out = config.DATA_DIR / f"{video_path.stem}_contact.txt"
            out.write_text(str(idx))
            print(f"saved contact frame {idx} -> {out}")
            break
        elif key in (ord("q"), 27):
            print("quit without saving")
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
