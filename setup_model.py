"""Phase 0 — download the MediaPipe heavy pose model into models/."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import config  # noqa: E402


def main():
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.POSE_MODEL_PATH
    if dest.exists():
        print(f"already present: {dest} ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"downloading {dest.name} ...\n  {config.POSE_MODEL_URL}")
    urllib.request.urlretrieve(config.POSE_MODEL_URL, dest)
    print(f"saved -> {dest} ({dest.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
