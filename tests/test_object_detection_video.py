
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import VIDEO_DIR
from modules.object_detection import get_object_detector


def main():

    print("\n========== YOLO VIDEO DETECTION ==========")

    video_path = VIDEO_DIR / "videos.mp4"

    detector = get_object_detector()

    print("Processing video:", video_path)

    results = detector.detect_video(
        video_path,
        confidence=0.40,
        frame_skip=2
    )

    print("\nVideo Detection Statistics:")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nVIDEO OBJECT DETECTION COMPLETED.")


if __name__ == "__main__":
    main()
