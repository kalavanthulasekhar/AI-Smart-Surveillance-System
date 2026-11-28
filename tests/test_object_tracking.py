
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from config import VIDEO_DIR, PROCESSED_IMAGE_DIR
from modules.object_tracking import ObjectTracker


def main():
    video_path = VIDEO_DIR / "videos.mp4"

    if not video_path.exists():
        raise FileNotFoundError(
            f"Test video not found: {video_path}"
        )

    print("\n========== OBJECT TRACKING TEST ==========")

    # ----------------------------------------
    # TEST 1: Single-frame tracking
    # ----------------------------------------
    print("\nTEST 1: Single Frame Tracking")

    detector = ObjectTracker()

    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError("Could not read the test video.")

    frame = detector.resize_frame(frame)

    annotated, detections = detector.track_frame(frame)

    print("Detections with tracking IDs:", len(detections))

    for item in detections:
        print(
            f"ID: {item['track_id']} | "
            f"Class: {item['class_name']} | "
            f"Confidence: {item['confidence']:.3f}"
        )

    PROCESSED_IMAGE_DIR.mkdir(
        parents=True, exist_ok=True
    )

    sample_path = (
        PROCESSED_IMAGE_DIR
        / "object_tracking_sample.jpg"
    )

    cv2.imwrite(str(sample_path), annotated)

    print("Sample image saved:", sample_path)

    # ----------------------------------------
    # TEST 2: Complete video tracking
    # ----------------------------------------
    print("\nTEST 2: Complete Video Tracking")

    # Use a fresh tracker for a clean video session.
    tracker = ObjectTracker()

    results = tracker.process_video(
        video_path,
        frame_skip=2,
    )

    print("\n========== TRACKING STATISTICS ==========")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\n========== UNIQUE OBJECT COUNTS ==========")

    for class_name, count in results["class_counts"].items():
        print(f"{class_name}: {count}")

    print("\nOBJECT TRACKING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
