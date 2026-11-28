
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from config import VIDEO_DIR
from modules.motion_detection import MotionDetector


def main():

    print("\n========== MOTION DETECTION ==========")

    video_path = VIDEO_DIR / "videos.mp4"

    detector = MotionDetector(
        history=500,
        var_threshold=25,
        detect_shadows=False,
        min_contour_area=500
    )

    print("MOG2 Background Subtraction initialized.")
    print("Lucas-Kanade Optical Flow initialized.")

    # Process one frame separately for inspection
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open test video.")

    ret, frame = cap.read()

    if not ret:
        cap.release()
        raise RuntimeError("Unable to read video frame.")

    frame_results = detector.process_frame(frame)

    print("\nSingle Frame Results:")

    print(
        "Moving Regions:",
        frame_results["statistics"]["moving_regions"]
    )

    print(
        "Motion Area:",
        frame_results["statistics"]["total_motion_area"]
    )

    print(
        "Optical Flow Points:",
        frame_results["tracked_points"]
    )

    cv2.imshow(
        "Original Frame",
        frame
    )

    cv2.imshow(
        "Foreground Mask",
        frame_results["foreground_mask"]
    )

    cv2.imshow(
        "Motion Detection",
        frame_results["motion_output"]
    )

    cv2.imshow(
        "Optical Flow",
        frame_results["optical_flow_output"]
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    cap.release()

    # Process complete video with fresh model
    detector = MotionDetector(
        history=500,
        var_threshold=25,
        detect_shadows=False,
        min_contour_area=500
    )

    print("\nProcessing complete video...")

    results = detector.process_video(
        video_path,
        frame_skip=2
    )

    print("\nMotion Detection Statistics:")

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nMOTION DETECTION COMPLETED.")


if __name__ == "__main__":
    main()
