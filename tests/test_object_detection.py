
import sys
from pathlib import Path

# Ensure project root is available for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import IMAGE_DIR
from modules.image_processing import image_processor
from modules.object_detection import get_object_detector


def main():

    print("\n========== YOLO OBJECT DETECTION ==========")

    # Load sample image
    image_path = IMAGE_DIR / "image.jpg"

    image = image_processor.load_image(image_path)

    # Initialize YOLO
    detector = get_object_detector()

    print("\nYOLO Model Loaded Successfully.")

    # Detect objects
    results = detector.detect_image(
        image,
        confidence=0.40
    )

    detections = results["detections"]

    print("\nDetection Statistics:")

    for key, value in results["statistics"].items():
        print(f"{key}: {value}")

    print("\nIndividual Object Detections:")

    for index, item in enumerate(detections, start=1):

        print(
            f"{index}. "
            f'{item["class_name"]} | '
            f'Confidence: {item["confidence"]} | '
            f'Bounding Box: '
            f'({item["x1"]}, {item["y1"]}, '
            f'{item["x2"]}, {item["y2"]})'
        )

    # Save annotated image
    image_path = detector.save_image_result(
        results["annotated_image"],
        "yolo_object_detection.jpg"
    )

    # Save CSV report
    report_path = detector.save_report(
        detections,
        "yolo_object_detection_report.csv"
    )

    print("\nAnnotated Image:", image_path)
    print("Detection Report:", report_path)

    print("\nYOLO OBJECT DETECTION COMPLETED.")


if __name__ == "__main__":
    main()
