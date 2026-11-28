
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import IMAGE_DIR, VIDEO_DIR
from modules.ocr_engine import OCRProcessor


def main():
    print("\n========== OCR MODULE TEST ==========")

    # Initialize Tesseract.
    ocr = OCRProcessor(min_confidence=60)

    print("\nTesseract OCR initialized successfully.")

    # ----------------------------------------
    # TEST 1: Image OCR
    # ----------------------------------------
    print("\nTEST 1: Image Text Extraction")

    supported_formats = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
    }

    image_files = sorted(
        path
        for path in Path(IMAGE_DIR).rglob("*")
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    if image_files:
        image_path = Path(IMAGE_DIR) / "ocr_test.jpg"

        if not image_path.exists():
            image_path = image_files[0]

        print("Testing image:", image_path)

        results = ocr.process_image(
            image_path,
            method="otsu",
            psm=6,
        )

        print("\nExtracted Text:")
        print(results["extracted_text"])

        print("\nImage OCR Statistics:")

        for key, value in results.items():
            if key != "detections" and key != "extracted_text":
                print(f"{key}: {value}")

        print("Image OCR completed.")

    else:
        print(
            "No supported image found in data/images/. "
            "Image OCR test skipped."
        )

    # ----------------------------------------
    # TEST 2: Video OCR
    # ----------------------------------------
    print("\nTEST 2: Video Text Extraction")

    video_path = Path(VIDEO_DIR) / "videos.mp4"

    if not video_path.exists():
        raise FileNotFoundError(
            f"Test video not found: {video_path}"
        )

    video_results = ocr.process_video(
        video_path,
        frame_interval=30,
        method="otsu",
        psm=6,
    )

    print("\nVideo OCR Statistics:")

    for key, value in video_results.items():
        print(f"{key}: {value}")

    print("\nOCR MODULE COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
