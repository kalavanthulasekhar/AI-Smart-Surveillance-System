
import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytesseract

from pytesseract import Output

from config import (
    OCR_LANGUAGE,
    MAX_VIDEO_WIDTH,
    PROCESSED_IMAGE_DIR,
    PROCESSED_VIDEO_DIR,
)

logger = logging.getLogger(__name__)


class OCRProcessor:
    """
    Tesseract OCR engine for image and video text extraction.
    """

    def __init__(
        self,
        language=OCR_LANGUAGE,
        min_confidence=30,
        tesseract_path=None,
    ):
        self.language = language
        self.min_confidence = min_confidence

        # Configure Windows Tesseract executable when available.
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = str(
                tesseract_path
            )
        else:
            common_path = Path(
                r"C:\Program Files\Tesseract-OCR\tesseract.exe"
            )

            if common_path.exists():
                pytesseract.pytesseract.tesseract_cmd = str(
                    common_path
                )

        try:
            version = pytesseract.get_tesseract_version()
            logger.info("Tesseract OCR initialized: %s", version)
        except Exception as exc:
            raise RuntimeError(
                "Tesseract OCR is not available. Install Tesseract "
                "and configure its executable path. "
                "Example: C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
            ) from exc

        logger.info("OCR processor initialized.")

    @staticmethod
    def load_image(image_path):
        """Load an image using OpenCV."""
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        return image

    @staticmethod
    def resize_image(image, max_width=MAX_VIDEO_WIDTH):
        """Resize large images while maintaining aspect ratio."""
        height, width = image.shape[:2]

        if width <= max_width:
            return image

        scale = max_width / width

        return cv2.resize(
            image,
            (
                int(width * scale),
                int(height * scale),
            ),
            interpolation=cv2.INTER_AREA,
        )

    @staticmethod
    def preprocess_image(image, method="otsu"):
        """
        Prepare an image for OCR.

        Methods:
        - original: grayscale only
        - otsu: Otsu binary thresholding
        - adaptive: adaptive Gaussian thresholding
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        if len(image.shape) == 3:
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )
        else:
            gray = image.copy()

        # Improve local contrast.
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        enhanced = clahe.apply(gray)

        # Reduce small noise.
        denoised = cv2.medianBlur(enhanced, 3)

        if method == "original":
            return denoised

        if method == "otsu":
            _, processed = cv2.threshold(
                denoised,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )
            return processed

        if method == "adaptive":
            return cv2.adaptiveThreshold(
                denoised,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                11,
            )

        raise ValueError(
            "method must be original, otsu or adaptive."
        )

    def extract_text(self, image, psm=6):
        """
        Extract text from a preprocessed image.

        PSM 6 assumes a reasonably uniform block of text.
        """
        config = f"--oem 3 --psm {psm}"

        text = pytesseract.image_to_string(
            image,
            lang=self.language,
            config=config,
        )

        return text.strip()

    def detect_text_regions(self, image, psm=6):
        """
        Extract recognized words, confidence values and
        their bounding-box coordinates.
        """
        config = f"--oem 3 --psm {psm}"

        data = pytesseract.image_to_data(
            image,
            lang=self.language,
            config=config,
            output_type=Output.DICT,
        )

        detections = []

        for index, raw_text in enumerate(data["text"]):
            word = raw_text.strip()

            if not word:
                continue

            try:
                confidence = float(data["conf"][index])
            except (ValueError, TypeError):
                continue

            if confidence < self.min_confidence:
                continue

            x = int(data["left"][index])
            y = int(data["top"][index])
            width = int(data["width"][index])
            height = int(data["height"][index])

            detections.append({
                "text": word,
                "confidence": confidence,
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            })

        return detections

    @staticmethod
    def draw_text_regions(image, detections):
        """Draw OCR bounding boxes and recognized words."""
        output = image.copy()

        for item in detections:
            x = item["x"]
            y = item["y"]
            width = item["width"]
            height = item["height"]

            cv2.rectangle(
                output,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                output,
                item["text"][:35],
                (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
            )

        return output

    def process_image(self, image_path, method="otsu", psm=6):
        """Run OCR on an image and save all results."""
        image_path = Path(image_path)
        image = self.load_image(image_path)

        # Preserve larger image dimensions for OCR.
        processed = self.preprocess_image(
            image,
            method=method,
        )

        extracted_text = self.extract_text(
            processed,
            psm=psm,
        )

        detections = self.detect_text_regions(
            processed,
            psm=psm,
        )

        annotated = self.draw_text_regions(
            image,
            detections,
        )

        output_dir = Path(PROCESSED_IMAGE_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_image = (
            output_dir / f"{image_path.stem}_ocr.jpg"
        )
        output_text = (
            output_dir / f"{image_path.stem}_ocr.txt"
        )
        output_csv = (
            output_dir / f"{image_path.stem}_ocr_report.csv"
        )

        cv2.imwrite(str(output_image), annotated)

        output_text.write_text(
            extracted_text,
            encoding="utf-8",
        )

        pd.DataFrame(
            detections,
            columns=[
                "text",
                "confidence",
                "x",
                "y",
                "width",
                "height",
            ],
        ).to_csv(output_csv, index=False)

        average_confidence = (
            float(np.mean([
                item["confidence"] for item in detections
            ]))
            if detections else 0.0
        )

        return {
            "extracted_text": extracted_text,
            "word_count": len(detections),
            "average_confidence": round(
                average_confidence, 2
            ),
            "detections": detections,
            "output_image": str(output_image),
            "output_text": str(output_text),
            "report_path": str(output_csv),
        }

    def process_video(
        self,
        video_path,
        frame_interval=30,
        method="otsu",
        psm=6,
    ):
        """
        Run OCR on selected video frames.

        Example:
        frame_interval=30 means OCR runs once every
        30 source frames, reducing CPU usage.
        """
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if frame_interval < 1:
            raise ValueError(
                "frame_interval must be at least 1."
            )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0:
            fps = 25.0

        output_video = (
            Path(PROCESSED_VIDEO_DIR)
            / f"{video_path.stem}_ocr.mp4"
        )
        report_path = (
            Path(PROCESSED_VIDEO_DIR)
            / f"{video_path.stem}_ocr_report.csv"
        )
        text_path = (
            Path(PROCESSED_VIDEO_DIR)
            / f"{video_path.stem}_ocr.txt"
        )

        output_video.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        writer = None
        records = []
        extracted_lines = []

        frames_read = 0
        frames_processed = 0

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                current_frame = frames_read
                frames_read += 1

                frame = self.resize_image(frame)

                # OCR only on selected frames.
                if current_frame % frame_interval == 0:
                    processed = self.preprocess_image(
                        frame,
                        method=method,
                    )

                    detections = self.detect_text_regions(
                        processed,
                        psm=psm,
                    )

                    annotated = self.draw_text_regions(
                        frame,
                        detections,
                    )

                    timestamp = current_frame / fps

                    for item in detections:
                        records.append({
                            "frame_number": current_frame,
                            "timestamp_seconds": round(
                                timestamp, 3
                            ),
                            **item,
                        })

                    frame_text = " ".join(
                        item["text"] for item in detections
                    )

                    if frame_text:
                        extracted_lines.append(
                            f"[Frame {current_frame} | "
                            f"{timestamp:.2f}s] {frame_text}"
                        )

                    frames_processed += 1

                    cv2.putText(
                        annotated,
                        f"OCR frame: {current_frame} | "
                        f"Words: {len(detections)}",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 0),
                        2,
                    )

                    frame = annotated

                # Write all frames to preserve video playback.
                if writer is None:
                    height, width = frame.shape[:2]

                    fourcc = cv2.VideoWriter_fourcc(
                        *"mp4v"
                    )

                    writer = cv2.VideoWriter(
                        str(output_video),
                        fourcc,
                        fps,
                        (width, height),
                    )

                    if not writer.isOpened():
                        raise RuntimeError(
                            "Could not initialize OCR video writer."
                        )

                writer.write(frame)

                if frames_processed > 0 and (
                    frames_processed % 25 == 0
                    and current_frame % frame_interval == 0
                ):
                    logger.info(
                        "OCR processed selected frames: %s",
                        frames_processed,
                    )

        finally:
            cap.release()

            if writer is not None:
                writer.release()

        columns = [
            "frame_number",
            "timestamp_seconds",
            "text",
            "confidence",
            "x",
            "y",
            "width",
            "height",
        ]

        report = pd.DataFrame(
            records,
            columns=columns,
        )
        report.to_csv(report_path, index=False)

        text_path.write_text(
            "\n".join(extracted_lines),
            encoding="utf-8",
        )

        return {
            "total_frames_read": frames_read,
            "frames_processed_for_ocr": frames_processed,
            "recognized_words": len(records),
            "output_video": str(output_video),
            "report_path": str(report_path),
            "text_path": str(text_path),
        }


# Convenience factory.
def get_ocr_processor():
    return OCRProcessor()
