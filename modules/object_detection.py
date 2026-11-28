
import cv2
import torch
import pandas as pd

from pathlib import Path
from collections import Counter
from ultralytics import YOLO

from config import (
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    YOLO_IOU,
    PROCESSED_IMAGE_DIR,
    PROCESSED_VIDEO_DIR
)

from utils.logger import get_logger

logger = get_logger(__name__)


class ObjectDetector:
    """
    YOLO-based Object Detection System.

    Features:
    - Model initialization
    - Image object detection
    - Video object detection
    - Multiple object classification
    - Bounding box visualization
    - Confidence scores
    - Object counting
    - CSV report generation
    """

    def __init__(self, model_path=YOLO_MODEL):

        self.device = "cpu"

        logger.info(
            "Initializing YOLO model: %s",
            model_path
        )

        self.model = YOLO(model_path)

        self.image_dir = PROCESSED_IMAGE_DIR
        self.video_dir = PROCESSED_VIDEO_DIR

        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "YOLO initialized successfully on %s",
            self.device
        )

    # 1. Run YOLO inference
    def predict(
        self,
        image,
        confidence=YOLO_CONFIDENCE,
        iou=YOLO_IOU
    ):

        results = self.model.predict(
            source=image,
            conf=confidence,
            iou=iou,
            imgsz=640,
            device=self.device,
            verbose=False
        )

        return results[0]

    # 2. Extract Detection Information
    def extract_detections(self, result):

        detections = []

        if result.boxes is None:
            return detections

        boxes = result.boxes

        coordinates = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        for bbox, class_id, confidence in zip(
            coordinates,
            classes,
            confidences
        ):

            class_id = int(class_id)

            x1, y1, x2, y2 = map(
                int,
                bbox
            )

            detections.append({

                "class_id": class_id,

                "class_name": self.model.names[class_id],

                "confidence": round(
                    float(confidence),
                    4
                ),

                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,

                "width": x2 - x1,
                "height": y2 - y1
            })

        return detections

    # 3. Annotate Detection Results
    def annotate_image(self, image, detections):

        output = image.copy()

        for detection in detections:

            x1 = detection["x1"]
            y1 = detection["y1"]
            x2 = detection["x2"]
            y2 = detection["y2"]

            label = (
                f'{detection["class_name"]} '
                f'{detection["confidence"]:.2f}'
            )

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        cv2.putText(
            output,
            f"Objects Detected: {len(detections)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return output

    # 4. Object Counting
    def count_objects(self, detections):

        counts = Counter(
            item["class_name"]
            for item in detections
        )

        return dict(counts)

    # 5. Detection Statistics
    def get_statistics(self, detections):

        confidences = [
            item["confidence"]
            for item in detections
        ]

        return {

            "total_objects": len(detections),

            "class_counts": self.count_objects(detections),

            "average_confidence": (
                round(
                    sum(confidences) / len(confidences),
                    4
                )
                if confidences else 0.0
            )
        }

    # 6. Complete Image Detection Pipeline
    def detect_image(
        self,
        image,
        confidence=YOLO_CONFIDENCE,
        iou=YOLO_IOU
    ):

        if image is None or image.size == 0:
            raise ValueError("Invalid input image.")

        result = self.predict(
            image,
            confidence,
            iou
        )

        detections = self.extract_detections(result)

        annotated = self.annotate_image(
            image,
            detections
        )

        statistics = self.get_statistics(
            detections
        )

        logger.info(
            "Image detection completed: %d objects",
            len(detections)
        )

        return {
            "annotated_image": annotated,
            "detections": detections,
            "statistics": statistics
        }

    # 7. Save Image Result
    def save_image_result(
        self,
        image,
        filename="object_detection.jpg"
    ):

        output_path = self.image_dir / filename

        if not cv2.imwrite(str(output_path), image):
            raise IOError("Unable to save detection image.")

        logger.info(
            "Detection image saved: %s",
            output_path
        )

        return output_path

    # 8. Save Detection Report
    def save_report(
        self,
        detections,
        filename="object_detection_report.csv"
    ):

        output_path = self.image_dir / filename

        dataframe = pd.DataFrame(detections)

        dataframe.to_csv(
            output_path,
            index=False
        )

        logger.info(
            "Detection report saved: %s",
            output_path
        )

        return output_path

    # 9. Process Recorded Video
    def detect_video(
        self,
        video_path,
        confidence=YOLO_CONFIDENCE,
        frame_skip=1
    ):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("Unable to open video.")

        original_fps = cap.get(cv2.CAP_PROP_FPS)

        if original_fps <= 0:
            original_fps = 24.0

        original_width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        original_height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        scale = min(
            1.0,
            640 / original_width
        )

        width = int(original_width * scale)
        height = int(original_height * scale)

        output_path = (
            self.video_dir /
            f"{video_path.stem}_detected.mp4"
        )

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            original_fps / frame_skip,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Unable to create output video.")

        frame_number = 0
        processed_frames = 0
        total_detections = 0

        all_counts = Counter()
        report_records = []

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                if (frame_number - 1) % frame_skip != 0:
                    continue

                if scale < 1.0:

                    frame = cv2.resize(
                        frame,
                        (width, height),
                        interpolation=cv2.INTER_AREA
                    )

                result = self.predict(
                    frame,
                    confidence=confidence
                )

                detections = self.extract_detections(
                    result
                )

                annotated = self.annotate_image(
                    frame,
                    detections
                )

                writer.write(annotated)

                processed_frames += 1
                total_detections += len(detections)

                all_counts.update(
                    self.count_objects(detections)
                )

                for detection in detections:

                    record = detection.copy()
                    record["frame"] = frame_number

                    report_records.append(record)

                if processed_frames % 50 == 0:

                    logger.info(
                        "Processed frames: %d",
                        processed_frames
                    )

        finally:

            cap.release()
            writer.release()

        report_path = (
            self.video_dir /
            f"{video_path.stem}_detections.csv"
        )

        pd.DataFrame(report_records).to_csv(
            report_path,
            index=False
        )

        statistics = {

            "total_frames_read": frame_number,

            "processed_frames": processed_frames,

            "total_detection_events": total_detections,

            "class_detection_events": dict(all_counts),

            "output_video": str(output_path),

            "report_path": str(report_path)
        }

        logger.info(
            "Video detection completed: %s",
            output_path
        )

        return statistics


# Initialize only when required by the application.
object_detector = None


def get_object_detector():

    global object_detector

    if object_detector is None:
        object_detector = ObjectDetector()

    return object_detector
