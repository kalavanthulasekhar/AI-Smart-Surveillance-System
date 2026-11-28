
import gc
import logging
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from config import (
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    YOLO_IOU,
    MAX_VIDEO_WIDTH,
    PROCESSED_VIDEO_DIR,
)

logger = logging.getLogger(__name__)


class ObjectTracker:
    """
    YOLOv8 + ByteTrack object tracking.

    Tracks objects across sequential video frames and records
    persistent tracking IDs, classes, confidence and coordinates.
    """

    def __init__(
        self,
        model_path=YOLO_MODEL,
        confidence=0.35,
        iou=YOLO_IOU,
        image_size=640,
        tracker_config="bytetrack.yaml",
        trail_length=30,
    ):
        self.model_path = str(model_path)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.tracker_config = tracker_config
        self.trail_length = trail_length

        self.model = YOLO(self.model_path)

        self.track_history = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )
        self.track_classes = {}

        logger.info("YOLO object tracker initialized on CPU.")

    def reset(self):
        """Reset ByteTrack state by creating a fresh YOLO predictor."""
        del self.model
        gc.collect()

        self.model = YOLO(self.model_path)
        self.track_history.clear()
        self.track_classes.clear()

        logger.info("Object tracking state reset.")

    @staticmethod
    def resize_frame(frame, max_width=MAX_VIDEO_WIDTH):
        """Resize a frame while preserving its aspect ratio."""
        height, width = frame.shape[:2]

        if width <= max_width:
            return frame

        scale = max_width / width
        new_width = int(width * scale)
        new_height = int(height * scale)

        return cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

    def track_frame(self, frame):
        """
        Track objects in one frame.

        Important: Call this method sequentially for video frames
        so ByteTrack can maintain object identities.
        """
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device="cpu",
            verbose=False,
        )

        result = results[0]
        annotated = frame.copy()
        detections = []

        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            return annotated, detections

        # ByteTrack IDs may be unavailable for some detections.
        if boxes.id is None:
            return annotated, detections

        coordinates = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id.cpu().numpy().astype(int)

        for bbox, class_id, confidence, track_id in zip(
            coordinates, class_ids, confidences, track_ids
        ):
            x1, y1, x2, y2 = map(int, bbox)

            class_name = self.model.names.get(
                int(class_id), str(class_id)
            )

            centroid_x = int((x1 + x2) / 2)
            centroid_y = int((y1 + y2) / 2)

            self.track_history[track_id].append(
                (centroid_x, centroid_y)
            )
            self.track_classes[track_id] = class_name

            detections.append({
                "track_id": int(track_id),
                "class_name": class_name,
                "confidence": float(confidence),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "centroid_x": centroid_x,
                "centroid_y": centroid_y,
            })

            # Bounding box and object label.
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            label = (
                f"ID {track_id} | {class_name} "
                f"| {confidence:.2f}"
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

            cv2.circle(
                annotated,
                (centroid_x, centroid_y),
                4,
                (0, 0, 255),
                -1,
            )

            # Draw trajectory of the tracked object.
            points = list(self.track_history[track_id])

            for index in range(1, len(points)):
                cv2.line(
                    annotated,
                    points[index - 1],
                    points[index],
                    (255, 0, 0),
                    2,
                )

        return annotated, detections

    def get_tracking_statistics(self):
        """Return unique tracked-object counts by class."""
        class_counts = {}

        for class_name in self.track_classes.values():
            class_counts[class_name] = (
                class_counts.get(class_name, 0) + 1
            )

        return {
            "total_unique_objects": len(self.track_classes),
            "class_counts": class_counts,
        }

    def process_video(self, video_path, frame_skip=2):
        """
        Process a complete video and save:
        1. Annotated tracking video.
        2. Frame-level tracking CSV report.
        """
        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        if frame_skip < 1:
            raise ValueError("frame_skip must be at least 1.")

        # Ensure this video starts with fresh tracking identities.
        self.reset()

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
        original_fps = cap.get(cv2.CAP_PROP_FPS)

        if not original_fps or original_fps <= 0:
            original_fps = 25.0

        output_fps = max(original_fps / frame_skip, 1.0)

        output_path = (
            Path(PROCESSED_VIDEO_DIR)
            / f"{video_path.stem}_tracked.mp4"
        )
        report_path = (
            Path(PROCESSED_VIDEO_DIR)
            / f"{video_path.stem}_tracking_report.csv"
        )

        output_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        writer = None
        records = []

        frames_read = 0
        frames_processed = 0
        total_tracking_events = 0

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                current_frame = frames_read
                frames_read += 1

                if current_frame % frame_skip != 0:
                    continue

                frame = self.resize_frame(frame)

                if writer is None:
                    height, width = frame.shape[:2]

                    fourcc = cv2.VideoWriter_fourcc(
                        *"mp4v"
                    )

                    writer = cv2.VideoWriter(
                        str(output_path),
                        fourcc,
                        output_fps,
                        (width, height),
                    )

                    if not writer.isOpened():
                        raise RuntimeError(
                            "Could not initialize output video writer."
                        )

                annotated, detections = self.track_frame(frame)

                writer.write(annotated)

                frames_processed += 1
                total_tracking_events += len(detections)

                timestamp = current_frame / original_fps

                for detection in detections:
                    records.append({
                        "frame_number": current_frame,
                        "timestamp_seconds": round(timestamp, 3),
                        **detection,
                    })

                if frames_processed % 50 == 0:
                    logger.info(
                        "Tracking processed frames: %s",
                        frames_processed,
                    )

        finally:
            cap.release()

            if writer is not None:
                writer.release()

        report_columns = [
            "frame_number",
            "timestamp_seconds",
            "track_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "centroid_x",
            "centroid_y",
        ]

        report = pd.DataFrame(
            records,
            columns=report_columns,
        )
        report.to_csv(report_path, index=False)

        statistics = self.get_tracking_statistics()

        return {
            "total_frames_read": frames_read,
            "processed_frames": frames_processed,
            "total_tracking_events": total_tracking_events,
            "total_unique_objects": statistics[
                "total_unique_objects"
            ],
            "class_counts": statistics["class_counts"],
            "output_video": str(output_path),
            "report_path": str(report_path),
        }


# Convenience factory.
def get_object_tracker():
    return ObjectTracker()
