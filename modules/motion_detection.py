
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from collections import deque

from config import PROCESSED_VIDEO_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


class MotionDetector:
    """
    Motion Detection using OpenCV.

    Algorithms:
    1. MOG2 Background Subtraction
    2. Lucas-Kanade Optical Flow

    Features:
    - Foreground extraction
    - Shadow removal
    - Morphological noise removal
    - Motion contour detection
    - Motion bounding boxes
    - Feature point tracking
    - Motion statistics
    - Video output and CSV reporting
    """

    def __init__(
        self,
        history=500,
        var_threshold=25,
        detect_shadows=False,
        min_contour_area=500
    ):

        self.background_subtractor = (
            cv2.createBackgroundSubtractorMOG2(
                history=history,
                varThreshold=var_threshold,
                detectShadows=detect_shadows
            )
        )

        self.min_contour_area = min_contour_area

        self.feature_params = {
            "maxCorners": 100,
            "qualityLevel": 0.3,
            "minDistance": 7,
            "blockSize": 7
        }

        self.lk_params = {
            "winSize": (15, 15),
            "maxLevel": 2,
            "criteria": (
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                10,
                0.03
            )
        }

        self.previous_gray = None
        self.previous_points = None

        self.track_history = deque(maxlen=20)

        self.output_dir = PROCESSED_VIDEO_DIR
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info("Motion detector initialized.")

    # ==========================================
    # 1. Background Subtraction using MOG2
    # ==========================================

    def background_subtraction(self, frame):

        if frame is None:
            raise ValueError("Invalid video frame.")

        foreground_mask = (
            self.background_subtractor.apply(frame)
        )

        return foreground_mask

    # ==========================================
    # 2. Foreground Mask Cleaning
    # ==========================================

    def clean_foreground_mask(self, mask):

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        )

        # Remove small foreground noise
        opening = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=1
        )

        # Fill small holes
        closing = cv2.morphologyEx(
            opening,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=2
        )

        return closing

    # ==========================================
    # 3. Motion Contour Detection
    # ==========================================

    def detect_motion_regions(self, mask):

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        motion_regions = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < self.min_contour_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            motion_regions.append({
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
                "area": float(area)
            })

        return motion_regions

    # ==========================================
    # 4. Draw Motion Bounding Boxes
    # ==========================================

    def draw_motion_regions(
        self,
        frame,
        motion_regions
    ):

        output = frame.copy()

        for index, region in enumerate(
            motion_regions,
            start=1
        ):

            x = region["x"]
            y = region["y"]
            w = region["width"]
            h = region["height"]

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"Motion {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

        cv2.putText(
            output,
            f"Moving Regions: {len(motion_regions)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return output

    # ==========================================
    # 5. Lucas-Kanade Optical Flow
    # ==========================================

    def optical_flow(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        output = frame.copy()

        # First frame initialization
        if self.previous_gray is None:

            self.previous_gray = gray

            self.previous_points = (
                cv2.goodFeaturesToTrack(
                    gray,
                    mask=None,
                    **self.feature_params
                )
            )

            return output, 0

        # Initialize points if necessary
        if (
            self.previous_points is None
            or len(self.previous_points) < 5
        ):

            self.previous_points = (
                cv2.goodFeaturesToTrack(
                    self.previous_gray,
                    mask=None,
                    **self.feature_params
                )
            )

        if self.previous_points is None:

            self.previous_gray = gray

            return output, 0

        # Calculate optical flow
        next_points, status, error = (
            cv2.calcOpticalFlowPyrLK(
                self.previous_gray,
                gray,
                self.previous_points,
                None,
                **self.lk_params
            )
        )

        if next_points is None or status is None:

            self.previous_gray = gray
            self.previous_points = None

            return output, 0

        good_new = next_points[
            status.ravel() == 1
        ]

        good_old = self.previous_points[
            status.ravel() == 1
        ]

        # Draw feature movement
        for new, old in zip(good_new, good_old):

            x_new, y_new = new.ravel()
            x_old, y_old = old.ravel()

            cv2.arrowedLine(
                output,
                (int(x_old), int(y_old)),
                (int(x_new), int(y_new)),
                (0, 255, 0),
                2
            )

            cv2.circle(
                output,
                (int(x_new), int(y_new)),
                4,
                (0, 0, 255),
                -1
            )

        # Update previous frame and points
        self.previous_gray = gray

        self.previous_points = (
            good_new.reshape(-1, 1, 2)
            if len(good_new) > 0
            else None
        )

        return output, len(good_new)

    # ==========================================
    # 6. Reset Optical Flow
    # ==========================================

    def reset_optical_flow(self):

        self.previous_gray = None
        self.previous_points = None

    # ==========================================
    # 7. Motion Statistics
    # ==========================================

    def get_motion_statistics(
        self,
        motion_regions
    ):

        total_area = sum(
            region["area"]
            for region in motion_regions
        )

        return {
            "moving_regions": len(motion_regions),
            "total_motion_area": float(total_area),
            "largest_motion_area": float(
                max(
                    (
                        region["area"]
                        for region in motion_regions
                    ),
                    default=0
                )
            )
        }

    # ==========================================
    # 8. Complete Single Frame Processing
    # ==========================================

    def process_frame(self, frame):

        foreground_mask = (
            self.background_subtraction(frame)
        )

        cleaned_mask = (
            self.clean_foreground_mask(
                foreground_mask
            )
        )

        motion_regions = (
            self.detect_motion_regions(
                cleaned_mask
            )
        )

        motion_output = (
            self.draw_motion_regions(
                frame,
                motion_regions
            )
        )

        optical_output, tracked_points = (
            self.optical_flow(frame)
        )

        statistics = (
            self.get_motion_statistics(
                motion_regions
            )
        )

        return {
            "foreground_mask": cleaned_mask,
            "motion_output": motion_output,
            "optical_flow_output": optical_output,
            "motion_regions": motion_regions,
            "tracked_points": tracked_points,
            "statistics": statistics
        }

    # ==========================================
    # 9. Process Complete Video
    # ==========================================

    def process_video(
        self,
        video_path,
        frame_skip=1
    ):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():
            raise RuntimeError(
                "Unable to open input video."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 24.0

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
            self.output_dir /
            f"{video_path.stem}_motion.mp4"
        )

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / frame_skip,
            (width, height)
        )

        if not writer.isOpened():

            cap.release()

            raise RuntimeError(
                "Unable to create motion output video."
            )

        self.reset_optical_flow()

        frame_number = 0
        processed_frames = 0

        motion_events = 0
        optical_points_total = 0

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

                results = self.process_frame(frame)

                motion_count = (
                    results["statistics"]["moving_regions"]
                )

                tracked_points = (
                    results["tracked_points"]
                )

                motion_events += motion_count

                optical_points_total += tracked_points

                # Combine MOG2 bounding boxes and optical flow tracks
                output = cv2.addWeighted(
                    results["motion_output"],
                    0.65,
                    results["optical_flow_output"],
                    0.35,
                    0
                )

                # Keep the annotated motion frame as main output
                cv2.putText(
                    output,
                    f"Optical Flow Points: {tracked_points}",
                    (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                writer.write(output)

                processed_frames += 1

                report_records.append({

                    "frame": frame_number,

                    "moving_regions": motion_count,

                    "motion_area": (
                        results["statistics"][
                            "total_motion_area"
                        ]
                    ),

                    "optical_flow_points": tracked_points
                })

                if processed_frames % 50 == 0:

                    logger.info(
                        "Motion processed frames: %d",
                        processed_frames
                    )

        finally:

            cap.release()
            writer.release()

        report_path = (
            self.output_dir /
            f"{video_path.stem}_motion_report.csv"
        )

        dataframe = pd.DataFrame(
            report_records
        )

        dataframe.to_csv(
            report_path,
            index=False
        )

        statistics = {

            "total_frames_read": frame_number,

            "processed_frames": processed_frames,

            "total_motion_events": motion_events,

            "total_optical_flow_points": optical_points_total,

            "output_video": str(output_path),

            "report_path": str(report_path)
        }

        logger.info(
            "Motion detection completed: %s",
            output_path
        )

        return statistics


motion_detector = MotionDetector()
