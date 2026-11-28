
import cv2
from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


def open_video(source):
    """
    Open a video file or webcam.

    source:
        Video path -> recorded video
        0 -> default webcam
    """

    if isinstance(source, str):
        source = str(Path(source))

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video source: {source}"
        )

    logger.info("Video source opened: %s", source)

    return cap


def get_video_properties(cap):

    return {
        "width": int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        ),
        "height": int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        ),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "total_frames": int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )
    }


def release_video(cap):
    """Release video capture resources."""

    if cap is not None:
        cap.release()

    logger.info("Video source released.")
