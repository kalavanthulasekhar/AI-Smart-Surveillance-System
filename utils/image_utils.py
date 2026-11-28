
import cv2
import numpy as np

from pathlib import Path
from config import IMAGE_WIDTH, IMAGE_HEIGHT
from utils.logger import get_logger

logger = get_logger(__name__)


def load_image(image_path):
    """Load an image from the specified path."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("Unable to decode image.")

    logger.info("Image loaded: %s", image_path)

    return image


def resize_image(image, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    """Resize image to specified dimensions."""

    if image is None:
        raise ValueError("Input image cannot be None.")

    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )


def convert_to_grayscale(image):
    """Convert BGR image into grayscale."""

    if image is None:
        raise ValueError("Input image cannot be None.")

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )


def convert_bgr_to_rgb(image):
    """Convert OpenCV BGR image into RGB."""

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def save_image(image, output_path):
    """Save processed image."""

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise IOError("Image could not be saved.")

    logger.info("Image saved: %s", output_path)

    return str(output_path)
