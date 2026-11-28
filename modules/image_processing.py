
import cv2
import numpy as np

from pathlib import Path
from config import PROCESSED_IMAGE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


class ImageProcessor:
    """
    Advanced Image Processing Module.

    Features:
    - Image loading
    - Image resizing
    - Grayscale conversion
    - Gaussian filtering
    - Median filtering
    - Bilateral filtering
    - Histogram equalization
    - CLAHE
    - Brightness and contrast
    - Sharpening
    - Canny edge detection
    - Image saving
    """

    def __init__(self):

        self.output_dir = PROCESSED_IMAGE_DIR
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Image Loading
    def load_image(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Invalid image file.")

        logger.info("Image loaded: %s", image_path)

        return image

    # 2. Image Resizing
    def resize_image(
        self,
        image,
        width=640,
        height=480,
        keep_aspect=False
    ):

        if keep_aspect:

            h, w = image.shape[:2]

            scale = min(width / w, height / h)

            new_width = int(w * scale)
            new_height = int(h * scale)

            return cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA
            )

        return cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_AREA
        )

    # 3. Grayscale Conversion
    def convert_grayscale(self, image):

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    # 4. Gaussian Blur
    def gaussian_blur(
        self,
        image,
        kernel_size=5,
        sigma=0
    ):

        if kernel_size % 2 == 0:
            raise ValueError("Kernel size must be odd.")

        return cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            sigma
        )

    # 5. Median Blur
    def median_blur(
        self,
        image,
        kernel_size=5
    ):

        if kernel_size % 2 == 0:
            raise ValueError("Kernel size must be odd.")

        return cv2.medianBlur(
            image,
            kernel_size
        )

    # 6. Bilateral Filtering
    def bilateral_filter(
        self,
        image,
        diameter=9,
        sigma_color=75,
        sigma_space=75
    ):

        return cv2.bilateralFilter(
            image,
            diameter,
            sigma_color,
            sigma_space
        )

    # 7. Histogram Equalization
    def histogram_equalization(self, image):

        gray = self.convert_grayscale(image)

        return cv2.equalizeHist(gray)

    # 8. CLAHE
    def apply_clahe(
        self,
        image,
        clip_limit=2.0,
        tile_grid_size=(8, 8)
    ):

        gray = self.convert_grayscale(image)

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size
        )

        return clahe.apply(gray)

    # 9. Brightness and Contrast Adjustment
    def adjust_brightness_contrast(
        self,
        image,
        brightness=0,
        contrast=1.0
    ):

        return cv2.convertScaleAbs(
            image,
            alpha=contrast,
            beta=brightness
        )

    # 10. Image Sharpening
    def sharpen_image(self, image):

        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        return cv2.filter2D(
            image,
            -1,
            kernel
        )

    # 11. Canny Edge Detection
    def canny_edges(
        self,
        image,
        threshold1=100,
        threshold2=200
    ):

        gray = self.convert_grayscale(image)

        return cv2.Canny(
            gray,
            threshold1,
            threshold2
        )

    # 12. Save Processed Image
    def save_processed_image(
        self,
        image,
        filename
    ):

        output_path = self.output_dir / filename

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:
            raise IOError("Unable to save image.")

        logger.info(
            "Processed image saved: %s",
            output_path
        )

        return output_path


# Initialize processor
image_processor = ImageProcessor()
