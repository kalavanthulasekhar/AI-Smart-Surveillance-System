
import cv2
import numpy as np

from pathlib import Path

from config import PROCESSED_IMAGE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


class ImageSegmentation:

    def __init__(self):

        self.output_dir = PROCESSED_IMAGE_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _validate_image(self, image):

        if image is None:
            raise ValueError("Input image cannot be None.")

        if not isinstance(image, np.ndarray):
            raise TypeError("Input must be a NumPy array.")

        if image.size == 0:
            raise ValueError("Input image is empty.")

    def _to_gray(self, image):

        self._validate_image(image)

        if len(image.shape) == 2:
            return image

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    # 1. Canny Edge Detection
    def canny_edge_detection(
        self,
        image,
        threshold1=100,
        threshold2=200
    ):

        gray = self._to_gray(image)

        if threshold1 >= threshold2:
            raise ValueError(
                "Threshold1 must be smaller than threshold2."
            )

        edges = cv2.Canny(
            gray,
            threshold1,
            threshold2
        )

        return edges

    # 2. Binary Thresholding
    def binary_threshold(
        self,
        image,
        threshold=127,
        max_value=255
    ):

        gray = self._to_gray(image)

        _, result = cv2.threshold(
            gray,
            threshold,
            max_value,
            cv2.THRESH_BINARY
        )

        return result

    # 3. Adaptive Thresholding
    def adaptive_threshold(
        self,
        image,
        block_size=11,
        constant=2
    ):

        gray = self._to_gray(image)

        if block_size <= 1 or block_size % 2 == 0:
            raise ValueError(
                "Block size must be odd and greater than 1."
            )

        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            constant
        )

    # 4. Otsu Thresholding
    def otsu_threshold(self, image):

        gray = self._to_gray(image)

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        threshold_value, result = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        return result, threshold_value

    # 5. Morphological Erosion
    def erosion(
        self,
        image,
        kernel_size=3,
        iterations=1
    ):

        gray = self._to_gray(image)

        kernel = np.ones(
            (kernel_size, kernel_size),
            np.uint8
        )

        return cv2.erode(
            gray,
            kernel,
            iterations=iterations
        )

    # 6. Morphological Dilation
    def dilation(
        self,
        image,
        kernel_size=3,
        iterations=1
    ):

        gray = self._to_gray(image)

        kernel = np.ones(
            (kernel_size, kernel_size),
            np.uint8
        )

        return cv2.dilate(
            gray,
            kernel,
            iterations=iterations
        )

    # 7. Morphological Opening
    def opening(
        self,
        image,
        kernel_size=3
    ):

        gray = self._to_gray(image)

        kernel = np.ones(
            (kernel_size, kernel_size),
            np.uint8
        )

        return cv2.morphologyEx(
            gray,
            cv2.MORPH_OPEN,
            kernel
        )

    # 8. Morphological Closing
    def closing(
        self,
        image,
        kernel_size=3
    ):

        gray = self._to_gray(image)

        kernel = np.ones(
            (kernel_size, kernel_size),
            np.uint8
        )

        return cv2.morphologyEx(
            gray,
            cv2.MORPH_CLOSE,
            kernel
        )

    # 9. Contour Detection
    def contour_detection(
        self,
        image,
        min_area=100
    ):

        gray = self._to_gray(image)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_contours = [
            contour for contour in contours
            if cv2.contourArea(contour) >= min_area
        ]

        output = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR
        )

        cv2.drawContours(
            output,
            valid_contours,
            -1,
            (0, 255, 0),
            2
        )

        return output, valid_contours

    # 10. Connected Component Analysis
    def connected_components(self, image):

        gray = self._to_gray(image)

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8
            )
        )

        output = cv2.cvtColor(
            gray,
            cv2.COLOR_GRAY2BGR
        )

        for index in range(1, count):

            x = stats[index, cv2.CC_STAT_LEFT]
            y = stats[index, cv2.CC_STAT_TOP]

            w = stats[index, cv2.CC_STAT_WIDTH]
            h = stats[index, cv2.CC_STAT_HEIGHT]

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"ID: {index}",
                (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

        return {
            "image": output,
            "labels": labels,
            "stats": stats,
            "centroids": centroids,
            "count": count - 1
        }

    # 11. Watershed Segmentation
    def watershed_segmentation(self, image):

        self._validate_image(image)

        gray = self._to_gray(image)

        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        kernel = np.ones((3, 3), np.uint8)

        opening = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        sure_background = cv2.dilate(
            opening,
            kernel,
            iterations=3
        )

        distance = cv2.distanceTransform(
            opening,
            cv2.DIST_L2,
            5
        )

        _, sure_foreground = cv2.threshold(
            distance,
            0.35 * distance.max(),
            255,
            cv2.THRESH_BINARY
        )

        sure_foreground = np.uint8(
            sure_foreground
        )

        unknown = cv2.subtract(
            sure_background,
            sure_foreground
        )

        _, markers = cv2.connectedComponents(
            sure_foreground
        )

        markers = markers + 1
        markers[unknown == 255] = 0

        result_markers = cv2.watershed(
            image.copy(),
            markers
        )

        output = image.copy()

        # Watershed boundaries
        output[result_markers == -1] = [0, 0, 255]

        return output, result_markers

    # 12. Save Segmentation Result
    def save_result(self, image, filename):

        output_path = self.output_dir / filename

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:
            raise IOError("Unable to save segmentation result.")

        logger.info("Segmentation saved: %s", output_path)

        return output_path


segmentation = ImageSegmentation()
