
import cv2
import numpy as np

from pathlib import Path
from skimage.feature import hog
from skimage import exposure

from config import PROCESSED_IMAGE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


class FeatureExtractor:
    """
    Histogram of Oriented Gradients (HOG)
    Feature Extraction Module.

    Features:
    - Image preprocessing
    - Gradient magnitude
    - Gradient orientation
    - HOG descriptor extraction
    - HOG visualization
    - Feature statistics
    - Feature vector saving
    """

    def __init__(
        self,
        image_size=(128, 128),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2)
    ):

        self.image_size = image_size
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

        self.output_dir = PROCESSED_IMAGE_DIR
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Image Preprocessing
    def preprocess_image(self, image):

        if image is None or image.size == 0:
            raise ValueError("Invalid input image.")

        if len(image.shape) == 3:

            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        elif len(image.shape) == 2:
            gray = image.copy()

        else:
            raise ValueError("Unsupported image dimensions.")

        resized = cv2.resize(
            gray,
            self.image_size,
            interpolation=cv2.INTER_AREA
        )

        return resized

    # 2. Gradient Calculation
    def calculate_gradients(self, image):

        gray = self.preprocess_image(image)

        gradient_x = cv2.Sobel(
            gray,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        gradient_y = cv2.Sobel(
            gray,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        magnitude, orientation = cv2.cartToPolar(
            gradient_x,
            gradient_y,
            angleInDegrees=True
        )

        return {
            "gradient_x": gradient_x,
            "gradient_y": gradient_y,
            "magnitude": magnitude,
            "orientation": orientation
        }

    # 3. HOG Feature Extraction
    def extract_hog_features(
        self,
        image,
        visualize=False
    ):

        gray = self.preprocess_image(image)

        if visualize:

            features, hog_image = hog(
                gray,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm="L2-Hys",
                visualize=True,
                feature_vector=True
            )

            hog_image = exposure.rescale_intensity(
                hog_image,
                in_range=(0, np.max(hog_image) or 1),
                out_range=(0, 255)
            ).astype(np.uint8)

            return features, hog_image

        features = hog(
            gray,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            visualize=False,
            feature_vector=True
        )

        return features

    # 4. Gradient Magnitude Visualization
    def visualize_magnitude(self, image):

        gradients = self.calculate_gradients(image)

        magnitude = gradients["magnitude"]

        return cv2.normalize(
            magnitude,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

    # 5. Gradient Orientation Visualization
    def visualize_orientation(self, image):

        gradients = self.calculate_gradients(image)

        orientation = gradients["orientation"]

        # Map angle values to grayscale intensity
        angle_image = (
            orientation * (255.0 / 360.0)
        ).astype(np.uint8)

        return cv2.applyColorMap(
            angle_image,
            cv2.COLORMAP_HSV
        )

    # 6. Feature Statistics
    def feature_statistics(self, features):

        return {
            "feature_count": len(features),
            "mean": float(np.mean(features)),
            "std": float(np.std(features)),
            "minimum": float(np.min(features)),
            "maximum": float(np.max(features)),
            "non_zero_features": int(
                np.count_nonzero(features)
            )
        }

    # 7. Save Feature Vector
    def save_features(
        self,
        features,
        filename="hog_features.npy"
    ):

        output_path = self.output_dir / filename

        np.save(
            output_path,
            features
        )

        logger.info(
            "HOG features saved: %s",
            output_path
        )

        return output_path

    # 8. Save Visualization
    def save_visualization(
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
            raise IOError(
                "Unable to save visualization."
            )

        logger.info(
            "Feature visualization saved: %s",
            output_path
        )

        return output_path


feature_extractor = FeatureExtractor()
