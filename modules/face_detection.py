
import cv2
import numpy as np

from pathlib import Path

from config import (
    HAAR_CASCADE_PATH,
    FACE_SCALE_FACTOR,
    FACE_MIN_NEIGHBORS,
    PROCESSED_IMAGE_DIR
)

from utils.logger import get_logger

logger = get_logger(__name__)


class FaceDetector:
    """
    Viola-Jones Face Detection using Haar Cascade.

    Features:
    - Haar Cascade loading
    - Multiple face detection
    - Bounding box visualization
    - Face extraction
    - Face statistics
    - Processed image saving
    """

    def __init__(self):

        self.cascade_path = Path(HAAR_CASCADE_PATH)

        if (
            not self.cascade_path.is_file()
            or self.cascade_path.stat().st_size == 0
        ):
            fallback_path = (
                Path(cv2.data.haarcascades)
                / "haarcascade_frontalface_default.xml"
            )
            if not fallback_path.is_file():
                raise FileNotFoundError(
                    f"Haar Cascade not found or empty: "
                    f"{self.cascade_path}; bundled fallback unavailable: "
                    f"{fallback_path}"
                )

            logger.warning(
                "Configured Haar Cascade is missing or empty: %s. "
                "Using OpenCV's bundled cascade: %s",
                self.cascade_path,
                fallback_path
            )
            self.cascade_path = fallback_path

        try:
            self.face_cascade = cv2.CascadeClassifier(
                str(self.cascade_path)
            )
        except cv2.error as error:
            raise ValueError(
                f"Unable to load Haar Cascade classifier: "
                f"{self.cascade_path}"
            ) from error

        if self.face_cascade.empty():
            raise ValueError(
                f"Unable to load Haar Cascade classifier: "
                f"{self.cascade_path}"
            )

        self.output_dir = PROCESSED_IMAGE_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Haar Cascade loaded successfully.")

    # 1. Preprocess Image
    def preprocess_image(self, image):

        if image is None or image.size == 0:
            raise ValueError("Invalid input image.")

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        ) if len(image.shape) == 3 else image.copy()

        # Improve local contrast
        gray = cv2.equalizeHist(gray)

        return gray

    # 2. Detect Multiple Faces
    def detect_faces(
        self,
        image,
        scale_factor=FACE_SCALE_FACTOR,
        min_neighbors=FACE_MIN_NEIGHBORS,
        min_size=(30, 30)
    ):

        gray = self.preprocess_image(image)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        logger.info(
            "Faces detected: %d",
            len(faces)
        )

        return faces

    # 3. Draw Bounding Boxes
    def draw_faces(self, image, faces):

        output = image.copy()

        for index, (x, y, w, h) in enumerate(faces, start=1):

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                f"Face {index}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        cv2.putText(
            output,
            f"Total Faces: {len(faces)}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return output

    # 4. Extract Face Regions
    def extract_face_regions(self, image, faces):

        extracted_faces = []

        for index, (x, y, w, h) in enumerate(faces, start=1):

            face = image[y:y+h, x:x+w]

            extracted_faces.append({
                "face_id": index,
                "bbox": (int(x), int(y), int(w), int(h)),
                "image": face.copy()
            })

        return extracted_faces

    # 5. Face Statistics
    def get_face_statistics(self, faces):

        face_areas = [
            int(w * h)
            for x, y, w, h in faces
        ]

        return {
            "total_faces": len(faces),
            "face_areas": face_areas,
            "average_face_area": (
                float(np.mean(face_areas))
                if face_areas else 0.0
            )
        }

    # 6. Save Detection Result
    def save_result(self, image, filename):

        output_path = self.output_dir / filename

        success = cv2.imwrite(
            str(output_path),
            image
        )

        if not success:
            raise IOError("Unable to save face detection result.")

        logger.info(
            "Face detection result saved: %s",
            output_path
        )

        return output_path

    # 7. Complete Pipeline
    def process_image(self, image):

        faces = self.detect_faces(image)

        output = self.draw_faces(
            image,
            faces
        )

        extracted_faces = self.extract_face_regions(
            image,
            faces
        )

        statistics = self.get_face_statistics(
            faces
        )

        return {
            "output": output,
            "faces": faces,
            "extracted_faces": extracted_faces,
            "statistics": statistics
        }


face_detector = FaceDetector()
