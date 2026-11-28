
import cv2
import numpy as np

from _path_setup import setup_project_path

setup_project_path()

from config import IMAGE_DIR
from modules.image_processing import image_processor
from modules.feature_extraction import feature_extractor


def main():

    image_path = IMAGE_DIR / "image.jpg"

    # Load image
    image = image_processor.load_image(image_path)

    print("\n========== HOG FEATURE EXTRACTION ==========")

    # 1. Preprocessing
    processed = feature_extractor.preprocess_image(image)

    print("Preprocessed Image:", processed.shape)

    # 2. Gradient calculation
    gradients = feature_extractor.calculate_gradients(image)

    magnitude = gradients["magnitude"]
    orientation = gradients["orientation"]

    print("Gradient Magnitude Shape:", magnitude.shape)
    print("Gradient Orientation Shape:", orientation.shape)

    # 3. HOG descriptor and visualization
    features, hog_image = (
        feature_extractor.extract_hog_features(
            image,
            visualize=True
        )
    )

    print("HOG Feature Vector Shape:", features.shape)

    # 4. Gradient visualizations
    magnitude_image = (
        feature_extractor.visualize_magnitude(image)
    )

    orientation_image = (
        feature_extractor.visualize_orientation(image)
    )

    # 5. Feature statistics
    statistics = feature_extractor.feature_statistics(
        features
    )

    print("\nHOG Feature Statistics:")

    for key, value in statistics.items():
        print(f"{key}: {value}")

    # 6. Save feature vector
    feature_path = feature_extractor.save_features(
        features,
        "hog_features.npy"
    )

    print("\nFeature Vector Saved:", feature_path)

    # 7. Save visualizations
    feature_extractor.save_visualization(
        hog_image,
        "hog_visualization.jpg"
    )

    feature_extractor.save_visualization(
        magnitude_image,
        "gradient_magnitude.jpg"
    )

    feature_extractor.save_visualization(
        orientation_image,
        "gradient_orientation.jpg"
    )

    # 8. Display results
    cv2.imshow("Original Image", image)

    cv2.imshow(
        "Preprocessed Image",
        processed
    )

    cv2.imshow(
        "HOG Visualization",
        hog_image
    )

    cv2.imshow(
        "Gradient Magnitude",
        magnitude_image
    )

    cv2.imshow(
        "Gradient Orientation",
        orientation_image
    )

    print("\nPress Q to close windows.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\nHOG FEATURE EXTRACTION COMPLETED.")


if __name__ == "__main__":
    main()
