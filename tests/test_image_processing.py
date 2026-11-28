
import cv2

from _path_setup import setup_project_path

setup_project_path()

from config import IMAGE_DIR
from modules.image_processing import image_processor


def main():

    image_path = IMAGE_DIR / "image.jpg"

    # Load original image
    image = image_processor.load_image(image_path)

    print("Original Image:", image.shape)

    # Run all processing operations
    results = {

        "resized": image_processor.resize_image(image),

        "grayscale": image_processor.convert_grayscale(image),

        "gaussian": image_processor.gaussian_blur(image),

        "median": image_processor.median_blur(image),

        "bilateral": image_processor.bilateral_filter(image),

        "histogram": image_processor.histogram_equalization(image),

        "clahe": image_processor.apply_clahe(image),

        "brightness": image_processor.adjust_brightness_contrast(
            image,
            brightness=30,
            contrast=1.2
        ),

        "sharpened": image_processor.sharpen_image(image),

        "edges": image_processor.canny_edges(image)
    }

    # Save outputs
    for name, processed in results.items():

        output = image_processor.save_processed_image(
            processed,
            f"{name}.jpg"
        )

        print(f"{name}: Saved -> {output}")

    # Display results
    for name, processed in results.items():

        cv2.imshow(name, processed)

    cv2.imshow("Original", image)

    print("\nPress Q to close all windows.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
