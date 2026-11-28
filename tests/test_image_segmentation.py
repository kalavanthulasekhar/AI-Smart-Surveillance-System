
import cv2

from _path_setup import setup_project_path

setup_project_path()

from config import IMAGE_DIR
from modules.image_processing import image_processor
from modules.image_segmentation import segmentation


def main():

    image_path = IMAGE_DIR / "image.jpg"

    image = image_processor.load_image(image_path)

    results = {}

    # 1. Canny
    results["canny"] = segmentation.canny_edge_detection(
        image,
        100,
        200
    )

    # 2. Binary threshold
    results["binary"] = segmentation.binary_threshold(
        image
    )

    # 3. Adaptive threshold
    results["adaptive"] = segmentation.adaptive_threshold(
        image
    )

    # 4. Otsu threshold
    otsu, threshold_value = segmentation.otsu_threshold(
        image
    )

    results["otsu"] = otsu

    print("Otsu Threshold:", threshold_value)

    # 5. Erosion
    results["erosion"] = segmentation.erosion(otsu)

    # 6. Dilation
    results["dilation"] = segmentation.dilation(otsu)

    # 7. Opening
    results["opening"] = segmentation.opening(otsu)

    # 8. Closing
    results["closing"] = segmentation.closing(otsu)

    # 9. Contours
    contour_image, contours = segmentation.contour_detection(
        image
    )

    results["contours"] = contour_image

    print("Detected contours:", len(contours))

    # 10. Connected components
    components = segmentation.connected_components(
        image
    )

    results["components"] = components["image"]

    print(
        "Connected components:",
        components["count"]
    )

    # 11. Watershed
    watershed_image, markers = (
        segmentation.watershed_segmentation(image)
    )

    results["watershed"] = watershed_image

    print(
        "Watershed regions:",
        len(set(markers.flatten())) - 1
    )

    # Save and display
    for name, result in results.items():

        path = segmentation.save_result(
            result,
            f"segmentation_{name}.jpg"
        )

        print(f"{name}: Saved -> {path}")

        cv2.imshow(name, result)

    cv2.imshow("Original Image", image)

    print("\nPress Q to close windows.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
