
import cv2

from _path_setup import setup_project_path

setup_project_path()

from config import IMAGE_DIR
from modules.image_processing import image_processor
from modules.face_detection import face_detector


def main():

    image_path = IMAGE_DIR / "image.jpg"

    image = image_processor.load_image(
        image_path
    )

    print("\n========== FACE DETECTION ==========")

    # Complete detection pipeline
    results = face_detector.process_image(image)

    output = results["output"]
    faces = results["faces"]

    print("\nFace Detection Statistics:")

    for key, value in results["statistics"].items():
        print(f"{key}: {value}")

    # Save annotated image
    saved_path = face_detector.save_result(
        output,
        "face_detection_result.jpg"
    )

    print("\nDetection result saved:", saved_path)

    # Save extracted faces
    for face in results["extracted_faces"]:

        face_path = face_detector.save_result(
            face["image"],
            f"detected_face_{face['face_id']}.jpg"
        )

        print(
            f"Face {face['face_id']} saved: {face_path}"
        )

    # Display output
    cv2.imshow(
        "Original Image",
        image
    )

    cv2.imshow(
        "Face Detection",
        output
    )

    print("\nPress Q to close windows.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("\nFACE DETECTION COMPLETED.")


if __name__ == "__main__":
    main()
