
import cv2

from _path_setup import setup_project_path

setup_project_path()

from config import IMAGE_DIR, VIDEO_DIR
from utils.image_utils import (
    load_image,
    resize_image,
    convert_to_grayscale
)
from utils.video_utils import (
    open_video,
    get_video_properties,
    release_video
)


def test_image_input():

    image_files = [
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".bmp"
        )
    ]

    if not image_files:
        print("Add an image to data/images first.")
        return

    image = load_image(image_files[0])

    resized = resize_image(image)
    gray = convert_to_grayscale(resized)

    print("Original:", image.shape)
    print("Resized:", resized.shape)
    print("Grayscale:", gray.shape)

    cv2.imshow("Original Image", image)
    cv2.imshow("Resized Image", resized)
    cv2.imshow("Grayscale Image", gray)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


def test_video_input():

    video_files = [
        p for p in VIDEO_DIR.iterdir()
        if p.suffix.lower() in (
            ".mp4", ".avi", ".mov", ".mkv"
        )
    ]

    if not video_files:
        print("No video found. Testing webcam instead.")
        source = 0
    else:
        source = str(video_files[0])

    cap = open_video(source)

    print("Video properties:")
    print(get_video_properties(cap))

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            cv2.imshow("Surveillance Input", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        release_video(cap)
        cv2.destroyAllWindows()


if __name__ == "__main__":

    print("Testing image input...")
    test_image_input()

    print("Testing video/webcam input...")
    test_video_input()
