
from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_NAME = "AI-Powered Smart Surveillance System"

BASE_DIR = Path(__file__).resolve().parent

# Directory configuration
DATA_DIR = BASE_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
VIDEO_DIR = DATA_DIR / "videos"

OUTPUT_DIR = BASE_DIR / "outputs"
PROCESSED_IMAGE_DIR = OUTPUT_DIR / "processed_images"
PROCESSED_VIDEO_DIR = OUTPUT_DIR / "processed_videos"
REPORT_DIR = OUTPUT_DIR / "reports"

MODEL_DIR = BASE_DIR / "models"

# Create directories automatically
DIRECTORIES = [
    IMAGE_DIR,
    VIDEO_DIR,
    PROCESSED_IMAGE_DIR,
    PROCESSED_VIDEO_DIR,
    REPORT_DIR,
    MODEL_DIR
]

for directory in DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)

# Image configuration
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# YOLO configuration
YOLO_MODEL = "yolov8n.pt"
YOLO_CONFIDENCE = 0.40
YOLO_IOU = 0.45

# Face detection configuration
HAAR_CASCADE_PATH = (
    MODEL_DIR / "haarcascade_frontalface_default.xml"
)

FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 5

# Motion detection configuration
MOTION_HISTORY = 500
MOTION_THRESHOLD = 25
MOTION_DETECT_SHADOWS = False

# Video configuration
VIDEO_FRAME_SKIP = 2
MAX_VIDEO_WIDTH = 640

# OCR configuration
OCR_LANGUAGE = "eng"

# Dashboard configuration
APP_TITLE = "Smart Surveillance AI"
APP_ICON = "📹"

print("Project configuration loaded successfully.")
