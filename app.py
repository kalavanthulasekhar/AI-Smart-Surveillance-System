
import gc
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from PIL import Image
from skimage.feature import hog
from skimage import exposure

from config import (
    PROJECT_NAME,
    IMAGE_DIR,
    VIDEO_DIR,
    OUTPUT_DIR,
    PROCESSED_IMAGE_DIR,
    PROCESSED_VIDEO_DIR,
    REPORT_DIR,
    MODEL_DIR,
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    YOLO_IOU,
    MAX_VIDEO_WIDTH,
    HAAR_CASCADE_PATH,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Surveillance Dashboard",
    page_icon="📹",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --surface: #0e1726;
        --surface-raised: #142033;
        --line: rgba(148, 163, 184, 0.16);
        --muted: #91a0b7;
        --accent: #39d9a3;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 75% -10%, rgba(32, 111, 103, 0.18), transparent 36%),
            linear-gradient(145deg, #0a111d 0%, #0e1726 55%, #101a2b 100%);
        color: #e7edf5;
    }

    [data-testid="stHeader"] {
        background: rgba(10, 17, 29, 0.75);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 1.65rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1321 0%, #101a2b 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.4rem;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 4px 20px;
    }

    .brand-mark {
        display: grid;
        place-items: center;
        width: 44px;
        height: 44px;
        border: 1px solid rgba(57, 217, 163, 0.35);
        border-radius: 14px;
        background: linear-gradient(145deg, rgba(57, 217, 163, 0.2), rgba(71, 116, 255, 0.12));
        font-size: 1.35rem;
    }

    .brand-name {
        color: #f2f6fb;
        font-size: 0.98rem;
        font-weight: 750;
        letter-spacing: 0.01em;
    }

    .brand-caption {
        color: var(--muted);
        font-size: 0.74rem;
        margin-top: 3px;
    }

    .app-topline {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 0 0 1.25rem;
        color: var(--muted);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    .online-pill, .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 7px 11px;
        border: 1px solid rgba(57, 217, 163, 0.25);
        border-radius: 999px;
        background: rgba(57, 217, 163, 0.08);
        color: #8cf0ca;
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .online-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: var(--accent);
        box-shadow: 0 0 12px rgba(57, 217, 163, 0.8);
    }

    .page-heading {
        margin: 0 0 1.35rem;
    }

    .page-eyebrow {
        margin-bottom: 0.45rem;
        color: #6ee7bd;
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .page-heading h1 {
        margin: 0;
        color: #f2f6fb;
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        font-weight: 780;
        letter-spacing: -0.045em;
    }

    .page-heading p {
        max-width: 760px;
        margin: 0.5rem 0 0;
        color: var(--muted);
        font-size: 0.96rem;
        line-height: 1.55;
    }

    .dashboard-hero {
        position: relative;
        overflow: hidden;
        margin: 0 0 1.25rem;
        padding: clamp(1.5rem, 4vw, 2.5rem);
        border: 1px solid rgba(99, 215, 187, 0.18);
        border-radius: 22px;
        background:
            radial-gradient(circle at 85% 20%, rgba(57, 217, 163, 0.18), transparent 27%),
            linear-gradient(120deg, #14283a, #122033 60%, #17273a);
    }

    .hero-kicker {
        margin-bottom: 0.8rem;
        color: #7deac3;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    .dashboard-hero h1 {
        max-width: 700px;
        margin: 0;
        color: #f4f8fc;
        font-size: clamp(2rem, 4.5vw, 3.25rem);
        font-weight: 800;
        letter-spacing: -0.055em;
        line-height: 1.04;
    }

    .dashboard-hero p {
        max-width: 670px;
        margin: 0.9rem 0 1.35rem;
        color: #b0bfd0;
        font-size: 1rem;
        line-height: 1.6;
    }

    .hero-pill {
        color: #c3d1e2;
        border-color: var(--line);
        background: rgba(9, 17, 29, 0.4);
    }

    .module-card {
        display: flex;
        align-items: center;
        gap: 13px;
        min-height: 92px;
        margin-bottom: 12px;
        padding: 15px;
        border: 1px solid var(--line);
        border-radius: 15px;
        background: linear-gradient(145deg, rgba(20, 32, 51, 0.94), rgba(15, 26, 42, 0.94));
        transition: border-color 150ms ease, transform 150ms ease;
    }

    .module-card:hover {
        border-color: rgba(57, 217, 163, 0.45);
        transform: translateY(-2px);
    }

    .module-icon {
        display: grid;
        flex: 0 0 42px;
        place-items: center;
        width: 42px;
        height: 42px;
        border: 1px solid rgba(57, 217, 163, 0.18);
        border-radius: 12px;
        background: rgba(57, 217, 163, 0.08);
        font-size: 1.15rem;
    }

    .module-copy {
        min-width: 0;
        flex: 1;
    }

    .module-copy strong {
        display: block;
        color: #e8eff7;
        font-size: 0.9rem;
    }

    .module-copy span {
        display: block;
        margin-top: 4px;
        color: var(--muted);
        font-size: 0.76rem;
        line-height: 1.4;
    }

    .module-state {
        color: #73e5bb;
        font-size: 0.61rem;
        font-weight: 800;
        letter-spacing: 0.08em;
    }

    div[data-testid="stMetric"] {
        min-height: 112px;
        padding: 17px 18px;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: linear-gradient(145deg, rgba(20, 32, 51, 0.96), rgba(16, 27, 44, 0.96));
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.12);
    }

    div[data-testid="stMetricLabel"] {
        color: #9cacc1;
        font-size: 0.8rem;
        font-weight: 650;
    }

    div[data-testid="stMetricValue"] {
        color: #f3f7fb;
        font-weight: 760;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--line);
        border-radius: 16px;
        background: rgba(18, 30, 48, 0.68);
    }

    .stButton > button, .stDownloadButton > button {
        min-height: 2.65rem;
        border: 1px solid rgba(129, 153, 182, 0.25);
        border-radius: 10px;
        background: #17263a;
        color: #e8eff7;
        font-weight: 650;
        transition: all 150ms ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: rgba(57, 217, 163, 0.65);
        background: #1b3143;
        color: #9cf0d0;
        transform: translateY(-1px);
    }

    .stButton > button[kind="primary"] {
        border-color: #31c995;
        background: linear-gradient(100deg, #149d78, #23b989);
        color: #061b16;
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed rgba(139, 165, 194, 0.38);
        border-radius: 14px;
        background: rgba(15, 26, 42, 0.68);
    }

    [data-testid="stRadio"] label {
        color: #c2cede;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.38rem 0.48rem;
        border-radius: 9px;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(130, 155, 185, 0.1);
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    h2, h3 {
        color: #ecf2f8;
        letter-spacing: -0.025em;
    }

    p, label, [data-testid="stCaptionContainer"] {
        color: #a6b4c7;
    }

    @media (max-width: 700px) {
        .block-container {
            padding-top: 1rem;
        }

        .app-topline {
            font-size: 0.6rem;
        }

        .dashboard-hero {
            border-radius: 16px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-topline">
        <span>AI surveillance · operations console</span>
        <span class="online-pill"><span class="online-dot"></span> System ready</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DIRECTORY SETUP
# =========================================================

for directory in [
    IMAGE_DIR,
    VIDEO_DIR,
    OUTPUT_DIR,
    PROCESSED_IMAGE_DIR,
    PROCESSED_VIDEO_DIR,
    REPORT_DIR,
]:
    Path(directory).mkdir(parents=True, exist_ok=True)


# =========================================================
# GENERAL HELPERS
# =========================================================

def render_page_header(title, description):
    st.markdown(
        f"""
        <div class="page-heading">
            <div class="page-eyebrow">Vision workspace</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page_name):
    st.session_state["main_navigation"] = page_name


def pil_to_bgr(image):
    """Convert uploaded PIL image to OpenCV BGR."""
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_uploaded_file(uploaded_file, destination):
    """Save Streamlit upload to a local project path."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with open(destination, "wb") as file:
        file.write(uploaded_file.getbuffer())

    return destination


def resize_for_display(image, max_width=1000):
    height, width = image.shape[:2]

    if width <= max_width:
        return image

    scale = max_width / width

    return cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def show_image_comparison(original, processed):
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            bgr_to_rgb(original),
            caption="Original Image",
            width="stretch",
        )

    with col2:
        st.image(
            bgr_to_rgb(processed),
            caption="Processed Image",
            width="stretch",
        )


def download_file(path, label, mime=None):
    path = Path(path)

    if not path.exists():
        st.warning("Output file is not available.")
        return

    with open(path, "rb") as file:
        st.download_button(
            label=label,
            data=file.read(),
            file_name=path.name,
            mime=mime or "application/octet-stream",
        )


def save_image_output(image, filename):
    path = Path(PROCESSED_IMAGE_DIR) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return path


def save_uploaded_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    return pil_to_bgr(image)


def save_uploaded_video(uploaded_file):
    suffix = Path(uploaded_file.name).suffix or ".mp4"
    path = Path(VIDEO_DIR) / f"dashboard_upload{suffix}"

    return save_uploaded_file(uploaded_file, path)


def show_video_result(path):
    path = Path(path)

    if path.exists():
        st.video(str(path))
        download_file(
            path,
            "Download processed video",
            "video/mp4",
        )
    else:
        st.error(f"Processed video was not created: {path}")


# =========================================================
# MODEL LOADERS
# =========================================================

@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_yolo_model():
    from ultralytics import YOLO
    return YOLO(str(YOLO_MODEL))


@st.cache_resource(show_spinner="Loading face detection model...")
def load_face_cascade():
    cascade = cv2.CascadeClassifier(str(HAAR_CASCADE_PATH))

    if cascade.empty():
        raise RuntimeError(
            "Haar Cascade file could not be loaded. "
            "Check models/haarcascade_frontalface_default.xml"
        )

    return cascade


# =========================================================
# IMAGE PROCESSING
# =========================================================

def image_processing_page():
    render_page_header(
        "Image Processing",
        "Resize, enhance, filter, sharpen and detect edges in images."
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="image_processing_upload",
    )

    if uploaded is None:
        st.info("Upload an image to begin.")
        return

    original = save_uploaded_image(uploaded)

    operation = st.selectbox(
        "Select operation",
        [
            "Resize",
            "Grayscale",
            "Gaussian Blur",
            "Median Blur",
            "Bilateral Filter",
            "Histogram Equalization",
            "CLAHE",
            "Brightness and Contrast",
            "Sharpen",
            "Canny Edge Detection",
        ],
    )

    result = original.copy()

    if operation == "Resize":
        width = st.slider("Width", 100, 1280, 640)
        height = st.slider("Height", 100, 1280, 480)
        result = cv2.resize(original, (width, height))

    elif operation == "Grayscale":
        result = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )

    elif operation == "Gaussian Blur":
        kernel = st.select_slider(
            "Kernel size",
            options=[3, 5, 7, 9, 11],
            value=5,
        )
        result = cv2.GaussianBlur(
            original, (kernel, kernel), 0
        )

    elif operation == "Median Blur":
        kernel = st.select_slider(
            "Kernel size",
            options=[3, 5, 7, 9],
            value=5,
        )
        result = cv2.medianBlur(original, kernel)

    elif operation == "Bilateral Filter":
        result = cv2.bilateralFilter(
            original, 9, 75, 75
        )

    elif operation == "Histogram Equalization":
        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )
        result = cv2.equalizeHist(gray)

    elif operation == "CLAHE":
        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        result = clahe.apply(gray)

    elif operation == "Brightness and Contrast":
        alpha = st.slider(
            "Contrast",
            0.5, 3.0, 1.2, 0.1
        )
        beta = st.slider(
            "Brightness",
            -100, 100, 20
        )
        result = cv2.convertScaleAbs(
            original, alpha=alpha, beta=beta
        )

    elif operation == "Sharpen":
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ])
        result = cv2.filter2D(
            original, -1, kernel
        )

    elif operation == "Canny Edge Detection":
        threshold1 = st.slider(
            "Lower threshold", 0, 255, 100
        )
        threshold2 = st.slider(
            "Upper threshold", 0, 255, 200
        )
        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )
        result = cv2.Canny(
            gray, threshold1, threshold2
        )

    show_image_comparison(original, result)

    output = save_image_output(
        result,
        "dashboard_image_processed.jpg",
    )
    download_file(output, "Download processed image", "image/jpeg")


# =========================================================
# IMAGE SEGMENTATION
# =========================================================

def segmentation_page():
    render_page_header(
        "Image Segmentation",
        "Separate foreground regions using thresholding, morphology and contours."
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="segmentation_upload",
    )

    if uploaded is None:
        st.info("Upload an image to perform segmentation.")
        return

    original = save_uploaded_image(uploaded)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)

    method = st.selectbox(
        "Segmentation method",
        [
            "Otsu Threshold",
            "Adaptive Threshold",
            "Binary Threshold",
            "Canny Edges",
            "Morphological Opening",
            "Morphological Closing",
            "Contour Detection",
            "Connected Components",
        ],
    )

    if method == "Otsu Threshold":
        _, result = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

    elif method == "Adaptive Threshold":
        result = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

    elif method == "Binary Threshold":
        threshold = st.slider(
            "Threshold value", 0, 255, 127
        )
        _, result = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY,
        )

    elif method == "Canny Edges":
        result = cv2.Canny(gray, 100, 200)

    elif method in [
        "Morphological Opening",
        "Morphological Closing",
    ]:
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        kernel = np.ones((3, 3), np.uint8)

        operation = (
            cv2.MORPH_OPEN
            if method == "Morphological Opening"
            else cv2.MORPH_CLOSE
        )

        result = cv2.morphologyEx(
            binary, operation, kernel
        )

    elif method == "Contour Detection":
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        result = original.copy()
        cv2.drawContours(
            result, contours, -1, (0, 255, 0), 2
        )
        st.metric("Contours detected", len(contours))

    else:
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(binary)
        )

        result = np.zeros_like(original)

        for index in range(1, count):
            color = np.random.randint(
                0, 255, size=3
            ).tolist()
            result[labels == index] = color

        st.metric(
            "Connected components",
            max(count - 1, 0),
        )

    show_image_comparison(original, result)

    output = save_image_output(
        result,
        "dashboard_segmentation.jpg",
    )
    download_file(output, "Download segmentation result", "image/jpeg")


# =========================================================
# HOG FEATURE EXTRACTION
# =========================================================

def hog_page():
    render_page_header(
        "HOG Feature Extraction",
        "Extract Histogram of Oriented Gradients features from an image."
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="hog_upload",
    )

    if uploaded is None:
        st.info("Upload an image to extract HOG features.")
        return

    image = save_uploaded_image(uploaded)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (128, 128))

    features, hog_image = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )

    hog_image = exposure.rescale_intensity(
        hog_image,
        in_range=(0, 10),
    )

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            gray,
            caption="Grayscale Input",
            width="stretch",
        )

    with col2:
        st.image(
            hog_image,
            caption="HOG Visualization",
            width="stretch",
        )

    st.metric("Feature vector length", len(features))
    st.metric(
        "Non-zero features",
        int(np.count_nonzero(features)),
    )

    st.write("Feature statistics")

    stats = pd.DataFrame({
        "Metric": ["Mean", "Standard deviation", "Minimum", "Maximum"],
        "Value": [
            float(np.mean(features)),
            float(np.std(features)),
            float(np.min(features)),
            float(np.max(features)),
        ],
    })

    st.dataframe(stats, width="stretch")

    output_path = (
        Path(REPORT_DIR) / "dashboard_hog_features.npy"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, features)

    download_file(
        output_path,
        "Download HOG feature vector",
        "application/octet-stream",
    )


# =========================================================
# FACE DETECTION
# =========================================================

def face_detection_page():
    render_page_header(
        "Face Detection",
        "Detect faces in a still image with the built-in Haar cascade classifier.",
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="face_upload",
    )

    if uploaded is None:
        st.info("Upload an image to detect faces.")
        return

    original = save_uploaded_image(uploaded)

    try:
        cascade = load_face_cascade()

        gray = cv2.cvtColor(
            original, cv2.COLOR_BGR2GRAY
        )
        gray = cv2.equalizeHist(gray)

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )

        result = original.copy()

        for index, (x, y, width, height) in enumerate(faces):
            cv2.rectangle(
                result,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                result,
                f"Face {index + 1}",
                (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                bgr_to_rgb(original),
                caption="Original",
                width="stretch",
            )

        with col2:
            st.image(
                bgr_to_rgb(result),
                caption="Face Detection",
                width="stretch",
            )

        st.metric("Faces detected", len(faces))

        output = save_image_output(
            result,
            "dashboard_face_detection.jpg",
        )
        download_file(output, "Download face detection result", "image/jpeg")

    except Exception as exc:
        st.error(f"Face detection failed: {exc}")


# =========================================================
# YOLO OBJECT DETECTION
# =========================================================

def object_detection_page():
    render_page_header(
        "YOLOv8 Object Detection",
        "Find and classify objects in an image using the local YOLOv8 model.",
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="yolo_upload",
    )

    if uploaded is None:
        st.info("Upload an image to detect objects.")
        return

    image = save_uploaded_image(uploaded)

    confidence = st.slider(
        "Detection confidence",
        0.10, 0.90,
        float(YOLO_CONFIDENCE),
        0.05,
    )

    if st.button("Run YOLO Detection", type="primary"):
        try:
            model = load_yolo_model()

            with st.spinner("Detecting objects on CPU..."):
                results = model.predict(
                    source=image,
                    conf=confidence,
                    iou=YOLO_IOU,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                )

            result = results[0]
            annotated = result.plot()

            show_image_comparison(image, annotated)

            rows = []

            if result.boxes is not None:
                boxes = result.boxes

                for box in boxes:
                    class_id = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().numpy().astype(int)
                    )

                    rows.append({
                        "class_name": model.names[class_id],
                        "confidence": round(score, 4),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    })

            st.metric("Objects detected", len(rows))

            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, width="stretch")

                counts = (
                    df["class_name"]
                    .value_counts()
                    .rename_axis("Class")
                    .reset_index(name="Count")
                )

                st.plotly_chart(
                    px.bar(
                        counts,
                        x="Class",
                        y="Count",
                        title="Detected Objects by Class",
                    ),
                    width="stretch",
                )

                csv_path = (
                    Path(REPORT_DIR)
                    / "dashboard_object_detection.csv"
                )
                csv_path.parent.mkdir(
                    parents=True, exist_ok=True
                )
                df.to_csv(csv_path, index=False)
                download_file(
                    csv_path,
                    "Download detection report",
                    "text/csv",
                )

            else:
                st.info("No objects were detected.")

            output = save_image_output(
                annotated,
                "dashboard_yolo_detection.jpg",
            )
            download_file(
                output,
                "Download annotated image",
                "image/jpeg",
            )

        except Exception as exc:
            st.error(f"YOLO detection failed: {exc}")


# =========================================================
# VIDEO ANALYTICS
# =========================================================

def video_analytics_page():
    render_page_header(
        "Video Analytics",
        "Run YOLO detection, motion detection, tracking and OCR on recorded videos."
    )

    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_analytics_upload",
    )

    if uploaded is None:
        st.info("Upload a video to begin video analytics.")
        return

    video_path = save_uploaded_video(uploaded)

    st.video(uploaded)

    analysis = st.selectbox(
        "Choose video analysis",
        [
            "YOLO Object Detection",
            "Motion Detection",
            "Object Tracking",
            "OCR Video Extraction",
        ],
    )

    frame_skip = st.slider(
        "Frame skip",
        1, 5, 2,
        help="Higher values reduce CPU processing time.",
    )

    if analysis == "OCR Video Extraction":
        frame_interval = st.slider(
            "OCR frame interval",
            5, 120, 30,
        )

    if st.button("Start Video Analysis", type="primary"):
        try:
            with st.spinner(
                f"Running {analysis}. Please wait..."
            ):
                if analysis == "YOLO Object Detection":
                    from modules.object_detection import (
                        get_object_detector,
                    )

                    detector = get_object_detector()
                    results = detector.detect_video(
                        video_path,
                        frame_skip=frame_skip,
                    )

                elif analysis == "Motion Detection":
                    from modules.motion_detection import (
                        MotionDetector,
                    )

                    detector = MotionDetector()
                    results = detector.process_video(
                        video_path,
                        frame_skip=frame_skip,
                    )

                elif analysis == "Object Tracking":
                    from modules.object_tracking import (
                        ObjectTracker,
                    )

                    tracker = ObjectTracker()
                    results = tracker.process_video(
                        video_path,
                        frame_skip=frame_skip,
                    )

                else:
                    from modules.ocr_engine import (
                        OCRProcessor,
                    )

                    processor = OCRProcessor(
                        min_confidence=60
                    )
                    results = processor.process_video(
                        video_path,
                        frame_interval=frame_interval,
                        method="otsu",
                        psm=6,
                    )

            st.success("Video analysis completed.")

            st.subheader("Analysis Statistics")

            metric_cols = st.columns(3)
            metric_items = [
                (key, value)
                for key, value in results.items()
                if isinstance(value, (int, float))
            ]

            for index, (key, value) in enumerate(
                metric_items[:6]
            ):
                with metric_cols[index % 3]:
                    st.metric(
                        key.replace("_", " ").title(),
                        value,
                    )

            if "class_counts" in results:
                st.subheader("Unique Tracked Objects")
                st.json(results["class_counts"])

            if "output_video" in results:
                show_video_result(results["output_video"])

            if "report_path" in results:
                report_path = Path(results["report_path"])
                if report_path.exists():
                    download_file(
                        report_path,
                        "Download analysis CSV report",
                        "text/csv",
                    )

            if "text_path" in results:
                download_file(
                    results["text_path"],
                    "Download extracted OCR text",
                    "text/plain",
                )

        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")


# =========================================================
# WEBCAM SNAPSHOT DETECTION
# =========================================================

def webcam_page():
    render_page_header(
        "Live Webcam Surveillance",
        "Live browser-camera stream with YOLOv8 object detection and ByteTrack IDs."
    )

    try:
        from streamlit_webrtc import (
            webrtc_streamer,
            VideoProcessorBase,
        )
        import av
        from ultralytics import YOLO

    except ImportError:
        st.error(
            "Live webcam dependencies are missing. Run: "
            "pip install streamlit-webrtc av"
        )
        return

    class LiveObjectProcessor(VideoProcessorBase):
        def __init__(self):
            self.model = YOLO(str(YOLO_MODEL))
            self.frame_count = 0

        def recv(self, video_frame):
            frame = video_frame.to_ndarray(
                format="bgr24"
            )

            self.frame_count += 1

            results = self.model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=YOLO_CONFIDENCE,
                iou=YOLO_IOU,
                imgsz=640,
                device="cpu",
                verbose=False,
            )

            result = results[0]
            annotated = result.plot()

            cv2.putText(
                annotated,
                "LIVE SURVEILLANCE",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            return av.VideoFrame.from_ndarray(
                annotated,
                format="bgr24",
            )

    st.warning(
        "Allow camera access in your browser. "
        "Live inference runs on your computer's CPU."
    )

    webrtc_streamer(
        key="smart-surveillance-live",
        video_processor_factory=LiveObjectProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )

    st.caption(
        "Tracking IDs are maintained during the active stream. "
        "They may reset when the stream is restarted."
    )


# =========================================================
# SYSTEM OVERVIEW
# =========================================================

def home_page():
    st.markdown(
        """
        <section class="dashboard-hero">
            <div class="hero-kicker">AI-powered · privacy-first · local inference</div>
            <h1>See what matters.<br>Act with confidence.</h1>
            <p>
                A unified computer-vision workspace for image inspection,
                object detection, video analytics and live camera monitoring.
            </p>
            <span class="hero-pill">YOLOv8 · OpenCV · ByteTrack</span>
        </section>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Vision workflows", "08", "Ready to use")
    col2.metric("Input channels", "03", "Image · video · camera")
    col3.metric("Inference", "LOCAL", "CPU processing")
    col4.metric("Workspace", "ACTIVE", "All systems ready")

    st.markdown("### Start a workflow")
    st.caption("Jump straight into a workspace. Your files stay on this machine.")

    action_cols = st.columns(4)
    quick_actions = [
        ("🖼️  Process image", "Image Processing"),
        ("🎯  Detect objects", "YOLO Object Detection"),
        ("🎞️  Analyze video", "Video Analytics"),
        ("📡  Live webcam", "Webcam"),
    ]

    for column, (label, destination) in zip(action_cols, quick_actions):
        with column:
            st.button(
                label,
                key=f"quick_{destination}",
                width="stretch",
                on_click=navigate_to,
                args=(destination,),
            )

    st.markdown("### Vision workspaces")

    module_data = [
        ("🖼️", "Image Processing", "Enhance, filter and inspect image details"),
        ("🧩", "Image Segmentation", "Thresholding, contours and components"),
        ("📐", "HOG Features", "Visualize gradient-based image features"),
        ("🙂", "Face Detection", "Find faces with a cascade classifier"),
        ("🎯", "YOLO Detection", "Detect and classify objects in images"),
        ("🎞️", "Video Analytics", "Analyze motion, objects, tracks and text"),
        ("📡", "Live Webcam", "Stream live detections with tracking IDs"),
        ("🔎", "OCR", "Extract text from images and video frames"),
    ]

    columns = st.columns(2)

    for index, (icon, name, description) in enumerate(module_data):
        with columns[index % 2]:
            st.markdown(
                f"""
                <div class="module-card">
                    <div class="module-icon">{icon}</div>
                    <div class="module-copy">
                        <strong>{name}</strong>
                        <span>{description}</span>
                    </div>
                    <div class="module-state">READY</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("About privacy and local processing"):
        st.write(
            "Image and video analysis runs with the models installed in this "
            "project environment. Uploaded media is written to the configured "
            "local data and output folders."
        )


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

pages = {
    "System Overview": home_page,
    "Image Processing": image_processing_page,
    "Image Segmentation": segmentation_page,
    "HOG Feature Extraction": hog_page,
    "Face Detection": face_detection_page,
    "YOLO Object Detection": object_detection_page,
    "Video Analytics": video_analytics_page,
    "Webcam": webcam_page,
}

page_icons = {
    "System Overview": "🏠",
    "Image Processing": "🖼️",
    "Image Segmentation": "🧩",
    "HOG Feature Extraction": "📐",
    "Face Detection": "🙂",
    "YOLO Object Detection": "🎯",
    "Video Analytics": "🎞️",
    "Webcam": "📡",
}

st.sidebar.markdown(
    """
    <div class="sidebar-brand">
        <div class="brand-mark">📹</div>
        <div>
            <div class="brand-name">Smart Surveillance</div>
            <div class="brand-caption">Computer vision platform</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_page = st.sidebar.radio(
    "Navigation",
    list(pages.keys()),
    format_func=lambda page: f"{page_icons[page]}  {page}",
    label_visibility="collapsed",
    key="main_navigation",
)

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="online-pill"><span class="online-dot"></span> '
    'Local system ready</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("YOLOv8n · CPU inference")
st.sidebar.caption("OpenCV · Streamlit · ByteTrack")

if st.sidebar.button(
    "Clear cached models",
    width="stretch",
):
    load_yolo_model.clear()
    load_face_cascade.clear()
    gc.collect()
    st.sidebar.success("Model cache cleared.")

st.sidebar.divider()
st.sidebar.caption("AI-Powered Smart Surveillance System")

# Render selected page.
pages[selected_page]()
