
# 📹 AI-Powered Smart Surveillance System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)

An interactive computer-vision dashboard for analyzing images and videos. It brings together YOLOv8 object detection, ByteTrack tracking, face detection, image processing, motion analysis, HOG features, and OCR in one Streamlit application.

> **Project:** [github.com/kalavanthulasekhar/AI-Smart-Surveillance-System](https://github.com/kalavanthulasekhar/AI-Smart-Surveillance-System)  
> **Status:** Local application; no hosted demo is currently available.

---

## 📌 Project Overview

The **AI-Powered Smart Surveillance and Object Detection System** is designed to automate visual monitoring and analysis using computer vision techniques.

The application processes images and recorded videos to identify objects, detect human faces, analyze motion, track moving objects, extract text, and perform various image-processing operations.

It provides a centralized Streamlit dashboard through which users can access all the implemented computer vision modules.

The system uses lightweight models and CPU-based processing to make the application accessible without requiring a dedicated GPU.

---

## 🧭 Table of Contents

- [Features](#-key-features)
- [Modules](#-project-modules)
- [Technology stack](#-technology-stack)
- [Project structure](#-project-structure)
- [Requirements](#-system-requirements)
- [Installation and setup](#-installation-and-setup)
- [Testing](#-testing)
- [Sample results](#-sample-project-results)
- [Outputs](#-generated-outputs)
- [Limitations and privacy](#-limitations)
- [Future enhancements](#-future-enhancements)
- [Author](#-author)

---

## 🎯 Project Objectives

- Develop an intelligent surveillance system using computer vision.
- Implement image processing and image segmentation techniques.
- Extract meaningful visual features using HOG.
- Detect human faces using Haar Cascade.
- Identify objects using YOLOv8.
- Detect movement using background subtraction and optical flow.
- Track objects across video frames using ByteTrack.
- Extract textual information using OCR.
- Integrate all modules into an interactive dashboard.

---

## 🚀 Key Features

- Image Processing and Enhancement
- Image Segmentation
- HOG Feature Extraction
- Face Detection using Haar Cascade
- Object Detection using YOLOv8n
- Motion Detection using MOG2
- Optical Flow using Lucas-Kanade
- Object Tracking using ByteTrack
- OCR using Tesseract
- Image and Video Analysis
- Webcam Image Capture
- Interactive Streamlit Dashboard
- CSV Reports and Processed Media Downloads

---

## 🧠 Project Modules

### 1. Image Processing

Implements various image-processing techniques to improve image quality and extract useful visual information.

**Techniques:**
- Image Resizing
- Grayscale Conversion
- Gaussian Blur
- Median Blur
- Bilateral Filtering
- Histogram Equalization
- CLAHE
- Brightness and Contrast Adjustment
- Image Sharpening
- Canny Edge Detection

### 2. Image Segmentation

Separates image regions using thresholding and morphological operations.

**Techniques:**
- Binary Thresholding
- Adaptive Thresholding
- Otsu Thresholding
- Erosion and Dilation
- Morphological Opening and Closing
- Contour Detection
- Connected Components
- Watershed Segmentation

### 3. HOG Feature Extraction

Uses Histogram of Oriented Gradients to extract shape and edge information from images.

**Implementation:**
- Image Preprocessing
- Gradient Calculation
- Gradient Magnitude and Orientation
- HOG Feature Vector Extraction
- HOG Visualization
- Feature Statistics

**Feature Configuration:**
- Image Size: 128 × 128
- Orientations: 9
- Pixels per Cell: 8 × 8
- Cells per Block: 2 × 2
- Feature Vector Length: 8100

### 4. Face Detection

Implements the Viola-Jones face detection approach using OpenCV Haar Cascade classifiers.

**Features:**
- Face Detection
- Bounding Box Visualization
- Face Cropping
- Multiple Face Detection
- Face Detection Statistics

### 5. Object Detection

Uses YOLOv8n to identify and locate objects in images and videos.

**Features:**
- Real-Time Object Detection
- Object Classification
- Bounding Box Detection
- Confidence Score Calculation
- Class-Wise Object Statistics
- Video Object Detection
- CSV Detection Reports

**Model:** YOLOv8n

**Device:** CPU

### 6. Motion Detection

Detects moving regions in video sequences using background subtraction and optical flow.

**Techniques:**
- MOG2 Background Subtraction
- Foreground Mask Generation
- Morphological Operations
- Motion Region Detection
- Contour-Based Motion Analysis
- Lucas-Kanade Optical Flow
- Motion Statistics

### 7. Object Tracking

Uses YOLOv8 with ByteTrack to maintain object identities across video frames.

**Features:**
- Persistent Object IDs
- Vehicle Tracking
- Person and Object Tracking
- Bounding Box Visualization
- Object Centroid Calculation
- Trajectory Visualization
- Unique Tracking ID Statistics
- Frame-Level CSV Reports

### 8. Optical Character Recognition (OCR)

Uses Tesseract OCR to extract textual information from images and selected video frames.

**Features:**
- Image Text Extraction
- Video Frame Text Extraction
- Grayscale Conversion
- CLAHE Enhancement
- Otsu Thresholding
- Adaptive Thresholding
- Text Bounding Boxes
- OCR Confidence Values
- Extracted Text Reports

### 9. Streamlit Dashboard

Integrates the implemented computer vision modules into a centralized application.

**Dashboard Sections:**
- System Overview
- Image Processing
- Image Segmentation
- HOG Feature Extraction
- Face Detection
- YOLO Object Detection
- Video Analytics
- Webcam

**Dashboard Capabilities:**
- Image Upload
- Video Upload
- Browser Camera Capture
- Processed Image Visualization
- Processed Video Playback
- Detection Statistics
- CSV Report Downloads
- OCR Text Downloads

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Computer Vision | OpenCV |
| Object Detection | YOLOv8n |
| Object Tracking | ByteTrack |
| Face Detection | Haar Cascade |
| Feature Extraction | HOG |
| Motion Detection | MOG2 |
| Optical Flow | Lucas-Kanade |
| OCR | Tesseract OCR |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Visualization | Matplotlib, Plotly |
| Image Processing | Pillow, scikit-image |
| Development Environment | VS Code |

---

## 📂 Project Structure

```text
AI-Smart-Surveillance-System/
├── .gitignore
├── app.py
├── config.py
├── requirements.txt
├── packages.txt
├── README.md
├── modules/
│   ├── image_processing.py
│   ├── image_segmentation.py
│   ├── feature_extraction.py
│   ├── face_detection.py
│   ├── object_detection.py
│   ├── motion_detection.py
│   ├── object_tracking.py
│   └── ocr_engine.py
├── utils/
│   ├── image_utils.py
│   ├── video_utils.py
│   └── logger.py
├── models/
│   └── haarcascade_frontalface_default.xml
├── data/
│   ├── images/
│   └── videos/
├── outputs/
│   ├── processed_images/
│   ├── processed_videos/
│   └── reports/
├── tests/
│   ├── test_image_processing.py
│   ├── test_image_segmentation.py
│   ├── test_feature_extraction.py
│   ├── test_face_detection.py
│   ├── test_object_detection.py
│   ├── test_object_detection_video.py
│   ├── test_motion_detection.py
│   ├── test_object_tracking.py
│   ├── test_ocr.py
│   └── test_input.py
```

Input media and generated outputs are local working files and are excluded from Git.

---

## 💻 System Requirements

**Hardware Requirements**
- Processor: Intel i3 or above recommended
- RAM: 8 GB or above recommended
- Storage: Sufficient space for Python dependencies, model weights and video processing
- GPU: Not mandatory

**Software Requirements**
- Windows 10/11 or compatible operating system
- Python 3.10 or 3.11 recommended
- Visual Studio Code
- Git
- Tesseract OCR
- Modern web browser

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/kalavanthulasekhar/AI-Smart-Surveillance-System.git
```

### Step 2: Navigate to Project Directory

```bash
cd AI-Smart-Surveillance-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Install Tesseract OCR (for OCR features)

Install the Tesseract OCR application separately; `pytesseract` is a Python wrapper and does not install the OCR engine. On Streamlit Community Cloud, the root-level `packages.txt` installs the Linux Tesseract engine, English language data, and OpenCV's required Linux libraries.

On Windows, a common installation path is:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

Verify installation:

```powershell
tesseract --version
```

### Step 7: Download YOLO Model

The project uses YOLOv8n (`yolov8n.pt`). The model weights are excluded from this repository; Ultralytics can download them automatically on first use, which requires an internet connection.

### Step 8: Run the Application

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

---

## 🧪 Testing

The `tests/` directory contains standalone module test scripts. Run them individually from the project root:

```powershell
python tests/test_image_processing.py
python tests/test_image_segmentation.py
python tests/test_feature_extraction.py
python tests/test_face_detection.py
python tests/test_object_detection.py
python tests/test_object_detection_video.py
python tests/test_motion_detection.py
python tests/test_object_tracking.py
python tests/test_ocr.py
```

Some scripts need input files in `data/images/` or `data/videos/`; the input media is not included in Git. OCR tests additionally require the Tesseract engine, and detection tests may download the YOLO weights on first use. The input preview script (`python tests/test_input.py`) opens desktop windows and can use a webcam.

---

## 📊 Sample Project Results

The following results were obtained during testing with the project's sample traffic video and test images.

| Module | Test Result |
|---|---|
| Image Processing | Image enhancement and filtering operations executed successfully |
| Image Segmentation | Otsu thresholding, contours and connected components executed |
| HOG Feature Extraction | 8100-dimensional feature vector generated |
| Face Detection | 1 face detected in the tested image |
| YOLO Object Detection | Person detected with 92.03% confidence in the tested image |
| Motion Detection | 530 video frames processed |
| Object Tracking | 141 unique tracking IDs observed |
| OCR | 36 video frames analyzed and 134 word detections recorded |

**Note:** These are results from specific test inputs, not general accuracy benchmarks. Tracking IDs are not guaranteed to represent ground-truth unique objects, and OCR detections can include false positives.

---

## 📁 Generated Outputs

The application generates different outputs depending on the selected module.

**Processed Images**
- Enhanced images
- Segmentation results
- Face detection images
- YOLO annotated images
- HOG visualizations
- OCR annotated images

**Processed Videos**
- YOLO detection videos
- Motion detection videos
- Object tracking videos
- OCR processed videos

**Reports**
- Object detection CSV
- Motion detection CSV
- Object tracking CSV
- OCR CSV
- Extracted OCR text
- HOG feature vectors

Generated outputs are stored in the `outputs/` directory.

---

## ⚡ Performance Optimization

The project is designed to work on CPU-based systems.

Performance optimization techniques include:

- Lightweight YOLOv8n model.
- CPU-based model inference.
- Video frame skipping.
- Image and video resizing.
- Lazy loading of machine learning models.
- Selected-frame OCR processing.
- Efficient NumPy and OpenCV operations.

Actual processing speed depends on the hardware and input media.

---

## ⚠️ Limitations

- Object detection depends on image quality, lighting and camera angle.
- ByteTrack IDs may change if an object disappears and is reacquired.
- OCR accuracy depends on text clarity, size and background.
- Haar Cascade detection may miss faces at unusual angles or under poor lighting.
- CPU inference may be slower for high-resolution or long videos.
- Browser camera capture and continuous streaming depend on deployment and browser support.

Uploaded media and webcam frames are processed by the machine running the Streamlit app. If you deploy the app on a server, that server receives the media; review your deployment's access and data-retention settings. This project is intended for educational and demonstration purposes and is not a safety-critical surveillance solution.

---

## 🔮 Future Enhancements

- Real-time CCTV integration.
- Improved license plate recognition.
- Region-of-interest monitoring.
- Automated surveillance alerts.
- Event logging and searchable history.
- Advanced dashboard analytics.
- Cloud-based deployment.
- Evaluation using labelled datasets and formal performance metrics.

---

## 👨‍💻 Author

**Kalavanthula Sekhar**

AI & Machine Learning Engineer | Python Developer | Computer Vision Enthusiast

### Areas of Interest
- Artificial Intelligence
- Machine Learning
- Deep Learning
- Computer Vision
- Natural Language Processing
- Generative AI

---

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ on GitHub.

Contributions, suggestions and feedback are welcome.

---

**Built with Python, OpenCV, YOLOv8, ByteTrack and Streamlit.**
