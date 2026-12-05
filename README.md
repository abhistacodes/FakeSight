# FakeSight 🔍

### AI-Generated Image & Face Manipulation Detection

FakeSight is a web-based image authenticity analysis application that uses deep learning to identify AI-generated images and detect potentially manipulated or deepfake faces.

Users can upload an image through a web interface and receive two independent analyses: whole-image AI-generation detection and face-level manipulation detection.

---

## 🚀 Features

- **AI-Generated Image Detection:** Analyzes the entire image using a ConvNeXtV2 model to estimate whether it is real or AI-generated.
- **Face Detection:** Detects multiple faces in a single image using OpenCV's YuNet face detector.
- **Face Manipulation Detection:** Analyzes each detected face independently using an Xception-based classifier.
- **Multiple Face Support:** Displays individual manipulation-detection results for every detected face.
- **Image Preview:** Preview the selected image before analysis.
- **Drag-and-Drop Upload:** Upload images through an interactive interface.
- **Real-Time Analysis:** Connects a React frontend to a FastAPI backend.
- **Input Validation:** Supports JPG, JPEG, PNG, and WEBP images, with a maximum upload size of 15 MB.

## 🧠 Models & Technologies

### Detection Models

| Component | Model / Technology | Purpose |
|---|---|---|
| AI Image Detection | ConvNeXtV2-Base | Detects AI-generated images |
| Face Detection | OpenCV YuNet | Locates faces in images |
| Face Manipulation Detection | Xception | Classifies detected faces as REAL or FAKE |

### Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React.js, Vite, CSS |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, Torchvision, timm |
| Computer Vision | OpenCV, YuNet |
| Image Processing | Pillow, NumPy |
| API Communication | REST API |

## 🏗️ System Architecture

```text
                  USER
                    |
                    v
          +--------------------+
          |   React Frontend   |
          |   (Vite + CSS)     |
          +--------------------+
                    |
                    | Image Upload
                    v
          +--------------------+
          |    FastAPI API     |
          |  /api/analyze      |
          +--------------------+
                    |
                    v
          +--------------------+
          | Image Analysis     |
          |     Service        |
          +--------------------+
                    |
          +---------+----------+
          |                    |
          v                    v
 +------------------+  +------------------+
 | ConvNeXtV2       |  | YuNet Face       |
 | AI Image         |  | Detection        |
 | Detection        |  +------------------+
 +------------------+           |
                                v
                       +------------------+
                       | Xception Model   |
                       | Face Manipulation|
                       | Detection        |
                       +------------------+
                                |
          +---------------------+
          |
          v
 +--------------------------+
 | Analysis Results         |
 | AI Image Scores          |
 | Per-Face REAL / FAKE     |
 | Predictions              |
 +--------------------------+
          |
          v
 +--------------------------+
 | React Results Dashboard  |
 +--------------------------+
```

## 📂 Project Structure

```text
FakeSight/
│
├── backend/
│   ├── main.py
│   │
│   ├── models/
│   │   ├── ai_detector/
│   │   │   ├── convnext.py
│   │   │   └── transforms.py
│   │   │
│   │   └── face_detector/
│   │       ├── xception.py
│   │       └── transforms.py
│   │
│   ├── services/
│   │   ├── ai_image_analyzer.py
│   │   ├── face_detector.py
│   │   ├── face_analyzer.py
│   │   └── image_analysis_service.py
│   │
│   └── routes/
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   │
│   ├── package.json
│   └── index.html
│
├── evaluation/
│   └── test_images/
│
├── README.md
└── .gitignore
```

*The structure above highlights the main application components. Additional test files, configuration files, and model directories may also be present.*

