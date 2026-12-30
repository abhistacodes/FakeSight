# FakeSight 🔍

### AI-Generated Image & Face Manipulation Detection

FakeSight is a web-based image authenticity analysis application that uses deep learning to identify AI-generated images and detect potentially manipulated or deepfake faces.

Users can upload an image through a web interface and receive two independent analyses: whole-image AI-generation detection and face-level manipulation detection.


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
|   └── results/
│
├── README.md
|
└── .gitignore
```

*The structure above highlights the main application components. Additional test files, configuration files, and model directories may also be present.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/abhistacodes/FakeSight.git

cd FakeSight
```

### 2. Set Up the Python Environment

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

Install the backend dependencies:

```bash
pip install torch torchvision timm fastapi uvicorn python-multipart opencv-python pillow numpy
```

### 3. Configure Model Checkpoints

FakeSight requires three model checkpoint files.

Place them in the following locations:

```text
backend/models/
│
├── ai_detector/
│   └── AI Images Detector/
│       └── checkpoints/
│           └── checkpoint_phase2.pth
│
└── face_detector/
    ├── xception_model.pt
    └── face_detection_yunet.onnx
```

**AI Image Detection Checkpoint**

The ConvNeXtV2 checkpoint is obtained from:

[ xRayon/convnext-ai-images-detector – Hugging Face ](https://huggingface.co/xRayon/convnext-ai-images-detector)

Download the required `checkpoint_phase2.pth` file and place it in the specified directory.

**Face Detection Checkpoint**

The YuNet ONNX model must be placed at:

`backend/models/face_detector/face_detection_yunet.onnx`

**Face Manipulation Checkpoint**

The Xception checkpoint must be placed at:

`backend/models/face_detector/xception_model.pt`

The checkpoint files are required for inference and are not included in this repository by default. Make sure you have the correct compatible model weights before running the application.

### 4. Start the FastAPI Backend

From the project root:


```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The backend will be available at:

- API: http://127.0.0.1:8000
- API Documentation: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/health

### 5. Start the React Frontend

Open a separate terminal:

```bash
  cd frontend
```

Install frontend dependencies:

```bash
  npm install
```

Start the development server:

```bash
  npm run dev
```

Open the application:   **http://localhost:5173**

Keep both backend and frontend servers running while using FakeSight.

---

## 🔌 API Documentation

### Health Check

**Endpoint:** `GET /health`

Checks whether the backend and analysis service are initialized.

### Analyze Image

**Endpoint:** `POST /api/analyze`

Accepts an image file and returns the analysis results.

**Request:** Multipart form data containing:

```text
file: <image_file>
```

**Supported formats:**

- JPG
- JPEG
- PNG
- WEBP

**Maximum upload size:** 15 MB

### Example Response Structure

```json
{
  "image": "sample.jpg",
  "ai_image_detection": {
    "status": "completed",
    "prediction": "AI_GENERATED",
    "real_score": 12.5,
    "ai_generated_score": 87.5
  },
  "face_manipulation_detection": {
    "status": "completed",
    "faces_detected": 2,
    "results": [
      {
        "face_id": 1,
        "prediction": "REAL",
        "real_score": 92.0,
        "fake_score": 8.0
      },
      {
        "face_id": 2,
        "prediction": "FAKE",
        "real_score": 15.0,
        "fake_score": 85.0
      }
    ]
  }
}
```

*The values above are illustrative and do not represent a measured test result.*

## 🧪 Testing

FakeSight's backend components can be tested independently and together.

Run the unified image analysis test from the project root:

```bash
python -m backend.test_image_analysis_service
```

This verifies the integration of:

1. ConvNeXtV2 AI image detection.
2. YuNet face detection.
3. Xception face manipulation detection.
4. Unified analysis service.

Additional tests can be run using the corresponding test modules in the backend.

## ⚠️ Important Notes & Limitations

- The AI image detector and face manipulation detector perform different tasks.
- An AI-generated image can contain faces classified as REAL by the face manipulation model. This is not necessarily a contradiction.
- AI-generation scores and face manipulation scores are independent model outputs.
- Scores are not calibrated probabilities and should not be interpreted as definitive proof of authenticity or manipulation.
- Images without detectable faces return a `no_face_detected` status for face analysis.
- Model performance can vary depending on image quality, compression, resolution, and the types of images used.
- The application performs inference locally and does not require a GPU, although inference speed depends on the available hardware.

## 🔒 Privacy

Images are uploaded to the locally running FastAPI backend for analysis. Uploaded temporary files are removed after processing by the backend.

The current development setup uses local servers and does not require uploading images to an external inference service.

## 🖥️ Hardware

FakeSight was developed and tested on an Apple Silicon MacBook Air using CPU-based inference.

A dedicated NVIDIA GPU is not required for the current implementation.


## 🎯 Future Improvements

Potential areas for further development include:

- Model confidence calibration and evaluation.
- Improved detection of AI-generated faces.
- Robustness testing against compressed and resized images.
- Batch image analysis.
- Analysis history and downloadable reports.
- Model performance benchmarking.
- Deployment with a production-ready frontend and backend configuration.

## 👨‍💻 Author

**FakeSight** — An independent deep learning and computer vision project focused on image authenticity analysis.

---

*FakeSight is intended as an experimental image-analysis tool. Its predictions should be treated as indicators rather than definitive verification of image authenticity.*