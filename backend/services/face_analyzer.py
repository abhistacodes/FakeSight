
from pathlib import Path
import gc

import cv2
import torch
import torch.nn.functional as F
from PIL import Image

from backend.models.face_detector.xception import build_model
from backend.models.face_detector.transforms import get_face_transforms

from backend.services.face_detector import FaceDetector


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "face_detector"
    / "xception_model.pt"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = ["REAL", "FAKE"]


class FaceAnalyzer:
    def __init__(self):
        print("Initializing FaceAnalyzer...")

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(CHECKPOINT_PATH)

        self.face_detector = FaceDetector()

        print("Loading Xception...")
        self.model = build_model()

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state"],
            strict=True
        )

        del checkpoint
        gc.collect()

        self.model.to(DEVICE)
        self.model.eval()

        self.transform = get_face_transforms()

        print("FaceAnalyzer initialized successfully!")

    def analyze(self, image_path):
        """
        Detect and classify every face in an image.

        Returns one independent prediction per detected face.
        """

        faces = self.face_detector.detect_faces(image_path)

        if not faces:
            return {
                "status": "no_face_detected",
                "faces_detected": 0,
                "results": []
            }

        results = []

        for face in faces:
            face_image = Image.fromarray(
                face["face_image"]
            ).convert("RGB")

            face_tensor = self.transform(face_image)
            face_tensor = face_tensor.unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                logits = self.model(face_tensor)
                probabilities = F.softmax(logits, dim=1)[0]

            predicted_index = probabilities.argmax().item()

            results.append({
                "face_id": face["face_id"],
                "bounding_box": face["bounding_box"],
                "detection_confidence": face["confidence"],
                "prediction": CLASS_NAMES[predicted_index],
                "real_score": round(
                    probabilities[0].item() * 100, 2
                ),
                "fake_score": round(
                    probabilities[1].item() * 100, 2
                )
            })

        return {
            "status": "completed",
            "faces_detected": len(results),
            "results": results
        }
