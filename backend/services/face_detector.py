
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

YUNET_MODEL_PATH = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "face_detector"
    / "face_detection_yunet.onnx"
)


class FaceDetector:
    def __init__(
        self,
        confidence_threshold=0.8,
        nms_threshold=0.3,
        top_k=5000
    ):
        if not YUNET_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {YUNET_MODEL_PATH}"
            )

        self.detector = cv2.FaceDetectorYN.create(
            model=str(YUNET_MODEL_PATH),
            config="",
            input_size=(320, 320),
            score_threshold=confidence_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k
        )

    def detect_faces(self, image_path):
        """
        Detect faces and extract face crops.

        Returns:
            List of dictionaries containing:
                - face_id
                - bounding_box
                - confidence
                - face_image
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                "Unable to read image. Check its format."
            )

        height, width = image.shape[:2]

        # YuNet requires its current input dimensions to be set.
        self.detector.setInputSize((width, height))

        _, detections = self.detector.detect(image)

        results = []

        if detections is None:
            return results

        for index, detection in enumerate(detections):
            x, y, w, h = detection[:4]
            confidence = float(detection[-1])

            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, int(x + w))
            y2 = min(height, int(y + h))

            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = image[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            # Convert OpenCV BGR image to RGB.
            face_crop = cv2.cvtColor(
                face_crop,
                cv2.COLOR_BGR2RGB
            )

            results.append({
                "face_id": index + 1,
                "bounding_box": (x1, y1, x2, y2),
                "confidence": confidence,
                "face_image": face_crop
            })

        return results
