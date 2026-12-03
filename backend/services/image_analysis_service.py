
from pathlib import Path

from backend.services.ai_image_analyzer import AIImageAnalyzer
from backend.services.face_analyzer import FaceAnalyzer


class ImageAnalysisService:

    def __init__(self):
        print("Initializing ImageAnalysisService...")

        # Load both models once.
        self.ai_analyzer = AIImageAnalyzer()
        self.face_analyzer = FaceAnalyzer()

        print("ImageAnalysisService initialized successfully!")

    def analyze(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Pipeline A: Whole-image AI-generated detection.
        ai_result = self.ai_analyzer.analyze(image_path)

        # Pipeline B: Face manipulation detection.
        face_result = self.face_analyzer.analyze(image_path)

        # Keep the two pipelines independent.
        return {
            "image": image_path.name,
            "ai_image_detection": ai_result,
            "face_manipulation_detection": face_result
        }
