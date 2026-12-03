
from pathlib import Path
import gc

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from backend.models.ai_detector.convnext import build_model
from backend.models.ai_detector.transforms import test_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "ai_detector"
    / "AI Images Detector"
    / "checkpoints"
    / "checkpoint_phase2.pth"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = ["REAL", "AI_GENERATED"]


class AIImageAnalyzer:

    def __init__(self):
        print("Initializing AIImageAnalyzer...")

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"ConvNeXt checkpoint not found: {CHECKPOINT_PATH}"
            )

        print("Loading ConvNeXtV2...")

        self.model = build_model()

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        del checkpoint
        gc.collect()

        self.model.to(DEVICE)
        self.model.eval()

        self.transform = test_transforms()

        print("AIImageAnalyzer initialized successfully!")

    def analyze(self, image_path):

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")

        except (UnidentifiedImageError, OSError) as error:
            raise ValueError(
                "Unable to read image. Check its format."
            ) from error

        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = self.model(image_tensor)
            probabilities = F.softmax(logits, dim=1)[0]

        predicted_index = probabilities.argmax().item()

        return {
            "status": "completed",
            "prediction": CLASS_NAMES[predicted_index],
            "real_score": round(
                probabilities[0].item() * 100, 2
            ),
            "ai_generated_score": round(
                probabilities[1].item() * 100, 2
            )
        }
