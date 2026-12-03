
from pathlib import Path
import gc

import torch
import torch.nn.functional as F
from PIL import Image

from backend.models.ai_detector.convnext import build_model
from backend.models.ai_detector.transforms import test_transforms


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

# Original model's class ordering:
CLASS_NAMES = ["REAL", "AI_GENERATED"]


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def main():

    print("=" * 60)
    print("       FAKESIGHT - CONVNEXT MODEL TEST")
    print("=" * 60)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("\nBuilding ConvNeXtV2 architecture...")

    model = build_model()

    print("Architecture created successfully!")

    print("\nLoading checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    del checkpoint
    gc.collect()

    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded successfully!")
    print("All model weights matched.")

    # --------------------------------------------------
    # TEST PREPROCESSING
    # --------------------------------------------------

    print("\nTesting image preprocessing...")

    transform = test_transforms()

    dummy_image = Image.new(
        "RGB",
        (640, 480),
        color=(120, 150, 180)
    )

    image_tensor = transform(dummy_image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    print("Input tensor shape:", image_tensor.shape)

    # --------------------------------------------------
    # TEST INFERENCE
    # --------------------------------------------------

    print("\nRunning CPU inference...")

    with torch.inference_mode():

        logits = model(image_tensor)

        probabilities = F.softmax(
            logits,
            dim=1
        )[0]

    print("\nInference completed!")

    print("Output shape:", logits.shape)

    print("\nModel scores:")

    for index, class_name in enumerate(CLASS_NAMES):

        score = probabilities[index].item()

        print(
            f"{class_name}: {score * 100:.2f}%"
        )

    print("\nDevice:", DEVICE)
    print("\nCONVNEXT MODEL TEST PASSED!")

    print("=" * 60)


if __name__ == "__main__":
    main()
