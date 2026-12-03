
from pathlib import Path
import argparse
import gc

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from backend.models.ai_detector.convnext import build_model
from backend.models.ai_detector.transforms import test_transforms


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
CLASS_NAMES = ["REAL", "AI_GENERATED"]


def load_model():
    print("Building ConvNeXtV2 architecture...")
    model = build_model()

    print("Loading trained checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model"], strict=True)

    del checkpoint
    gc.collect()

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!\n")
    return model


def predict(image_path: Path, model):
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print("Input image:", image_path)

    try:
        image = Image.open(image_path).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The supplied file is not a valid image.") from error

    print("Image dimensions:", image.size)

    transform = test_transforms()
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(image_tensor)
        probabilities = F.softmax(logits, dim=1)[0]

    print("\nPrediction scores:")

    for index, class_name in enumerate(CLASS_NAMES):
        score = probabilities[index].item() * 100
        print(f"{class_name}: {score:.2f}%")

    predicted_index = probabilities.argmax().item()

    print("\nPredicted class:", CLASS_NAMES[predicted_index])
    print(
        "Note: These are model scores, not calibrated probabilities "
        "or proof of image authenticity."
    )


def main():
    parser = argparse.ArgumentParser(
        description="FakeSight ConvNeXt image detector"
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the image to analyze"
    )

    args = parser.parse_args()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    model = load_model()
    predict(args.image, model)


if __name__ == "__main__":
    main()
