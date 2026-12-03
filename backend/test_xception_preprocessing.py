
from pathlib import Path

import torch
from PIL import Image

from backend.models.face_detector.transforms import (
    get_face_transforms
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FACE_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "test_images"
    / "face_1.jpg"
)


def main():
    print("=" * 60)
    print("       FAKESIGHT - XCEPTION PREPROCESSING TEST")
    print("=" * 60)

    if not FACE_PATH.exists():
        raise FileNotFoundError(FACE_PATH)

    image = Image.open(FACE_PATH).convert("RGB")

    transform = get_face_transforms()
    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    print("\nOriginal face dimensions:", image.size)
    print("Transformed tensor shape:", tensor.shape)
    print("Tensor dtype:", tensor.dtype)
    print("Tensor device:", tensor.device)
    print("Tensor minimum:", tensor.min().item())
    print("Tensor maximum:", tensor.max().item())

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32

    print("\nXCEPTION PREPROCESSING TEST PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
