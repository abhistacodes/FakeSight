
from pathlib import Path
import torch

from models.face_detector.xception import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "face_detector"
    / "xception_model.pt"
)


def main():
    print("=" * 60)
    print("       FAKESIGHT - XCEPTION ARCHITECTURE TEST")
    print("=" * 60)

    print("\nBuilding legacy Xception architecture...")
    model = build_model()

    print("Architecture created successfully!")

    print("\nLoading checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True
    )

    print("Checkpoint loaded successfully!")
    print("All model weights matched!")

    print("\nTesting model output...")
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    with torch.inference_mode():
        output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    assert output.shape == (1, 2)

    print("\nXCEPTION ARCHITECTURE TEST PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
