
from pathlib import Path
import torch

CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "face_detector"
    / "xception_model.pt"
)



def main():
    print("=" * 60)
    print("       FAKESIGHT - XCEPTION WEIGHT INSPECTION")
    print("=" * 60)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    state_dict = checkpoint["model_state"]

    print("\nTraining epoch:", checkpoint["epoch"])
    print("Total model tensors:", len(state_dict))

    print("\nFirst 40 model parameters:\n")

    for index, (key, value) in enumerate(state_dict.items()):
        if index >= 40:
            break

        print(f"{key}: {tuple(value.shape)}")

    print("\nLast 15 model parameters:\n")

    for key, value in list(state_dict.items())[-15:]:
        print(f"{key}: {tuple(value.shape)}")

    print("\nXCEPTION WEIGHT INSPECTION COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
