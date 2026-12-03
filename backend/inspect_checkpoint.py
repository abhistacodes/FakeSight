
from pathlib import Path
import torch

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

print("=" * 60)
print("       FAKESIGHT - CONVNEXT CHECKPOINT INSPECTION")
print("=" * 60)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

print("\nCheckpoint:", CHECKPOINT_PATH)
print("File size:", round(
    CHECKPOINT_PATH.stat().st_size / (1024 ** 2), 2
), "MB")

print("\nLoading checkpoint into CPU memory...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("\nCheckpoint loaded successfully!")

print("\nTop-level checkpoint keys:")

for key in checkpoint.keys():
    print(" -", key)

if "model" not in checkpoint:
    raise KeyError(
        "Expected 'model' key was not found in checkpoint."
    )

state_dict = checkpoint["model"]

print("\nModel state dictionary information")
print("Number of parameters/tensors:", len(state_dict))

print("\nFirst 15 parameter names:")

for key in list(state_dict.keys())[:15]:
    print(key, state_dict[key].shape)

print("\nLast 15 parameter names:")

for key in list(state_dict.keys())[-15:]:
    print(key, state_dict[key].shape)

print("\nClassifier-related parameters:")

for key, tensor in state_dict.items():
    if "head" in key or "classifier" in key:
        print(key, tensor.shape)

print("\nCheckpoint inspection completed!")
print("=" * 60)
