
from pathlib import Path
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPO_ID = "mahedi420/deepfake-vit-detector"
FILENAME = "xception_model.pt"

MODEL_DIR = (
    PROJECT_ROOT
    / "backend"
    / "models"
    / "face_detector"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       FAKESIGHT - XCEPTION MODEL DOWNLOADER")
print("=" * 55)

print("\nRepository:", REPO_ID)
print("Checkpoint:", FILENAME)
print("\nDownloading pretrained Xception checkpoint...")
print("Approximate size: 250 MB")
print("Please wait...")

checkpoint_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    local_dir=str(MODEL_DIR)
)

file_size = Path(checkpoint_path).stat().st_size / (1024 ** 2)

print("\nDownload completed successfully!")
print("Checkpoint location:")
print(checkpoint_path)
print(f"\nCheckpoint size: {file_size:.2f} MB")

print("\nNext step: Inspect checkpoint structure.")
print("=" * 55)
