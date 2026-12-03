
from pathlib import Path
from huggingface_hub import hf_hub_download

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Model repository
REPO_ID = "xRayon/convnext-ai-images-detector"

# Exact checkpoint location inside Hugging Face repository
FILENAME = (
    "AI Images Detector/"
    "checkpoints/"
    "checkpoint_phase2.pth"
)

# Local model directory
MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "ai_detector"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       FAKESIGHT - CONVNEXT MODEL DOWNLOADER")
print("=" * 55)


print("\nRepository:", REPO_ID)
print("Downloading checkpoint...")
print("This may take some time.")

checkpoint_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    local_dir=str(MODEL_DIR)
)

print("\nDownload completed successfully!")

print("Checkpoint location:")
print(checkpoint_path)

file_size = Path(checkpoint_path).stat().st_size / (1024 ** 2)

print(f"\nCheckpoint size: {file_size:.2f} MB")

print("\nNext step: Verify the downloaded checkpoint.")
print("=" * 55)


