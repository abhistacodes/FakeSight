
import sys
import torch
import torchvision
import timm
import fastapi
import cv2
import PIL
import numpy
import sklearn

print("=" * 50)
print("          FAKESIGHT ENVIRONMENT CHECK")
print("=" * 50)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Timm:", timm.__version__)
print("FastAPI:", fastapi.__version__)
print("OpenCV:", cv2.__version__)
print("Pillow:", PIL.__version__)
print("NumPy:", numpy.__version__)
print("Scikit-learn:", sklearn.__version__)

print("\nExecution configuration")
print("CUDA:", torch.cuda.is_available())
print("MPS:", torch.backends.mps.is_available())
print("Selected device: CPU")

device = torch.device("cpu")


test_tensor = torch.randn(1, 3, 224, 224).to(device)

print("\nTensor device:", test_tensor.device)
print("Tensor shape:", test_tensor.shape)

print("\nAll environment checks passed!")
print("=" * 50)
