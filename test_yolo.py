
from ultralytics import YOLO
import torch

# Load pretrained YOLO26n model
model = YOLO("models/weights/yolo26n.pt")

# Check GPU availability
device = 0
print("Using device:", device)

# Test YOLO on a sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    classes=[0],  # Detect persons only
    device=device,
    save=True
)

print("YOLO26n testing completed!")
