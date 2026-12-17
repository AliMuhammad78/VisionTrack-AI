
from ultralytics import YOLO

# Load pretrained YOLO26n
model = YOLO("models/weights/yolo26n.pt")

# Run person detection on video using GPU
results = model.predict(
    source="data/videos/retail-video.mp4",
    classes=[0],
    device=0,
    save=True,
    project="runs",
    name="video_detection"
)

print("Video detection completed!")
