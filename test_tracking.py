
from ultralytics import YOLO

# Load pretrained YOLO26n
model = YOLO("models/weights/yolo26n.pt")

# Run BoT-SORT tracking on the video
results = model.track(
    source="data/videos/retail-video.mp4",
    tracker="tracker/custom_botsort.yaml",
    classes=[0],          # Person detection only
    device=0,             # NVIDIA GPU
    persist=True,
    save=True,
    show=False,
    project="runs",
    name="person_tracking"
)

print("BoT-SORT tracking completed!")
