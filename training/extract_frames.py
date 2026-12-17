import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data/videos/fine-tuning-videos"
DATASET_DIR = ROOT / "data/dataset/images"

# Video filename: (dataset split, number of images)
PLAN = {
    "ft-1.mp4": ("val", 100),
    "ft-2.mp4": ("train", 40),
    "ft-3.webm": ("train", 47),
    "ft-4.mp4": ("train", 20),
    "ft-5.mp4": ("train", 30),
    "ft-6.mp4": ("train", 20),
    "ft-7.mp4": ("train", 150),
}

totals = {"train": 0, "val": 0}
total_duration = 0

for filename, (split, target) in PLAN.items():

    video_path = VIDEO_DIR / filename
    output_dir = DATASET_DIR / split

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open: {filename}")
        continue

    # Video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or total_frames <= 0:
        print(f"Invalid video information: {filename}")
        cap.release()
        continue

    duration = total_frames / fps
    total_duration += duration

    print(f"\nVideo: {filename}")
    print(f"FPS: {fps:.2f}")
    print(f"Resolution: {width}x{height}")
    print(f"Total Frames: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Dataset Split: {split}")

    # Special handling for FT7
    if filename == "ft-7.mp4":

        start = int(150 * fps)

        if start >= total_frames:
            cap.release()
            raise ValueError("FT7 must be longer than 150 seconds.")

        # Extract 10 negative samples from the empty scene
        empty_frames = np.linspace(
            0,
            start - 1,
            min(10, start),
            dtype=int
        )

        # Extract 140 images from the active scene
        active_frames = np.linspace(
            start,
            total_frames - 1,
            min(140, total_frames - start),
            dtype=int
        )

        selected_frames = set(
            np.concatenate([empty_frames, active_frames])
        )

        print("Empty scene: 10 images")
        print("Active scene: 140 images")

    else:

        # Extract frames evenly throughout the video
        selected_frames = set(
            np.linspace(
                0,
                total_frames - 1,
                min(target, total_frames),
                dtype=int
            )
        )

    frame_id = 0
    saved = 0
    existing = 0

    # Extract and save selected frames
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_id in selected_frames:

            name = f"{video_path.stem}_{frame_id:06d}.jpg"
            image_path = output_dir / name

            if image_path.exists():
                existing += 1

            elif cv2.imwrite(str(image_path), frame):
                saved += 1

            else:
                print(f"Failed to save: {name}")

        frame_id += 1

    cap.release()

    totals[split] += saved + existing

    print(f"New images saved: {saved}")
    print(f"Existing images skipped: {existing}")

# Final dataset summary
print("\n" + "=" * 45)
print("DATASET SUMMARY")
print("=" * 45)

print(f"Total video duration: {total_duration:.2f} seconds")
print(f"Training images: {totals['train']}")
print(f"Validation images: {totals['val']}")
print(f"Total images: {sum(totals.values())}")
print("=" * 45)