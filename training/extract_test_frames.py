
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data/videos/testing-videos"
OUTPUT_DIR = ROOT / "data/dataset/images/test"

PLAN = {
    "fgh-1.mp4": 20,
    "fgh-2.mp4": 15,
    "fgh-3.mp4": 20,
    "fgh-4.mp4": 15,
    "fgh-5.mp4": 15,
    "fgh-6.mp4": 15,
}


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_saved = 0

    for video_name, target in PLAN.items():

        video_path = VIDEO_DIR / video_name

        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video_name}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < target:
            cap.release()
            raise RuntimeError(f"Insufficient frames: {video_name}")

        selected_frames = set(
            np.linspace(
                0,
                total_frames - 1,
                target,
                dtype=int
            )
        )

        frame_id = 0
        saved = 0

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_id in selected_frames:

                filename = (
                    f"{video_path.stem}_{frame_id:06d}.jpg"
                )

                output_path = OUTPUT_DIR / filename

                if not output_path.exists():
                    if not cv2.imwrite(str(output_path), frame):
                        cap.release()
                        raise RuntimeError(f"Cannot save {filename}")

                saved += 1

            frame_id += 1

        cap.release()

        total_saved += saved

        print(f"{video_name}: {saved}/{target} images")

        if saved != target:
            raise RuntimeError("Incomplete frame extraction")

    print("\n==============================")
    print(f"Total test images: {total_saved}")
    print(f"Output: {OUTPUT_DIR}")
    print("==============================")


if __name__ == "__main__":
    main()
