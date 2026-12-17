
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/weights/yolo26n.pt"
IMAGE_DIR = ROOT / "data/dataset/images/test"
LABEL_DIR = ROOT / "data/dataset/labels/test"


def main():

    LABEL_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    images = sorted(IMAGE_DIR.glob("*.jpg"))

    total_people = 0
    empty_images = 0

    for index, image_path in enumerate(images, 1):

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if label_path.exists():
            print(f"Skipping existing: {image_path.name}")
            continue

        result = model.predict(
            source=str(image_path),
            classes=[0],
            conf=0.20,
            imgsz=640,
            device=0,
            verbose=False
        )[0]

        annotations = []

        for x, y, w, h in result.boxes.xywhn.cpu().tolist():

            annotations.append(
                f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            )

        label_path.write_text(
            "\n".join(annotations),
            encoding="utf-8"
        )

        total_people += len(annotations)

        if not annotations:
            empty_images += 1

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name}: "
            f"{len(annotations)} persons"
        )

    print("\n========== SUMMARY ==========")
    print(f"Total images: {len(images)}")
    print(f"Total labels: {len(list(LABEL_DIR.glob('*.txt')))}")
    print(f"Newly annotated persons: {total_people}")
    print(f"Newly annotated empty images: {empty_images}")
    print("=============================")


if __name__ == "__main__":
    main()
