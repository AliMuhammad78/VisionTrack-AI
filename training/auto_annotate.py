from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "data/dataset"
MODEL_PATH = ROOT / "models/weights/yolo26n.pt"

model = YOLO(str(MODEL_PATH))

total_images = 0
total_people = 0
total_empty = 0

for split in ["train", "val"]:

    images_dir = DATASET_DIR / "images" / split
    labels_dir = DATASET_DIR / "labels" / split

    labels_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(images_dir.glob("*.jpg"))

    people_count = 0
    empty_count = 0
    processed = 0

    print(f"\nAnnotating {split}: {len(images)} images")

    for i, image_path in enumerate(images, 1):

        label_path = labels_dir / f"{image_path.stem}.txt"

        # Preserve existing or manually corrected annotations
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

        if result.boxes is not None:

            for box in result.boxes.xywhn.cpu().tolist():

                x, y, w, h = box

                annotations.append(
                    f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                )

        # Save annotations in YOLO format
        label_path.write_text(
            "\n".join(annotations),
            encoding="utf-8"
        )

        processed += 1
        people_count += len(annotations)

        if not annotations:
            empty_count += 1

        print(
            f"[{i}/{len(images)}] "
            f"{image_path.name} | "
            f"People: {len(annotations)}"
        )

    total_images += processed
    total_people += people_count
    total_empty += empty_count

    print(f"\n{split.upper()} SUMMARY")
    print(f"Newly annotated images: {processed}")
    print(f"Person annotations: {people_count}")
    print(f"Images without detections: {empty_count}")

print("\n" + "=" * 45)
print("ANNOTATION SUMMARY")
print("=" * 45)
print(f"Newly annotated images: {total_images}")
print(f"Total person annotations: {total_people}")
print(f"Images without detections: {total_empty}")
print("=" * 45)