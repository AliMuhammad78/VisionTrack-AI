from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/dataset"

errors = []

for split in ["train", "val"]:

    images_dir = DATASET / "images" / split
    labels_dir = DATASET / "labels" / split

    images = {f.stem for f in images_dir.glob("*.jpg")}

    labels = {
        f.stem for f in labels_dir.glob("*.txt")
        if f.name != "labels.txt"
    }

    missing = images - labels
    extra = labels - images

    total_boxes = 0
    empty_labels = 0
    invalid_labels = 0

    for name in sorted(labels):

        lines = (labels_dir / f"{name}.txt").read_text().strip().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:

            try:
                cls, x, y, w, h = map(float, line.split())

                valid = (
                    cls == 0
                    and all(math.isfinite(v) for v in [x, y, w, h])
                    and 0 <= x <= 1
                    and 0 <= y <= 1
                    and 0 < w <= 1
                    and 0 < h <= 1
                    and x - w / 2 >= -1e-5
                    and y - h / 2 >= -1e-5
                    and x + w / 2 <= 1 + 1e-5
                    and y + h / 2 <= 1 + 1e-5
                )

                if valid:
                    total_boxes += 1
                else:
                    raise ValueError("Invalid coordinates or class")

            except ValueError:
                invalid_labels += 1
                errors.append(f"{split}/{name}.txt: {line}")

    print(f"\n{split.upper()} SUMMARY")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Missing labels: {len(missing)}")
    print(f"Extra labels: {len(extra)}")
    print(f"Person annotations: {total_boxes}")
    print(f"Empty labels: {empty_labels}")
    print(f"Invalid annotations: {invalid_labels}")

    for name in sorted(missing):
        errors.append(f"{split}: Missing label {name}")

    for name in sorted(extra):
        errors.append(f"{split}: Extra label {name}")

    expected = 306 if split == "train" else 100

    if len(images) != expected:
        errors.append(f"{split}: Unexpected image count")

print("\n" + "=" * 40)

if errors:
    print("DATASET CHECK FAILED")

    for error in errors:
        print(error)
else:
    print("DATASET INTEGRITY CHECK PASSED")

print("=" * 40)