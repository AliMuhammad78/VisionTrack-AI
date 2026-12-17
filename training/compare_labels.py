from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Original training labels
ORIGINAL = ROOT / "data/dataset/labels/train"

# Exported training labels
EXPORTED = Path("/mnt/d/abc-folder/training-labels")

if not ORIGINAL.is_dir() or not EXPORTED.is_dir():
    raise FileNotFoundError("Check both folder paths.")

original_files = {
    f.name for f in ORIGINAL.glob("*.txt")
    if f.name != "labels.txt"
}

exported_files = {
    f.name for f in EXPORTED.glob("*.txt")
    if f.name != "labels.txt"
}

missing = original_files - exported_files
extra = exported_files - original_files

print(f"Original labels: {len(original_files)}")
print(f"Exported labels: {len(exported_files)}")
print(f"Missing labels: {len(missing)}")
print(f"Extra labels: {len(extra)}")

print("\nMissing files:")

for name in sorted(missing):
    print(name)

# Check whether missing labels were originally empty
empty = []
non_empty = []

for name in sorted(missing):

    content = (ORIGINAL / name).read_text().strip()

    if not content:
        empty.append(name)
    else:
        non_empty.append(name)

print(f"\nOriginally empty labels: {len(empty)}")
print(f"Originally non-empty labels: {len(non_empty)}")

for name in non_empty:
    print("Needs review:", name)

if not extra and not non_empty:
    for name in empty:
        (EXPORTED / name).touch(exist_ok=True)

    print(f"\nCreated {len(empty)} empty label files.")

    total = len([
        f for f in EXPORTED.glob("*.txt")
        if f.name != "labels.txt"
    ])

    print(f"Total exported labels: {total}")

else:
    print("Unexpected files found. Review before proceeding.")

import shutil

verified_files = {
    f.name for f in EXPORTED.glob("*.txt")
    if f.name != "labels.txt"
}

if verified_files == original_files and len(verified_files) == 306:

    for name in verified_files:
        shutil.copy2(EXPORTED / name, ORIGINAL / name)

    print("Successfully replaced 306 training labels.")

else:
    print("Filename mismatch. Labels not replaced.")