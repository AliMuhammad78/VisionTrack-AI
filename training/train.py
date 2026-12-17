from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/weights/yolo26n.pt"
DATA_PATH = ROOT / "data/dataset/data.yaml"
RUNS_DIR = ROOT / "runs/training"


def main():

    # Check required files
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    # Check GPU availability
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting YOLO26n fine-tuning...")

    # Load pretrained model
    model = YOLO(str(MODEL_PATH))

    # Fine-tune the model
    results = model.train(
        data=str(DATA_PATH),

        # Training configuration
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        workers=2,

        # Optimization
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
        patience=15,
        cos_lr=True,

        # Data augmentation
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=10,

        # Training controls
        pretrained=True,
        amp=True,
        cache=False,
        seed=42,
        deterministic=True,

        # Validation and results
        val=True,
        plots=True,
        save=True,
        save_period=-1,

        # Output location
        project=str(RUNS_DIR),
        name="yolo26n_finetune_v1",
        exist_ok=False
    )

    print("\nFine-tuning completed!")
    print("Results saved at:", model.trainer.save_dir)


if __name__ == "__main__":  
    main()