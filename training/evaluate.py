from pathlib import Path
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/dataset/data.yaml"

MODELS = {
    "Pretrained": ROOT / "models/weights/yolo26n.pt",

    "Fine-tuned": ROOT / (
        "runs/training/yolo26n_finetune_v1/weights/best.pt"
    )
}

results = {}


# Ensure only person detections are evaluated
class PersonValidator(DetectionValidator):

    def postprocess(self, preds):
        outputs = super().postprocess(preds)

        return [
            {k: v[p["cls"] == 0] for k, v in p.items()}
            for p in outputs
        ]


def main():

    for name, weights in MODELS.items():

        print(f"\nEvaluating {name} model...")

        model = YOLO(str(weights))

        metrics = model.val(
            validator=PersonValidator,
            data=str(DATA_PATH),
            split="val",
            classes=[0],
            single_cls=False,
            imgsz=640,
            batch=8,
            device=0,
            workers=2,
            conf=0.001,
            iou=0.7,
            plots=True,
            project=str(ROOT / "runs/evaluation"),
            name=name.lower(),
            exist_ok=False
        )

        results[name] = {
            "Precision": metrics.box.mp,
            "Recall": metrics.box.mr,
            "mAP50": metrics.box.map50,
            "mAP50-95": metrics.box.map
        }

    print("\n" + "=" * 65)
    print("PRETRAINED VS FINE-TUNED MODEL")
    print("=" * 65)

    print(
        f"{'Metric':<15}"
        f"{'Pretrained':>15}"
        f"{'Fine-tuned':>15}"
        f"{'Change (pp)':>15}"
    )

    for metric in results["Pretrained"]:

        before = results["Pretrained"][metric] * 100
        after = results["Fine-tuned"][metric] * 100

        print(
            f"{metric:<15}"
            f"{before:>14.2f}%"
            f"{after:>14.2f}%"
            f"{after - before:>+15.2f}"
        )


if __name__ == "__main__":
    main()