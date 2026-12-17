
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/dataset/data.yaml"
RUNS_DIR = ROOT / "runs/testing"

MODELS = {
    "Pretrained": ROOT / "models/weights/yolo26n.pt",
    "Fine-tuned": ROOT / "runs/training/yolo26n_finetune_v1/weights/best.pt",
}


class PersonValidator(DetectionValidator):

    def postprocess(self, preds):

        outputs = super().postprocess(preds)

        return [
            {k: v[p["cls"] == 0] for k, v in p.items()}
            for p in outputs
        ]


def main():

    results = {}

    for name, weights in MODELS.items():

        if not weights.is_file():
            raise FileNotFoundError(weights)

        print(f"\n{'=' * 50}")
        print(f"Testing {name} Model")
        print(f"{'=' * 50}")

        model = YOLO(str(weights))

        metrics = model.val(
            validator=PersonValidator,
            data=str(DATA_PATH),
            split="test",
            classes=[0],
            single_cls=False,
            imgsz=640,
            batch=8,
            device=0,
            workers=2,
            conf=0.001,
            iou=0.7,
            plots=True,
            project=str(RUNS_DIR),
            name=name.lower(),
            exist_ok=False
        )

        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        results[name] = {
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map)
        }

    print("\n" + "=" * 70)
    print("VISIONTRACK - INDEPENDENT TEST DATASET RESULTS")
    print("=" * 70)

    print(
        f"{'Metric':<15}"
        f"{'Pretrained':>15}"
        f"{'Fine-tuned':>15}"
        f"{'Change (pp)':>15}"
    )

    print("-" * 60)

    for metric in results["Pretrained"]:

        pre = results["Pretrained"][metric] * 100
        fine = results["Fine-tuned"][metric] * 100

        change = fine - pre

        print(
            f"{metric:<15}"
            f"{pre:>14.2f}%"
            f"{fine:>14.2f}%"
            f"{change:>+15.2f}"
        )

    print("=" * 70)
    print(f"Testing outputs: {RUNS_DIR}")


if __name__ == "__main__":
    main()
