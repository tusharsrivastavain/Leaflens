"""Evaluate the TFLite model on real-world non-PlantVillage field photos.

Reads tests/field_photos/manifest.json and writes docs/field_test_results.json
(and prints a summary table including comparison against PlantVillage validation).

Usage:
    python src/eval_field.py --tflite models/leaflens.tflite --out docs/field_test_results.json
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from infer import LeafClassifier

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default=str(ROOT / "tests" / "field_photos" / "manifest.json"))
    p.add_argument("--tflite", default=str(ROOT / "models" / "leaflens.tflite"))
    p.add_argument("--labels", default=str(ROOT / "models" / "labels.json"))
    p.add_argument("--threshold", type=float, default=0.60)
    p.add_argument("--out", default=str(ROOT / "docs" / "field_test_results.json"))
    p.add_argument("--eval-summary", default=str(ROOT / "docs" / "eval_summary.json"))
    args = p.parse_args()

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    photos_dir = manifest_path.parent

    clf = LeafClassifier(model_path=args.tflite, labels_path=args.labels)

    rows = []
    top1_correct = 0
    top3_correct = 0
    abstained = 0
    abstained_correct_if_forced = 0
    accepted_count = 0
    accepted_correct = 0

    for item in manifest["images"]:
        img_path = photos_dir / item["file"]
        true_label = item["true_label"]
        img = Image.open(img_path)
        preds = clf.predict(img, top_k=3)
        pred_label, pred_conf = preds[0]

        is_top1 = pred_label == true_label
        is_top3 = any(lbl == true_label for lbl, _ in preds)
        is_low_conf = pred_conf < args.threshold

        top1_correct += int(is_top1)
        top3_correct += int(is_top3)
        if is_low_conf:
            abstained += 1
            abstained_correct_if_forced += int(is_top1)
        else:
            accepted_count += 1
            accepted_correct += int(is_top1)

        rows.append(
            {
                "file": item["file"],
                "true_label": true_label,
                "pred_label": pred_label,
                "confidence": round(pred_conf, 4),
                "top1_correct": is_top1,
                "top3_correct": is_top3,
                "low_confidence_gated": is_low_conf,
                "top3": [{"label": l, "confidence": round(c, 4)} for l, c in preds],
            }
        )

    n = len(rows)
    top1_acc = top1_correct / n if n else 0.0
    top3_acc = top3_correct / n if n else 0.0
    accepted_acc = accepted_correct / accepted_count if accepted_count else None

    pv_val_acc = None
    gap = None
    eval_summary_path = Path(args.eval_summary)
    if eval_summary_path.exists():
        pv_val_acc = json.loads(eval_summary_path.read_text()).get("accuracy")
        if pv_val_acc is not None:
            gap = pv_val_acc - top1_acc

    result = {
        "model": str(args.tflite),
        "num_photos": n,
        "confidence_threshold": args.threshold,
        "top1_correct": top1_correct,
        "top1_accuracy": top1_acc,
        "top3_correct": top3_correct,
        "top3_accuracy": top3_acc,
        "gated_low_confidence_count": abstained,
        "accepted_count": accepted_count,
        "accepted_correct": accepted_correct,
        "accepted_accuracy": accepted_acc,
        "plantvillage_val_accuracy": pv_val_acc,
        "accuracy_gap_vs_plantvillage": gap,
        "per_photo": rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(f"Field photos tested: {n}")
    print(f"Top-1 accuracy:      {top1_correct}/{n} ({top1_acc:.4f})")
    print(f"Top-3 accuracy:      {top3_correct}/{n} ({top3_acc:.4f})")
    print(f"Low-conf (<{args.threshold:.0%}) gated: {abstained}/{n}")
    if accepted_count:
        print(f"Accuracy on accepted:{accepted_correct}/{accepted_count} ({accepted_acc:.4f})")
    if pv_val_acc is not None:
        print(f"PlantVillage val acc:{pv_val_acc:.4f}")
        print(f"Domain gap (PV-field):{gap:.4f} ({gap*100:.2f} percentage points)")
    print("\nPer-photo breakdown:")
    for r in rows:
        flag = "OK " if r["top1_correct"] else "ERR"
        gate = " [GATED]" if r["low_confidence_gated"] else ""
        print(f"  [{flag}] {r['file']}: true={r['true_label']} | pred={r['pred_label']} ({r['confidence']:.1%}){gate}")


if __name__ == "__main__":
    main()
