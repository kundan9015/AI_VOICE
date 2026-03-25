from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "intent_dataset.csv"
MODEL_PATH = ROOT / "artifacts" / "models" / "intent_model"
METRICS_PATH = ROOT / "artifacts" / "metrics" / "intent_metrics.json"
CM_PATH = ROOT / "artifacts" / "metrics" / "intent_confusion_matrix.png"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate intent model")
    p.add_argument("--dataset", type=str, default=str(DATASET_PATH))
    p.add_argument("--model", type=str, default=str(MODEL_PATH))
    p.add_argument("--metrics-out", type=str, default=str(METRICS_PATH))
    p.add_argument("--cm-out", type=str, default=str(CM_PATH))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.dataset)
    test_df = df[df["split"] == "test"].copy()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()

    labels = sorted(test_df["intent"].unique().tolist())
    y_true = test_df["intent"].tolist()
    y_pred: list[str] = []

    with torch.no_grad():
        for text in test_df["text"].tolist():
            inp = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            logits = model(**inp).logits
            pred_id = int(torch.argmax(logits, dim=-1).item())
            y_pred.append(model.config.id2label[pred_id])

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "accuracy": acc,
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
        "classification_report": report,
    }

    out_metrics = Path(args.metrics_out)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(12, 8))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, cmap="Blues")
    plt.title("Intent Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(args.cm_out, dpi=200)

    print(f"Saved metrics: {out_metrics}")
    print(f"Saved confusion matrix: {args.cm_out}")


if __name__ == "__main__":
    main()
