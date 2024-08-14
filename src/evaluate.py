"""
Evaluation script — loads saved model and runs full evaluation on test set.
Usage: python src/evaluate.py --data data/test.csv
"""

import argparse
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
)
import os

MODEL_DIR = "models/bert_sentiment"
MAX_LEN   = 128
BATCH_SIZE = 32
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class EvalDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def evaluate(data_path: str, output_dir: str = "results"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    df = pd.read_csv(data_path)
    df["label_id"] = df["label"].map(LABEL2ID)
    df = df.dropna(subset=["label_id"])

    dataset = EvalDataset(df["text"].tolist(), df["label_id"].tolist(), tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labels = batch["label"]
            logits = model(input_ids=ids, attention_mask=mask).logits
            probs  = F.softmax(logits, dim=-1).cpu().numpy()
            preds  = probs.argmax(axis=1)

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

    all_probs = np.array(all_probs)

    # ── Metrics ──────────────────────────────────────────────────────────────
    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=list(LABEL2ID.keys()))
    roc = roc_auc_score(
        pd.get_dummies(all_labels).values,
        all_probs,
        multi_class="ovr",
        average="weighted",
    )

    print(f"\n{'='*50}")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")
    print(f"\nClassification Report:\n{report}")

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(LABEL2ID.keys()),
        yticklabels=list(LABEL2ID.keys()),
    )
    plt.title("Confusion Matrix — BERT Sentiment")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    print(f"\nConfusion matrix saved → {cm_path}")

    # ── Save report ───────────────────────────────────────────────────────────
    with open(os.path.join(output_dir, "eval_report.txt"), "w") as f:
        f.write(f"Accuracy : {acc:.4f}\n")
        f.write(f"ROC-AUC  : {roc:.4f}\n\n")
        f.write(report)
    print(f"Report saved → {output_dir}/eval_report.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data/test.csv",  help="Path to test CSV")
    parser.add_argument("--output_dir", default="results",         help="Output directory")
    args = parser.parse_args()
    evaluate(args.data, args.output_dir)
