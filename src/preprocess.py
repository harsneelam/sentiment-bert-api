"""
Data preprocessing utilities for Sentiment Analysis
Handles loading, cleaning, and preparing datasets for training
"""

import re
import pandas as pd
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}


def clean_text(text: str) -> str:
    """Basic text cleaning pipeline."""
    text = str(text).strip()
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    # Remove leading/trailing special chars
    text = text.strip("\"'")
    return text.strip()


def map_sst_label(label: int) -> str:
    """Map SST-2 binary label to 3-class."""
    return "positive" if label == 1 else "negative"


def map_yelp_label(label: int) -> str:
    """Map Yelp 5-star to 3-class."""
    if label <= 1:   return "negative"
    elif label == 2: return "neutral"
    else:            return "positive"


def load_sst2_dataset(max_samples: int = 10000) -> pd.DataFrame:
    """Load Stanford Sentiment Treebank v2 via HuggingFace datasets."""
    logger.info("Loading SST-2 dataset...")
    ds = load_dataset("sst2", split="train")
    df = ds.to_pandas()[["sentence", "label"]].rename(columns={"sentence": "text"})
    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["label"].apply(map_sst_label)
    df = df.dropna().drop_duplicates(subset="text")
    if max_samples:
        df = df.sample(min(max_samples, len(df)), random_state=42)
    logger.info(f"SST-2 loaded: {len(df)} samples")
    return df


def load_yelp_dataset(max_samples: int = 10000) -> pd.DataFrame:
    """Load Yelp Review dataset via HuggingFace datasets."""
    logger.info("Loading Yelp dataset...")
    ds = load_dataset("yelp_review_full", split="train")
    df = ds.to_pandas()[["text", "label"]]
    df["text"] = df["text"].apply(clean_text)
    df["label"] = df["label"].apply(map_yelp_label)
    df = df.dropna().drop_duplicates(subset="text")
    if max_samples:
        df = df.sample(min(max_samples, len(df)), random_state=42)
    logger.info(f"Yelp loaded: {len(df)} samples")
    return df


def create_sample_dataset(output_path: str = "data/train.csv", n: int = 3000):
    """
    Create a balanced sample dataset combining SST-2 and Yelp.
    Saves CSV with columns: text, label
    """
    import os
    os.makedirs("data", exist_ok=True)

    try:
        sst  = load_sst2_dataset(max_samples=n // 2)
        yelp = load_yelp_dataset(max_samples=n // 2)
        df   = pd.concat([sst, yelp], ignore_index=True).sample(frac=1, random_state=42)
    except Exception:
        logger.warning("Could not load from HuggingFace. Creating synthetic sample data.")
        df = _make_synthetic_data(n)

    df = df[["text", "label"]].dropna()
    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved → {output_path}  ({len(df)} rows)")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    return df


def _make_synthetic_data(n: int = 300) -> pd.DataFrame:
    """Generate minimal synthetic data for testing the pipeline."""
    positives = [
        "This product is absolutely amazing and I love it!",
        "Fantastic experience, would highly recommend to everyone.",
        "Best purchase I've made all year, truly outstanding quality.",
        "Exceeded all my expectations in every possible way.",
        "Incredible value for money, very happy with my purchase.",
    ]
    negatives = [
        "Terrible quality, completely fell apart after one day.",
        "Worst product I have ever bought, total waste of money.",
        "Very disappointed, nothing like what was described online.",
        "Broke immediately, customer service was useless and rude.",
        "Do not buy this, absolute garbage and a scam.",
    ]
    neutrals = [
        "It is okay, does what it is supposed to do nothing more.",
        "Average product, not great but not bad either.",
        "Arrived on time. Works as expected for the price.",
        "Decent quality for the cost, no major complaints.",
        "Pretty standard, met basic expectations.",
    ]

    rows = []
    per_class = n // 3
    for sent, label in [(positives, "positive"), (negatives, "negative"), (neutrals, "neutral")]:
        for i in range(per_class):
            rows.append({"text": sent[i % len(sent)] + f" (sample {i})", "label": label})

    return pd.DataFrame(rows).sample(frac=1, random_state=42)


if __name__ == "__main__":
    create_sample_dataset()
