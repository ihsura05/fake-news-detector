#!/usr/bin/env python3
# fake_news_detector.py

import argparse
import io
import math
import os
import pickle
import sys
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

# ----------------------------
# Config
# ----------------------------
DATA_URL = ("https://storage.googleapis.com/inspirit-ai-data-bucket-1/Data/"
            "AI%20Scholars/Sessions%206%20-%2010%20(Projects)/Project%20-%20Fake%20News%20Detection/"
            "inspirit_fake_news_resources%20(1).zip")
DATA_DIR = Path("./data_inspirit_fake_news")
TRAIN_VAL_PKL = DATA_DIR / "train_val_data.pkl"
TEST_PKL = DATA_DIR / "test_data.pkl"  # not used, but downloaded for completeness
RANDOM_SEED = 42


# ----------------------------
# Utilities
# ----------------------------
def download_and_extract() -> None:
    """Download and extract dataset if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TRAIN_VAL_PKL.exists() and TEST_PKL.exists():
        return
    print("[INFO] Downloading dataset...")
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(DATA_DIR)
    if TRAIN_VAL_PKL.exists():
        print("[INFO] Dataset ready.")
    else:
        print("[ERROR] train_val_data.pkl not found after extraction.", file=sys.stderr)
        sys.exit(1)


def prepare_data(
    data: Iterable[Tuple[str, str, int]],
    featurizer: Callable[[str, str], Dict[str, float]],
) -> Tuple[List[List[float]], List[int], Tuple[str, ...]]:
    """Turn raw (url, html, label) into X, y and feature descriptions."""
    X, y = [], []
    feature_descriptions = None
    for url, html, label in data:
        html = html.lower()
        feats = featurizer(url, html)
        if feature_descriptions is None:
            feature_descriptions = tuple(feats.keys())
        X.append(list(feats.values()))
        y.append(label)
    return X, y, feature_descriptions or tuple()


# ----------------------------
# Featurizers
# ----------------------------
def domain_featurizer(url: str, html: str) -> Dict[str, float]:
    """Binary domain-suffix features only."""
    f = {}
    f[".com domain"] = float(url.endswith(".com"))
    f[".org domain"] = float(url.endswith(".org"))
    f[".net domain"] = float(url.endswith(".net"))
    f[".info domain"] = float(url.endswith(".info"))
    f[".biz domain"] = float(url.endswith(".biz"))
    f[".ru domain"] = float(url.endswith(".ru"))
    f[".co.uk domain"] = float(url.endswith(".co.uk"))
    # extras from the exercise
    f[".co domain"] = float(url.endswith(".co"))
    f[".tv domain"] = float(url.endswith(".tv"))
    f[".news domain"] = float(url.endswith(".news"))
    return f


def get_normalized_count(html: str, phrase: str) -> float:
    """log(1 + count(phrase)) on lowercased html."""
    return math.log(1 + html.count(phrase.lower()))


def keyword_featurizer(url: str, html: str) -> Dict[str, float]:
    """Domain features + keyword log-count features (baseline that performs better)."""
    f = domain_featurizer(url, html)
    # Add/modify keywords here as desired:
    keywords = ["trump", "biden", "clinton", "sports", "finance"]
    for kw in keywords:
        f[f"{kw} keyword"] = get_normalized_count(html, kw)
    return f


# ----------------------------
# Training & Evaluation
# ----------------------------
def train_and_eval(
    X_train: List[List[float]],
    y_train: List[int],
    X_val: List[List[float]],
    y_val: List[int],
    feature_descriptions: Tuple[str, ...],
) -> None:
    model = LogisticRegression(random_state=RANDOM_SEED, max_iter=1000)
    model.fit(X_train, y_train)

    y_tr_pred = model.predict(X_train)
    y_v_pred = model.predict(X_val)

    print("\n=== Results ===")
    print("Train accuracy:", accuracy_score(y_train, y_tr_pred))
    print("Val accuracy  :", accuracy_score(y_val, y_v_pred))

    prf = precision_recall_fscore_support(y_val, y_v_pred, zero_division=0)
    precision, recall, f1 = prf[0][1], prf[1][1], prf[2][1]
    print("Precision (class=1 fake):", precision)
    print("Recall    (class=1 fake):", recall)
    print("F1        (class=1 fake):", f1)

    cm = confusion_matrix(y_val, y_v_pred)
    print("\nConfusion matrix [ [TN FP], [FN TP] ]:\n", cm)

    # Feature importances
    coefs = model.coef_[0].tolist()
    ranked = sorted(zip(feature_descriptions, coefs), key=lambda x: x[1])
    print("\n=== Feature importances (ascending by weight) ===")
    for name, w in ranked:
        print(f"{w:+.4f}  {name}")


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fake News Detector baseline (logistic regression)."
    )
    parser.add_argument(
        "--featurizer",
        choices=["domain", "keyword"],
        default="keyword",
        help="Which featurizer to use (default: keyword).",
    )
    args = parser.parse_args()

    download_and_extract()

    with open(TRAIN_VAL_PKL, "rb") as f:
        train_data, val_data = pickle.load(f)

    featurizer = keyword_featurizer if args.featurizer == "keyword" else domain_featurizer

    X_train, y_train, feat_desc = prepare_data(train_data, featurizer)
    X_val, y_val, _ = prepare_data(val_data, featurizer)

    print(f"[INFO] #train={len(y_train)}  #val={len(y_val)}  #features={len(feat_desc)}")
    print("[INFO] Features:", feat_desc)

    train_and_eval(X_train, y_train, X_val, y_val, feat_desc)


if __name__ == "__main__":
    main()
