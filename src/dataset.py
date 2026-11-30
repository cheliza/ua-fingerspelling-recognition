"""Формат датасету: CSV з колонками label, signer, x0,y0,z0 ... x20,y20,z20.
Координати вже нормалізовані (features.normalize)."""
import csv
from pathlib import Path

import numpy as np

from .config import NUM_LANDMARKS

COORD_COLS = [f"{a}{i}" for i in range(NUM_LANDMARKS) for a in "xyz"]
HEADER = ["label", "signer"] + COORD_COLS


def append_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(HEADER)
        for label, signer, pts in rows:
            w.writerow([label, signer] + [f"{v:.5f}" for v in np.ravel(pts)])


def load(paths):
    labels, signers, pts = [], [], []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                labels.append(row["label"])
                signers.append(row["signer"])
                pts.append([float(row[c]) for c in COORD_COLS])
    X = np.array(pts, dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    return X, np.array(labels), np.array(signers)


def count_by_label(path: Path) -> dict:
    counts = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                counts[row["label"]] = counts.get(row["label"], 0) + 1
    return counts
