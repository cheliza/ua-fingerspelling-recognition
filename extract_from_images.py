"""Перетворює датасет фото у CSV з ключовими точками.

Очікувана структура:  images_root/<Літера>/*.jpg
    python extract_from_images.py path/to/images_root --signer public_ds
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.config import DATA_DIR
from src.dataset import append_rows
from src.features import normalize
from src.hand_detector import HandDetector

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--signer", default="images")
    ap.add_argument("--mirror", action="store_true",
                    help="віддзеркалити фото (якщо знято не в селфі-режимі)")
    args = ap.parse_args()

    out = DATA_DIR / f"{args.signer}.csv"
    ok_n = miss_n = 0
    with HandDetector("image") as det:
        for letter_dir in sorted(p for p in args.root.iterdir() if p.is_dir()):
            rows = []
            for img_path in sorted(letter_dir.iterdir()):
                if img_path.suffix.lower() not in EXT:
                    continue
                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                if args.mirror:
                    img = cv2.flip(img, 1)
                hands = det.detect(img)
                if not hands:
                    miss_n += 1
                    continue
                pts, handed, _ = hands[0]
                rows.append((letter_dir.name, args.signer, normalize(pts, handed)))
            append_rows(out, rows)
            ok_n += len(rows)
            print(f"{letter_dir.name}: {len(rows)}")
    print(f"Готово: {ok_n} зразків, без кисті: {miss_n}. Файл: {out}")


if __name__ == "__main__":
    main()
