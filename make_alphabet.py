"""Створює «абетку» для веб-інтерфейсу: по одному найтиповішому кадру на кожну літеру
з датасету Zenodo (CC BY 4.0). Саме так літери показані в даних, на яких вчилася модель.

    python make_alphabet.py

Як обирається кадр: для кожної літери рахуємо «середню» форму кисті за train.csv,
потім серед кадрів test-частини беремо той, чиї точки найближчі до цієї середньої форми.
Результат: web/alphabet/*.jpg і web/alphabet/alphabet.json (у git, ~1 МБ).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from extract_frame_dataset import IMG_EXT, fix_folder_name
from src.config import (ALPHABET, DATASET_DIR, DYNAMIC_LETTERS, ROOT, ZENODO_CSV_DIR)
from src.dataset import load
from src.features import normalize
from src.hand_detector import HandDetector

OUT = ROOT / "web" / "alphabet"


def frames_by_letter(split_dir: Path, per_letter: int):
    result = {}
    for letter_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        letter = fix_folder_name(letter_dir.name)
        if not letter:
            continue
        videos = defaultdict(list)
        for img in letter_dir.rglob("*"):
            if img.suffix.lower() in IMG_EXT and "mirror" not in img.parent.name.lower():
                videos[img.parent].append(img)
        # з кожного відео беремо кадри з середини (там жест уже сформований)
        picks = []
        for frames in videos.values():
            frames.sort(key=lambda p: p.name)
            n = len(frames)
            picks += frames[n // 3: 2 * n // 3 + 1: max(1, n // 6)]
        step = max(1, len(picks) // per_letter)
        result[letter] = picks[::step][:per_letter]
    return result


def video_frame(video_rel: str, t: float, fps: float):
    """Один кадр з відео (через тимчасову копію — OpenCV на Windows не любить кирилицю в шляху)."""
    import shutil
    import tempfile
    src = ROOT / "datasets" / video_rel
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / f"v{src.suffix.lower()}"
        shutil.copyfile(src, tmp)
        cap = cv2.VideoCapture(str(tmp))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, fr = cap.read()
        cap.release()
    return fr if ok else None


def best_from_videos(letter):
    """Найтиповіший кадр літери з відео (якщо її немає серед кадрів датасету)."""
    vpath = ROOT / "data" / "videos" / "videos.npz"
    if not vpath.exists():
        return None
    d = np.load(vpath)
    vl, vs = d["v_letter"], d["v_split"]
    fl, fs = vl[d["vid"]], vs[d["vid"]]
    norm = lambda i: normalize(d["raw"][i], "Left" if d["left"][i] else "Right").reshape(-1)
    tr = np.where((fl == letter) & (fs != "test"))[0]
    te = np.where((fl == letter) & (fs == "test"))[0]
    if len(tr) == 0:
        return None
    centre = np.median(np.stack([norm(i) for i in tr]), axis=0)
    pool = te if len(te) else tr
    i = min(pool, key=lambda j: np.linalg.norm(norm(j) - centre))
    v = d["vid"][i]
    return video_frame(str(d["v_id"][v]), float(d["t"][i]), float(d["v_fps"][v]))


def read(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=DATASET_DIR)
    ap.add_argument("--per-letter", type=int, default=40, help="скільки кандидатів перевіряти")
    ap.add_argument("--height", type=int, default=260)
    args = ap.parse_args()

    centers = {}
    if (ZENODO_CSV_DIR / "train.csv").exists():
        X, y, _ = load([ZENODO_CSV_DIR / "train.csv"])
        centers = {l: np.median(X[y == l].reshape(-1, 63), axis=0) for l in set(y)}

    OUT.mkdir(parents=True, exist_ok=True)
    test_dir = args.root / "test"
    cands = frames_by_letter(test_dir, args.per_letter) if test_dir.is_dir() else {}
    entries = []
    with HandDetector("image") as det:
        for i, letter in enumerate(ALPHABET):
            entry = {"letter": letter, "file": None, "dynamic": letter in DYNAMIC_LETTERS}
            best, best_d = None, 1e9
            for path in cands.get(letter, []):
                img = read(path)
                if img is None:
                    continue
                b = int(max(img.shape[:2]) * 0.2)
                padded = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                hands = det.detect(padded)
                if not hands or letter not in centers:
                    continue
                pts, handed, _ = hands[0]
                d = float(np.linalg.norm(normalize(pts, handed).reshape(-1) - centers[letter]))
                if d < best_d:
                    best, best_d = img, d
            if best is None:
                try:
                    best = best_from_videos(letter)
                except Exception as e:
                    print(f"  ({letter}: не вдалося взяти кадр з відео: {e})")
            if best is not None:
                k = args.height / best.shape[0]
                thumb = cv2.resize(best, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                name = f"{i:02d}.jpg"
                ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
                buf.tofile(str(OUT / name))
                entry["file"] = name
            print(f"{letter}: {'✓' if entry['file'] else '— немає в датасеті'}")
            entries.append(entry)

    meta = {
        "source": "A Multimodal Corpus of Ukrainian Dactyls (Zenodo, DOI 10.5281/zenodo.17618406), CC BY 4.0",
        "letters": entries,
    }
    (OUT / "alphabet.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
