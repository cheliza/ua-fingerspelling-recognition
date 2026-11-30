"""Витягує ключові точки з корпусу Zenodo «A Multimodal Corpus of Ukrainian Dactyls»
(архів «frame data.zip») і зберігає їх у CSV з офіційним поділом train/val/test.

Очікувана структура (назви літер можуть бути "биті", напр. «╨░» замість «а» —
скрипт сам це виправляє):

    frame data/
        train/<літера>/<vid...>/<кадри .jpg/.png>
        val/<літера>/...
        test/<літера>/...

Запуск:
    python extract_frame_dataset.py --check     # датасет у datasets/frame data
    python extract_frame_dataset.py             # обробка
    python extract_frame_dataset.py "C:/інший/шлях/frame data"        # лише перевірити назви й порахувати файли
    python extract_frame_dataset.py "..." --every 2      # брати кожен 2-й кадр (більше даних, довше)

Результат: data/zenodo/train.csv, val.csv, test.csv
"""
import argparse
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from src.config import ALPHABET, DATASET_DIR, ZENODO_CSV_DIR

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "val", "test"]

# Літери, які можуть прийти як "базова + діакритичний знак"
_COMBINED = {"ӥ": "й", "ӣ": "й", "ї": "ї", "й": "й"}


def _as_letter(s: str):
    """Повертає українську літеру (велику), якщо рядок — рівно одна літера абетки."""
    s = unicodedata.normalize("NFC", s.strip())
    s = _COMBINED.get(s.lower(), s)
    if len(s) == 2 and unicodedata.combining(s[1]):
        base = s[0].lower()
        s = {"і": "ї", "и": "й"}.get(base, s)
    s = s.upper()
    return s if s in ALPHABET else None


def fix_folder_name(name: str):
    """Відновлює літеру з назви папки, зокрема з "битого" кодування."""
    letter = _as_letter(name)
    if letter:
        return letter
    for wrong in ("cp866", "cp437", "cp1251", "latin-1"):
        try:
            letter = _as_letter(name.encode(wrong).decode("utf-8"))
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if letter:
            return letter
    return None


def discover(root: Path, with_mirror: bool, every: int):
    """Знаходить усі кадри. Повертає {split: [(letter, video_id, path), ...]} і список проблем."""
    items, problems = defaultdict(list), []
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            problems.append(f"немає папки {split_dir}")
            continue
        for letter_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            letter = fix_folder_name(letter_dir.name)
            if letter is None:
                codes = " ".join(f"U+{ord(c):04X}" for c in letter_dir.name)
                problems.append(f"{split}: не впізнав папку «{letter_dir.name}» ({codes})")
                continue
            for img in letter_dir.rglob("*"):
                if img.suffix.lower() not in IMG_EXT:
                    continue
                video = img.parent.name if img.parent != letter_dir else "_"
                if "mirror" in video.lower() and not with_mirror:
                    continue
                items[split].append((letter, f"{letter}/{video}", img))
    # проріджуємо кадри всередині кожного відео
    for split in items:
        by_video = defaultdict(list)
        for it in items[split]:
            by_video[it[1]].append(it)
        items[split] = [it for vid in sorted(by_video)
                        for it in sorted(by_video[vid], key=lambda x: x[2].name)[::every]]
    return items, problems


def report(items, problems):
    print("\nЗнайдено (після проріджування):")
    for split in SPLITS:
        rows = items.get(split, [])
        letters = Counter(l for l, _, _ in rows)
        videos = len({v for _, v, _ in rows})
        print(f"  {split:5s}: {len(rows):6d} кадрів, {videos:4d} відео, {len(letters)} літер")
    all_letters = {l for rows in items.values() for l, _, _ in rows}
    missing = [l for l in ALPHABET if l not in all_letters]
    print(f"  літери: {''.join(l for l in ALPHABET if l in all_letters)}")
    if missing:
        print(f"  ⚠ немає в датасеті: {''.join(missing)}")
    for p in problems:
        print(f"  ⚠ {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, nargs="?", default=DATASET_DIR,
                    help=f"папка датасету (за замовчуванням {DATASET_DIR})")
    ap.add_argument("--every", type=int, default=3,
                    help="брати кожен N-й кадр відео (сусідні кадри майже однакові)")
    ap.add_argument("--with-mirror", action="store_true",
                    help="включати віддзеркалені копії vid*_mirror (для нашої моделі це "
                         "майже дублікати, бо ліву руку ми й так віддзеркалюємо)")
    ap.add_argument("--check", action="store_true", help="лише перевірити, нічого не обробляти")
    ap.add_argument("--out", type=Path, default=ZENODO_CSV_DIR)
    ap.add_argument("--pad", type=float, default=0.2,
                    help="додати рамку навколо кадру (частка розміру): MediaPipe краще "
                         "знаходить кисть, якщо кадр щільно обрізаний по руці")
    args = ap.parse_args()

    if not args.root.is_dir():
        raise SystemExit(f"Не знайдено папку датасету: {args.root}\n"
                         f"Розпакуйте frame data.zip у {DATASET_DIR} або вкажіть шлях.")
    items, problems = discover(args.root, args.with_mirror, args.every)
    report(items, problems)
    if args.check:
        return

    import cv2
    import numpy as np
    from src.dataset import append_rows
    from src.features import normalize
    from src.hand_detector import HandDetector

    args.out.mkdir(parents=True, exist_ok=True)
    with HandDetector("image") as det:
        for split in SPLITS:
            rows_in = items.get(split, [])
            if not rows_in:
                continue
            out = args.out / f"{split}.csv"
            out.unlink(missing_ok=True)
            ok, miss, t0 = 0, Counter(), time.perf_counter()
            buf = []
            for i, (letter, video, path) in enumerate(rows_in, 1):
                # cv2.imread на Windows не читає шляхи з кирилицею, тому так:
                img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None and args.pad > 0:
                    b = int(max(img.shape[:2]) * args.pad)
                    img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                if img is not None and min(img.shape[:2]) < 256:
                    k = 256 / min(img.shape[:2])
                    img = cv2.resize(img, None, fx=k, fy=k)
                hands = det.detect(img) if img is not None else []
                if hands:
                    pts, handed, _ = hands[0]
                    buf.append((letter, f"{split}:{video}", normalize(pts, handed)))
                    ok += 1
                else:
                    miss[letter] += 1
                if len(buf) >= 500 or i == len(rows_in):
                    append_rows(out, buf)
                    buf = []
                if i % 200 == 0 or i == len(rows_in):
                    el = time.perf_counter() - t0
                    eta = el / i * (len(rows_in) - i)
                    print(f"\r{split}: {i}/{len(rows_in)}  з кистю: {ok}  "
                          f"залишилось ~{eta / 60:.1f} хв", end="", flush=True)
            print()
            if miss:
                worst = ", ".join(f"{l}:{n}" for l, n in miss.most_common(5))
                print(f"  без кисті: {sum(miss.values())} кадрів (найбільше: {worst})")
            print(f"  → {out}")
    print("\nДалі: python train.py --train data/zenodo/train.csv data/zenodo/val.csv "
          "--test data/zenodo/test.csv")


if __name__ == "__main__":
    main()
