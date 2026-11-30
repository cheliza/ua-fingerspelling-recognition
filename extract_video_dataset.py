"""Витягує ключові точки з ВІДЕО корпусу Zenodo (архіви cropped_videos-*.zip).

Навіщо відео, якщо вже є кадри:
  * у відео можуть бути літери, яких немає в «frame data» (Ц, Ч, Ю);
  * лише у відео видно РУХ — без нього не розрізнити Г/Ґ, І/Ї, И/Й, Ш/Щ.

Шукає відео в усіх папках datasets/videos_part*/ (будь-якої глибини). Літеру й частину
(train/val/test) визначає за назвами папок у шляху; «биті» назви виправляє.

    python extract_video_dataset.py --check     # лише показати, що знайдено
    python extract_video_dataset.py             # обробка → data/videos/videos.npz
"""
import argparse
import hashlib
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from extract_frame_dataset import fix_folder_name
from src.config import ALPHABET, DATA_DIR, ROOT

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
SPLITS = ("train", "val", "test")
OUT = DATA_DIR / "videos" / "videos.npz"


def describe(path: Path, root: Path):
    """(літера, split) з частин шляху. split=None, якщо в шляху немає train/val/test."""
    parts = path.relative_to(root).parts[:-1]
    letter = split = None
    for part in reversed(parts):          # найглибша папка-літера
        letter = fix_folder_name(part)
        if letter:
            break
    if letter is None:                     # може, літера в назві файлу: «А_vid01.mp4»
        letter = fix_folder_name(path.stem.split("_")[0])
    for part in parts:
        if part.lower() in SPLITS:
            split = part.lower()
    return letter, split


def fallback_split(video_id: str):
    """Стабільний псевдовипадковий поділ 80/10/10, якщо в шляху немає train/val/test."""
    h = int(hashlib.md5(video_id.encode("utf-8")).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def scene_id(name: str):
    """«scene19» / «scene32_val_complement» → «19»."""
    m = re.match(r"scene0*(\d+)", name.lower())
    return m.group(1) if m else None


def scene_splits(names, test_every=6, val_offset=3):
    """Поділ ЦІЛИМИ сценами (тест — записи, яких модель не бачила взагалі):
    кожна 6-та сцена → test, кожна 6-та зі зсувом 3 → val, решта → train (~70/15/15)."""
    out = {}
    for i, n in enumerate(names):
        out[n] = "test" if i % test_every == 0 else "val" if i % test_every == val_offset else "train"
    return out


def discover(roots, with_mirror, order=None):
    """Повертає відео з мітками. Два формати датасету:
    1) <split>/<літера>/... — літера й split з назв папок;
    2) cropped_videos/sceneNN/<дата_час>.mp4 — одна сцена = вся абетка по черзі:
       мітка = позиція відео в сцені (за назвою-часом), лише для сцен з 33 відео."""
    order = order or ALPHABET
    found, problems, no_split = [], [], 0
    scenes = defaultdict(list)
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() not in VIDEO_EXT:
                continue
            rel = p.relative_to(root.parent)
            if not with_mirror and "mirror" in str(rel).lower():
                continue
            if scene_id(p.parent.name) is not None:
                scenes[p.parent.name].append(p)   # за назвою: сцена буває в кількох архівах
                continue
            letter, split = describe(p, root)
            if letter is None:
                problems.append(str(rel))
                continue
            vid = str(rel).replace("\\", "/")
            if split is None:
                split, no_split = fallback_split(vid), no_split + 1
            found.append({"path": p, "id": vid, "letter": letter, "split": split})

    info = {"scenes": len(scenes), "complete": 0, "partial": [], "split_src": Counter()}
    complete = sorted([n for n, v in scenes.items() if len(v) == len(order)],
                      key=lambda n: int(scene_id(n)))
    info["partial"] = [f"{n}:{len(v)}" for n, v in sorted(scenes.items()) if len(v) != len(order)]
    info["complete"] = len(complete)
    splits = scene_splits(complete)
    for name in complete:
        vids = sorted(scenes[name], key=lambda x: x.name)   # назва = дата_час зйомки
        split = splits[name]
        info["split_src"][split] += 1
        for pos, p in enumerate(vids):
            try:
                rel = p.relative_to(ROOT / "datasets")
            except ValueError:
                rel = p.relative_to(p.parents[3])
            found.append({"path": p, "id": str(rel).replace("\\", "/"), "letter": order[pos],
                          "split": split, "scene": name, "pos": pos})
    return found, problems, no_split, info


def report(found, problems, no_split, info=None):
    if info and info["scenes"]:
        print(f"\nСцени (одна сцена = вся абетка по черзі; частини з різних архівів об'єднано): "
              f"{info['scenes']}, повних (33 відео): {info['complete']}")
        if info["partial"]:
            print(f"  неповні сцени пропущено (не можна надійно визначити літери): "
                  f"{', '.join(info['partial'])}")
        print(f"  поділ цілими сценами: {dict(info['split_src'])}")
    by = defaultdict(Counter)
    for v in found:
        by[v["split"]][v["letter"]] += 1
    print("\nЗнайдено відео (без _mirror):")
    for s in SPLITS:
        c = by.get(s, Counter())
        print(f"  {s:5s}: {sum(c.values()):5d} відео, {len(c)} літер")
    letters = {v["letter"] for v in found}
    print(f"  літери: {''.join(l for l in ALPHABET if l in letters)}")
    missing = [l for l in ALPHABET if l not in letters]
    if missing:
        print(f"  ⚠ немає у відео: {''.join(missing)}")
    if no_split:
        print(f"  ⚠ {no_split} відео без папки train/val/test — поділено автоматично 80/10/10")
    if problems:
        print(f"  ⚠ не вдалося визначити літеру для {len(problems)} файлів, напр.: {problems[:3]}")
    print("\n  Відео на літеру (train):",
          " ".join(f"{l}:{by['train'][l]}" for l in ALPHABET if by['train'][l]))


def read_frames(path: Path, max_frames: int, tmpdir: Path):
    """Кадри й час (с). Відео копіюється в тимчасовий файл з ASCII-шляхом,
    бо OpenCV на Windows не відкриває шляхи з кирилицею."""
    import cv2
    tmp = tmpdir / f"v{path.suffix.lower()}"
    shutil.copyfile(path, tmp)
    cap = cv2.VideoCapture(str(tmp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not (1 <= fps <= 240):
        fps = 30.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        return [], [], fps
    idx = np.unique(np.linspace(0, len(frames) - 1, min(max_frames, len(frames))).round().astype(int))
    return [frames[i] for i in idx], [i / fps for i in idx], fps


def verify(found):
    """Гіпотеза «позиція в сцені = літера абетки»: розпізнаємо по 3 кадри з кожного відео
    навченою статичною моделлю і порівнюємо з очікуваною літерою."""
    import cv2
    from src.config import DYNAMIC_FROM_BASE
    from src.hand_detector import HandDetector
    from src.predictor import LetterPredictor

    base_of = {d: b for b, d in DYNAMIC_FROM_BASE.items()}
    pred = LetterPredictor()
    known = set(pred.shape_classes)
    scene_vids = [v for v in found if "pos" in v]
    if not scene_vids:
        print("Немає сцен для перевірки")
        return
    by_pos = defaultdict(Counter)
    ok = total = 0
    print(f"\nПеревіряю {len(scene_vids)} відео (по 3 кадри)...")
    with HandDetector("image") as det, tempfile.TemporaryDirectory() as td:
        for k, v in enumerate(scene_vids):
            frames, _, _ = read_frames(v["path"], 9, Path(td))
            probs = []
            for fr in frames[3:6]:
                b = int(max(fr.shape[:2]) * 0.2)
                fr = cv2.copyMakeBorder(fr, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                hands = det.detect(fr)
                if hands:
                    probs.append(pred.proba(hands[0][0], hands[0][1]))
            if not probs:
                continue
            guess = str(pred.classes[int(np.mean(probs, 0).argmax())])
            by_pos[v["pos"]][guess] += 1
            expected = base_of.get(v["letter"], v["letter"])
            if expected in known:
                total += 1
                ok += guess == expected
            if (k + 1) % 50 == 0:
                print(f"\r  {k + 1}/{len(scene_vids)}", end="", flush=True)
    print("\n\nПозиція → очікувана літера → що найчастіше бачить модель (частка сцен):")
    for pos in sorted(by_pos):
        c = by_pos[pos]
        top, n = c.most_common(1)[0]
        exp = ALPHABET[pos]
        mark = "✓" if base_of.get(exp, exp) == top else ("?" if base_of.get(exp, exp) not in known else "✗")
        print(f"  {pos + 1:2d}. {exp} → {top} ({n}/{sum(c.values())}) {mark}")
    share = ok / total if total else 0
    print(f"\nЗбіг для літер, які знає модель: {ok}/{total} = {share:.1%}")
    if share >= 0.8:
        print("ГІПОТЕЗУ ПІДТВЕРДЖЕНО: позиція відео в сцені = літера абетки. Можна обробляти.")
    else:
        print("⚠ Збіг низький — порядок літер інший. Надішліть цей вивід, щоб виправити.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", type=Path, nargs="*",
                    help="папки з відео (за замовчуванням усі datasets/videos_part*)")
    ap.add_argument("--max-frames", type=int, default=30, help="кадрів на відео (рівномірно)")
    ap.add_argument("--with-mirror", action="store_true")
    ap.add_argument("--pad", type=float, default=0.2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="перевірити мітки сцен навченою статичною моделлю (кілька хвилин)")
    args = ap.parse_args()

    roots = args.roots or sorted((ROOT / "datasets").glob("videos_part*"))
    roots = [r for r in roots if r.is_dir()]
    if not roots:
        raise SystemExit("Не знайдено папок з відео (очікую datasets/videos_part1 … videos_part5)")
    print("Папки:", ", ".join(str(r) for r in roots))
    found, problems, no_split, info = discover(roots, args.with_mirror)
    report(found, problems, no_split, info)
    if args.verify:
        verify(found)
        return
    if args.check or not found:
        return

    import cv2
    from src.hand_detector import HandDetector

    raw, handed, times, vid_index = [], [], [], []
    v_letter, v_split, v_id, v_fps, v_frames = [], [], [], [], []
    t0 = time.perf_counter()
    no_hand = Counter()
    with HandDetector("image") as det, tempfile.TemporaryDirectory() as td:
        for k, v in enumerate(found):
            try:
                frames, ts, fps = read_frames(v["path"], args.max_frames, Path(td))
            except Exception as e:  # пошкоджений файл — пропускаємо
                print(f"\n  ⚠ не прочитав {v['id']}: {e}")
                continue
            vi = len(v_id)
            got = 0
            for fr, t in zip(frames, ts):
                if args.pad > 0:
                    b = int(max(fr.shape[:2]) * args.pad)
                    fr = cv2.copyMakeBorder(fr, b, b, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                if min(fr.shape[:2]) < 256:
                    s = 256 / min(fr.shape[:2])
                    fr = cv2.resize(fr, None, fx=s, fy=s)
                hands = det.detect(fr)
                if not hands:
                    continue
                pts, hd, _ = hands[0]
                raw.append(pts)
                handed.append(hd == "Left")
                times.append(t)
                vid_index.append(vi)
                got += 1
            if got == 0:
                no_hand[v["letter"]] += 1
            v_letter.append(v["letter"])
            v_split.append(v["split"])
            v_id.append(v["id"])
            v_fps.append(fps)
            v_frames.append(len(frames))
            if (k + 1) % 20 == 0 or k + 1 == len(found):
                el = time.perf_counter() - t0
                print(f"\r  {k + 1}/{len(found)} відео, кадрів з кистю: {len(raw)}, "
                      f"залишилось ~{el / (k + 1) * (len(found) - k - 1) / 60:.1f} хв",
                      end="", flush=True)
    print()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        raw=np.asarray(raw, np.float32).reshape(-1, 21, 3),
        left=np.asarray(handed, bool), t=np.asarray(times, np.float32),
        vid=np.asarray(vid_index, np.int32),
        v_letter=np.asarray(v_letter), v_split=np.asarray(v_split), v_id=np.asarray(v_id),
        v_fps=np.asarray(v_fps, np.float32), v_frames=np.asarray(v_frames, np.int32),
    )
    if no_hand:
        print(f"  відео, де кисть не знайдено жодного разу: {sum(no_hand.values())} "
              f"({', '.join(f'{l}:{n}' for l, n in no_hand.most_common(6))})")
    print(f"Збережено {OUT} ({OUT.stat().st_size // 1024} КБ). Далі: 3_train.bat")


if __name__ == "__main__":
    main()
