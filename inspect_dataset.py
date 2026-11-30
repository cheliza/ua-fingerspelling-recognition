"""Коротка текстова схема папки з датасетом (замість скріншота).

    python inspect_dataset.py "D:/datasets/frame data"

Виводить дерево папок з кількістю файлів і кількома прикладами назв.
Схожі папки (напр. 33 папки-літери) згортаються в один рядок.
Результат також зберігається в dataset_structure.txt — його можна надіслати.
Читає лише назви файлів і папок, вміст файлів не відкриває.
"""
import os
import sys
from collections import Counter
from pathlib import Path

MAX_DEPTH = 5        # наскільки глибоко заходити
MAX_DETAILED = 6     # скільки підпапок показувати детально, решта — згорнуто
SAMPLES = 3          # скільки прикладів назв файлів показати

lines = []


def out(s=""):
    print(s)
    lines.append(s)


def scan(path: Path):
    try:
        entries = list(os.scandir(path))
    except PermissionError:
        return [], []
    dirs = sorted((e for e in entries if e.is_dir()), key=lambda e: e.name)
    files = sorted((e.name for e in entries if e.is_file()))
    return dirs, files


def count_all(path: Path):
    n, ext = 0, Counter()
    for _, _, fs in os.walk(path):
        n += len(fs)
        ext.update(Path(f).suffix.lower() or "(без розширення)" for f in fs)
    return n, ext


def fmt_ext(ext: Counter):
    return ", ".join(f"{e}×{c}" for e, c in ext.most_common(4))


def walk(path: Path, depth: int, indent: str):
    dirs, files = scan(path)
    if files:
        ext = Counter(Path(f).suffix.lower() or "(без розширення)" for f in files)
        out(f"{indent}[{len(files)} файлів тут: {fmt_ext(ext)}]  напр.: "
            + ", ".join(files[:SAMPLES]))
    if not dirs:
        return
    if depth >= MAX_DEPTH:
        out(f"{indent}... ще {len(dirs)} папок (глибше не заходжу)")
        return

    # Якщо всі підпапки "листові" (без своїх підпапок) — згортаємо в один блок
    leaf_info = []
    for d in dirs:
        sub_dirs, sub_files = scan(Path(d.path))
        if sub_dirs:
            leaf_info = None
            break
        leaf_info.append((d.name, sub_files))
    if leaf_info and len(leaf_info) > 2:
        names = [n for n, _ in leaf_info]
        counts = [len(f) for _, f in leaf_info]
        ext = Counter(Path(f).suffix.lower() or "(без розширення)"
                      for _, fs in leaf_info for f in fs)
        out(f"{indent}{len(names)} папок без підпапок: " + ", ".join(names[:60])
            + (" ..." if len(names) > 60 else ""))
        out(f"{indent}  файлів у кожній: від {min(counts)} до {max(counts)}; {fmt_ext(ext)}")
        first = next((fs for _, fs in leaf_info if fs), [])
        if first:
            out(f"{indent}  приклад з {names[0]}/: " + ", ".join(first[:SAMPLES]))
        return

    detailed, rest = dirs[:MAX_DETAILED], dirs[MAX_DETAILED:]
    for d in detailed:
        n, ext = count_all(Path(d.path))
        out(f"{indent}{d.name}/   (файлів усередині: {n}; {fmt_ext(ext)})")
        walk(Path(d.path), depth + 1, indent + "    ")
    if rest:
        names = [d.name for d in rest]
        out(f"{indent}... ще {len(rest)} папок на цьому рівні: " + ", ".join(names[:40])
            + (" ..." if len(names) > 40 else ""))


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Вкажіть папку: python inspect_dataset.py "шлях/до/датасету"')
    root = Path(sys.argv[1]).expanduser()
    if not root.is_dir():
        raise SystemExit(f"Папку не знайдено: {root}")
    total, ext = count_all(root)
    out(f"{root.name}/   (усього файлів: {total}; {fmt_ext(ext)})")
    walk(root, 1, "    ")
    Path("dataset_structure.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nЗбережено в dataset_structure.txt")


if __name__ == "__main__":
    main()
