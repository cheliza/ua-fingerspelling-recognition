"""Діагностика: як у відео-архівах Zenodo позначено літери.

    python diagnose_videos.py

Читає лише назви файлів і папок (і перші рядки текстових файлів розмітки, якщо такі є).
Результат також зберігається в videos_diagnosis.txt — його можна надіслати.
"""
from collections import Counter
from pathlib import Path

from src.config import ROOT

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
TEXT_EXT = {".csv", ".json", ".txt", ".tsv", ".xlsx", ".xls", ".xml", ".yaml", ".yml", ".md"}
lines = []


def out(s=""):
    print(s)
    lines.append(str(s))


def main():
    ds = ROOT / "datasets"
    parts = sorted(ds.glob("videos_part*"))
    videos, others = [], []
    for part in parts:
        for p in part.rglob("*"):
            if p.is_file():
                (videos if p.suffix.lower() in VIDEO_EXT else others).append(p)

    out(f"Частин: {len(parts)}, відео: {len(videos)}, інших файлів: {len(others)}")
    out("\n1) Інші файли (можлива розмітка):")
    for p in others[:30]:
        out(f"   {p.relative_to(ds)}  ({p.stat().st_size // 1024} КБ)")
    for p in [o for o in others if o.suffix.lower() in TEXT_EXT][:5]:
        out(f"\n   --- перші рядки {p.name} ---")
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for _ in range(8):
                    line = f.readline()
                    if not line:
                        break
                    out("   " + line.rstrip()[:200])
        except Exception as e:
            out(f"   (не прочитав: {e})")

    out("\n2) Структура папок з відео (рівні шляху):")
    depth = Counter(len(p.relative_to(ds).parts) for p in videos)
    out(f"   глибина шляху: {dict(depth)}")
    folders = Counter(p.parent.relative_to(ds).as_posix() for p in videos)
    out(f"   папок з відео: {len(folders)}; приклади: ")
    for f, n in list(folders.items())[:12]:
        out(f"     {f}  — {n} відео")
    out("   приклади назв відео: " + ", ".join(p.name for p in videos[:8]))

    out("\n3) Чи збігаються назви відео з папками в «frame data»:")
    fd = ds / "frame data"
    if not fd.is_dir():
        out("   папки frame data немає")
    else:
        frame_dirs = [p for p in fd.glob("*/*/*") if p.is_dir()]
        out(f"   папок-відео у frame data: {len(frame_dirs)}; приклади назв: "
            + ", ".join(p.name for p in frame_dirs[:8]))
        sample = frame_dirs[0] if frame_dirs else None
        if sample:
            files = sorted(x.name for x in sample.iterdir())[:5]
            out(f"   приклад кадрів у {sample.name}: {', '.join(files)}")
        stems = {p.stem.lower() for p in videos}
        names = {p.name.lower().replace("_mirror", "") for p in frame_dirs}
        hits = [n for n in names if n in stems or any(n in s or s in n for s in list(stems)[:2000])]
        out(f"   збігів назв: {len(hits)} з {len(names)}; приклади: {hits[:5]}")
        frame_files = {x.stem.lower() for d in frame_dirs[:300] for x in d.iterdir()}
        part_hits = [s for s in list(stems)[:3000] if any(s in ff for ff in frame_files)]
        out(f"   назви відео всередині назв кадрів: {len(part_hits)}; приклади: {part_hits[:5]}")

    Path("videos_diagnosis.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nЗбережено в videos_diagnosis.txt")


if __name__ == "__main__":
    main()
