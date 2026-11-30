"""Серія експериментів для звіту. Робоча модель (models/classifier.joblib) не змінюється.

    python run_experiments.py              # усі експерименти (~15–30 хв)
    python run_experiments.py --fast       # лише MLP і SVM, швидше

Кожен експеримент → reports/<назва>/ (графіки, матриця помилок, results.json).
Підсумкова таблиця → reports/experiments.md (можна вставити у звіт).
"""
import argparse
import json
import subprocess
import sys

from src.config import REPORTS_DIR

EXPERIMENTS = [
    ("all_letters", "Усі 30 літер (зі статичними кадрами динамічних)", []),
    ("static", "Лише статичні літери (без Ґ, Ї, Й, Щ)", ["--only-static"]),
    ("static_no_aug", "Статичні літери, без аугментації", ["--only-static", "--aug", "0"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="порівнювати лише MLP і SVM")
    args = ap.parse_args()
    extra = ["--models", "MLP", "SVM"] if args.fast else []

    rows = []
    for name, title, flags in EXPERIMENTS:
        print(f"\n==================== {title} ====================", flush=True)
        cmd = [sys.executable, "train.py", "--experiment", name, *flags, *extra]
        if subprocess.run(cmd).returncode != 0:
            print(f"Експеримент {name} завершився з помилкою")
            continue
        res = json.loads((REPORTS_DIR / name / "results.json").read_text(encoding="utf-8"))
        best = res["best"]
        for model, m in res["results"].items():
            rows.append((title, len(res["classes"]), model, m["random_acc"], m["random_f1"],
                         m["latency_ms"], model == best))

    lines = ["| Експеримент | Літер | Модель | Accuracy | Macro-F1 | мс/кадр |",
             "|---|---|---|---|---|---|"]
    for title, n, model, acc, f1, lat, is_best in rows:
        star = " **★**" if is_best else ""
        lines.append(f"| {title} | {n} | {model}{star} | {acc:.3f} | {f1:.3f} | {lat:.2f} |")
    table = "\n".join(lines)
    (REPORTS_DIR / "experiments.md").write_text(
        "# Результати експериментів (тестова вибірка)\n\n" + table + "\n", encoding="utf-8")
    print("\n" + table)
    print(f"\nТаблиця збережена: {REPORTS_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
