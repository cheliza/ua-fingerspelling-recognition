"""Навчання та порівняння класифікаторів поверх ключових точок.

    python train.py                 # data/zenodo/*.csv (якщо є), інакше всі data/*.csv
    python train.py --data data/ivan.csv data/olena.csv
    python train.py --train data/zenodo/train.csv data/zenodo/val.csv --test data/zenodo/test.csv

Оцінювання:
  * якщо задано --test — навчання на --train, оцінка на --test (офіційний поділ датасету);
  * random split 80/20 (стратифікований) — "знайомі" люди;
  * leave-one-signer-out (якщо в даних >= 2 людей) — узагальнення на нову людину.
Аугментація застосовується лише до тренувальної частини.
"""
import argparse
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (CLASSIFIER_PATH, DATA_DIR, DYNAMIC_LETTERS, REPORTS_DIR,
                        ZENODO_CSV_DIR, alphabet_key)
from src.dataset import load
from src.features import augment, batch_features


def make_models(seed):
    return {
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=10, gamma="scale", random_state=seed), ensemble=False)),
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=400,
            early_stopping=True, random_state=seed)),
    }


def augmented(X_pts, y, rng, n):
    if n <= 0:
        return X_pts, y
    xs, ys = [X_pts], [y]
    for p, label in zip(X_pts, y):
        aug = augment(p, rng, n)
        xs.append(np.stack(aug))
        ys.append(np.full(len(aug), label))
    return np.concatenate(xs), np.concatenate(ys)


def fit_eval(model, Xtr_pts, ytr, Xte_pts, yte, rng, n_aug):
    Xtr_pts, ytr = augmented(Xtr_pts, ytr, rng, n_aug)
    model.fit(batch_features(Xtr_pts), ytr)
    pred = model.predict(batch_features(Xte_pts))
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro"), pred


def plot_confusion(y_true, y_pred, labels, path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Передбачено")
    ax.set_ylabel("Істинна літера")
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}"[1:] if cm[i, j] < 1 else "1",
                        ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results, path):
    names = list(results)
    keys = [k for k in ("random_f1", "loso_f1") if any(k in results[n] for n in names)]
    titles = {"random_f1": "тестова вибірка", "loso_f1": "нова людина (LOSO)"}
    x = np.arange(len(names))
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, k in enumerate(keys):
        vals = [results[n].get(k, 0) for n in names]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=titles[k])
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.set_title("Порівняння класифікаторів")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=None)
    ap.add_argument("--train", nargs="*", default=None, help="файли для навчання")
    ap.add_argument("--test", nargs="*", default=None, help="файли для тесту (окремий поділ)")
    ap.add_argument("--only-static", action="store_true",
                    help="викинути динамічні літери (Ґ, Ї, Й, Щ) з навчання й тесту")
    ap.add_argument("--aug", type=int, default=3, help="аугментованих копій на зразок")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--experiment", default=None,
                    help="назва експерименту: звіти підуть у reports/<назва>/, "
                         "робоча модель models/classifier.joblib НЕ перезаписується")
    ap.add_argument("--models", nargs="*", default=None,
                    help="які моделі порівнювати (за замовчуванням усі): kNN SVM RandomForest MLP")
    args = ap.parse_args()
    reports = REPORTS_DIR / args.experiment if args.experiment else REPORTS_DIR

    # Без аргументів: якщо вже є CSV з датасету Zenodo — беремо його офіційний поділ
    zen = ZENODO_CSV_DIR
    if not (args.data or args.train or args.test) and (zen / "test.csv").exists():
        args.train = [p for p in (zen / "train.csv", zen / "val.csv") if p.exists()]
        args.test = [zen / "test.csv"]
        print(f"Використовую датасет Zenodo: train+val → навчання, test → оцінка")

    def keep(X_, y_, s_):
        if not args.only_static:
            return X_, y_, s_
        m = ~np.isin(y_, list(DYNAMIC_LETTERS))
        return X_[m], y_[m], s_[m]

    if args.test:
        X, y, signers = keep(*load(args.train or args.data))
        Xte_fixed, yte_fixed, _ = keep(*load(args.test))
    else:
        paths = args.data or sorted(DATA_DIR.glob("*.csv"))
        if not paths:
            raise SystemExit("Немає даних у data/. Спершу запустіть collect_data.py")
        X, y, signers = keep(*load(paths))
    labels = sorted(set(y), key=alphabet_key)
    uniq_signers = sorted(set(signers))
    print(f"Зразків: {len(y)}, класів: {len(labels)}, людей/джерел: {len(uniq_signers)}")
    if args.test:
        print(f"Окремий тест: {len(yte_fixed)} зразків")
    reports.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    results = {}
    if args.test:
        Xtr, Xte, ytr, yte = X, Xte_fixed, y, yte_fixed
    else:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=args.seed)
    preds_random = {}
    all_models = make_models(args.seed)
    if args.models:
        all_models = {n: m for n, m in all_models.items()
                      if any(n.lower().startswith(x.lower()) for x in args.models)}
    for name, model in all_models.items():
        t0 = time.perf_counter()
        acc, f1, pred = fit_eval(model, Xtr, ytr, Xte, yte, rng, args.aug)
        f = batch_features(Xte[:1])
        t1 = time.perf_counter()
        for _ in range(50):
            model.predict_proba(f)
        lat = (time.perf_counter() - t1) / 50 * 1000
        results[name] = {"random_acc": acc, "random_f1": f1, "latency_ms": lat,
                         "train_s": t1 - t0}
        preds_random[name] = pred
        print(f"[test]   {name:13s} acc={acc:.3f}  macroF1={f1:.3f}  {lat:.2f} мс/кадр")

    do_loso = not args.test and 2 <= len(uniq_signers) <= 20
    if do_loso:
        for name in results:
            accs, f1s = [], []
            for s in uniq_signers:
                te = signers == s
                model = make_models(args.seed)[name]
                acc, f1, _ = fit_eval(model, X[~te], y[~te], X[te], y[te], rng, args.aug)
                accs.append(acc)
                f1s.append(f1)
            results[name].update(loso_acc=float(np.mean(accs)), loso_f1=float(np.mean(f1s)))
            print(f"[LOSO]   {name:13s} acc={np.mean(accs):.3f}  macroF1={np.mean(f1s):.3f}")

    key = "loso_f1" if do_loso else "random_f1"
    best = max(results, key=lambda n: results[n][key])
    print(f"\nНайкраща модель: {best} (за macro-F1, "
          f"{'нова людина' if do_loso else 'тестова вибірка'})")

    report = classification_report(yte, preds_random[best], labels=labels, digits=3,
                                   zero_division=0)
    print(report)
    (reports / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion(yte, preds_random[best], labels, reports / "confusion_matrix.png",
                   f"Матриця помилок — {best} (тестова вибірка)")
    plot_comparison(results, reports / "model_comparison.png")
    with open(reports / "results.json", "w", encoding="utf-8") as f:
        json.dump({"n_samples": int(len(y)), "classes": labels, "signers": uniq_signers,
                   "best": best, "results": results,
                   "eval": "окремий test" if args.test else "випадкові 20%",
                   "only_static": args.only_static, "aug": args.aug}, f, ensure_ascii=False, indent=2)

    if args.experiment:
        print(f"Експеримент «{args.experiment}»: звіти в {reports}/ (робоча модель не змінена)")
        return

    # фінальна модель — на всіх даних
    final = make_models(args.seed)[best]
    Xa, ya = augmented(X, y, rng, args.aug)
    final.fit(batch_features(Xa), ya)
    CLASSIFIER_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "name": best, "classes": list(final.classes_)}, CLASSIFIER_PATH)
    print(f"Збережено {CLASSIFIER_PATH}; графіки та звіт — у {reports}/")


if __name__ == "__main__":
    main()
