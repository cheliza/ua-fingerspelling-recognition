"""Повна система: модель ФОРМИ кисті (один кадр) + модель РУХУ (вікно ~1 с).

    python train_full.py

Що робить:
  1. Модель форми: кадри з відео (поділ цілими сценами; з --with-frames ще й data/zenodo). Динамічні літери зливаються з базовою формою
     (Ґ→Г, Ї→І, Й→И, Щ→Ш). Порівнює MLP і SVM на val, найкращу донавчає на train+val.
  2. Модель руху: ковзні вікна по відео; ціль — «динамічна літера чи ні».
  3. Оцінка на TEST-відео, яких модель не бачила:
       * по відео (одне відео = один показ літери);
       * по вікнах ~1 с (так, як працює камера наживо).
     Окремо для статичних, динамічних і всіх літер.
  4. Зберігає models/classifier.joblib (його підхоплює веб-інтерфейс) і звіти в reports/full/.
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (CLASSIFIER_PATH, DATA_DIR, DYNAMIC_FROM_BASE, DYNAMIC_LETTERS, REPORTS_DIR,
                        ZENODO_CSV_DIR, alphabet_key)
from src.dataset import load
from src.features import augment, batch_features, normalize
from src.motion import combine, features_for, windows, WINDOW_S
from train import plot_confusion

VIDEOS = DATA_DIR / "videos" / "videos.npz"
OUT_DIR = REPORTS_DIR / "full"
BASE_OF = {d: b for b, d in DYNAMIC_FROM_BASE.items()}


def to_base(labels):
    return np.array([BASE_OF.get(l, l) for l in labels])


def shape_models(seed):
    return {
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=400, early_stopping=True,
            random_state=seed)),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=10, gamma="scale", random_state=seed), ensemble=False)),
    }


def motion_models(seed):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                               class_weight="balanced", n_jobs=-1,
                                               random_state=seed),
        "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
            SVC(C=3, gamma="scale", class_weight="balanced", random_state=seed), ensemble=False)),
    }


def with_aug(pts, y, rng, n):
    if n <= 0:
        return pts, y
    extra = [np.stack(augment(p, rng, n)) for p in pts]
    return np.concatenate([pts] + extra), np.concatenate([y] + [np.full(n, l) for l in y])


class Videos:
    """Обгортка над data/videos/videos.npz."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.raw, self.left, self.t, self.vid = d["raw"], d["left"], d["t"], d["vid"]
        self.letter, self.split = d["v_letter"], d["v_split"]
        self.norm = np.stack([normalize(p, "Left" if l else "Right")
                              for p, l in zip(self.raw, self.left)]) if len(self.raw) else \
            np.zeros((0, 21, 3), np.float32)
        self.frame_letter = self.letter[self.vid] if len(self.vid) else np.array([])
        self.frame_split = self.split[self.vid] if len(self.vid) else np.array([])

    def frames_of(self, v):
        return np.where(self.vid == v)[0]

    def ids(self, splits):
        return [v for v in range(len(self.letter)) if self.split[v] in splits]


def motion_dataset(V, vids):
    X, y, owner = [], [], []
    for v in vids:
        idx = V.frames_of(v)
        for w in windows(V.t[idx], len(idx)):
            j = idx[w]
            X.append(features_for(V.t[j], V.raw[j], V.left[j]))
            y.append(V.letter[v] in DYNAMIC_LETTERS)
            owner.append(v)
    return np.array(X), np.array(y, int), np.array(owner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with-frames", action="store_true",
                    help="додати до моделі форми кадри з data/zenodo (більше даних, але ті самі "
                         "записи можуть потрапити і в навчання, і в test-відео — оцінка буде завищена)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEOS.exists():
        raise SystemExit(f"Немає {VIDEOS}. Спершу: 2b_prepare_videos.bat")
    V = Videos(VIDEOS)
    print(f"Відео: {len(V.letter)}, кадрів з кистю: {len(V.raw)}")

    # ---------- 1. дані для моделі ФОРМИ ----------
    parts = {}
    have_csv = args.with_frames and all(
        (ZENODO_CSV_DIR / f"{s}.csv").exists() for s in ("train", "val", "test"))
    print("Модель форми вчиться " + ("на кадрах data/zenodo + відео" if have_csv else
          "лише на відео (поділ цілими сценами — чесна оцінка на нових записах)"))
    csv_letters = set()
    for s in ("train", "val", "test"):
        X_parts, y_parts = [], []
        if have_csv:
            Xc, yc, _ = load([ZENODO_CSV_DIR / f"{s}.csv"])
            X_parts.append(Xc)
            y_parts.append(yc)
            csv_letters |= set(yc)
        parts[s] = [X_parts, y_parts]
    for s in ("train", "val", "test"):
        m = (V.frame_split == s) & ~np.isin(V.frame_letter, list(csv_letters))
        if m.any():
            parts[s][0].append(V.norm[m])
            parts[s][1].append(V.frame_letter[m])
    data = {s: (np.concatenate(p[0]), to_base(np.concatenate(p[1]))) for s, p in parts.items()}
    from_videos = sorted(set(V.frame_letter) - csv_letters, key=alphabet_key)
    if from_videos and have_csv:
        print(f"Літери, взяті з відео (немає в frame data): {''.join(from_videos)}")
    shape_classes_all = sorted(set(data["train"][1]), key=alphabet_key)
    print(f"Форм кисті: {len(shape_classes_all)} ({''.join(shape_classes_all)})")

    # ---------- 2. модель ФОРМИ ----------
    Xtr, ytr = with_aug(*data["train"], rng, args.aug)
    Ftr, Fva = batch_features(Xtr), batch_features(data["val"][0])
    best_name, best_f1 = None, -1
    for name, m in shape_models(args.seed).items():
        t0 = time.perf_counter()
        m.fit(Ftr, ytr)
        f1 = f1_score(data["val"][1], m.predict(Fva), average="macro")
        print(f"[форма, val] {name:10s} macroF1={f1:.3f}  ({time.perf_counter() - t0:.0f} с)")
        if f1 > best_f1:
            best_name, best_f1 = name, f1
    Xall = np.concatenate([data["train"][0], data["val"][0]])
    yall = np.concatenate([data["train"][1], data["val"][1]])
    Xall, yall = with_aug(Xall, yall, rng, args.aug)
    shape = shape_models(args.seed)[best_name].fit(batch_features(Xall), yall)
    shape_classes = list(shape.classes_)
    p_test_frames = shape.predict_proba(batch_features(data["test"][0]))
    frame_acc = accuracy_score(data["test"][1], np.array(shape_classes)[p_test_frames.argmax(1)])
    print(f"Модель форми: {best_name}; точність по кадрах test (форма кисті): {frame_acc:.3f}")

    # ---------- 3. модель РУХУ ----------
    dyn_in_videos = sorted(set(V.letter) & DYNAMIC_LETTERS, key=alphabet_key)
    motion, motion_name = None, None
    if dyn_in_videos:
        Xm_tr, ym_tr, _ = motion_dataset(V, V.ids({"train"}))
        Xm_va, ym_va, own_va = motion_dataset(V, V.ids({"val"}))
        pair_letters = set(DYNAMIC_FROM_BASE) | DYNAMIC_LETTERS
        pair_va = np.isin(V.letter[own_va], list(pair_letters)) if len(own_va) else np.array([])
        print(f"Вікна руху: train {len(ym_tr)} (динамічних {ym_tr.sum()}), val {len(ym_va)}")
        best_ba = -1
        for name, m in motion_models(args.seed).items():
            m.fit(Xm_tr, ym_tr)
            if len(ym_va) and pair_va.any():
                ba = balanced_accuracy_score(ym_va[pair_va], m.predict(Xm_va[pair_va]))
            else:
                ba = 0.0
            print(f"[рух, val, пари Г/Ґ…] {name:12s} balanced acc={ba:.3f}")
            if ba > best_ba:
                motion_name, best_ba = name, ba
        Xm = np.concatenate([Xm_tr, Xm_va]) if len(Xm_va) else Xm_tr
        ym = np.concatenate([ym_tr, ym_va]) if len(ym_va) else ym_tr
        motion = motion_models(args.seed)[motion_name].fit(Xm, ym)
        if isinstance(motion, RandomForestClassifier):
            motion.set_params(n_jobs=1)  # для одного вікна потоки лише сповільнюють
    else:
        print("⚠ У відео немає динамічних літер — модель руху не навчається")
    dyn_map = {b: d for b, d in DYNAMIC_FROM_BASE.items() if motion is not None and d in set(V.letter)}

    # ---------- 4. оцінка на TEST-відео ----------
    y_vid, p_vid, y_win, p_win = [], [], [], []
    for v in V.ids({"test"}):
        idx = V.frames_of(v)
        if len(idx) == 0:
            continue
        ps = shape.predict_proba(batch_features(V.norm[idx]))
        wins = windows(V.t[idx], len(idx))
        pd_w = np.zeros(len(wins))
        if motion is not None and wins:
            Fm = np.array([features_for(V.t[idx[w]], V.raw[idx[w]], V.left[idx[w]]) for w in wins])
            pd_w = motion.predict_proba(Fm)[:, 1]
        classes, pv = combine(ps.mean(0), shape_classes, pd_w.mean() if len(pd_w) else 0.0, dyn_map)
        y_vid.append(V.letter[v])
        p_vid.append(classes[int(pv.argmax())])
        for w, pdv in zip(wins, pd_w):
            _, pw = combine(ps[w].mean(0), shape_classes, pdv, dyn_map)
            y_win.append(V.letter[v])
            p_win.append(classes[int(pw.argmax())])
    classes = list(classes) if y_vid else shape_classes
    y_vid, p_vid, y_win, p_win = map(np.array, (y_vid, p_vid, y_win, p_win))

    def group_acc(y, p, letters):
        m = np.isin(y, list(letters))
        return float(accuracy_score(y[m], p[m])) if m.any() else None

    static_l = [l for l in classes if l not in DYNAMIC_LETTERS]
    dyn_l = [l for l in classes if l in DYNAMIC_LETTERS]
    summary = {}
    print("\n================ РЕЗУЛЬТАТ НА TEST-ВІДЕО ================")
    for title, y, p in (("по відео", y_vid, p_vid), ("по вікнах ~1 с (як наживо)", y_win, p_win)):
        if not len(y):
            continue
        keep = np.isin(y, classes)
        y, p = y[keep], p[keep]
        r = {"all": float(accuracy_score(y, p)), "f1": float(f1_score(y, p, average="macro")),
             "static": group_acc(y, p, static_l), "dynamic": group_acc(y, p, dyn_l), "n": int(len(y))}
        summary[title] = r
        fmt = lambda x: "—" if x is None else f"{x:.3f}"
        print(f"{title:28s} усі: {fmt(r['all'])}  статичні: {fmt(r['static'])}  "
              f"динамічні: {fmt(r['dynamic'])}  (macro-F1 {fmt(r['f1'])}, n={r['n']})")

    labels = sorted(classes, key=alphabet_key)
    report = classification_report(y_vid, p_vid, labels=labels, digits=3, zero_division=0)
    print("\nПо літерах (по відео):\n" + report)
    (OUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion(y_vid, p_vid, labels, OUT_DIR / "confusion_matrix.png",
                   "Матриця помилок — повна система, test-відео")

    # швидкість одного кроку «наживо»: форма одного кадру + рух одного вікна
    lat = 0.0
    if len(V.raw):
        f1 = batch_features(V.norm[:1])
        t0 = time.perf_counter()
        for _ in range(20):
            shape.predict_proba(f1)
            if motion is not None:
                motion.predict_proba(features_for(V.t[:12], V.raw[:12], V.left[:12])[None])
        lat = (time.perf_counter() - t0) / 20 * 1000
    print(f"Час на кадр (форма + рух): {lat:.1f} мс")

    # ---------- 5. збереження ----------
    name = f"{best_name} (форма)" + (f" + {motion_name} (рух)" if motion is not None else "")
    joblib.dump({"model": shape, "name": name, "classes": shape_classes, "motion": motion,
                 "dyn_map": dyn_map, "window_s": WINDOW_S}, CLASSIFIER_PATH)
    full = {"name": name, "shape_model": best_name, "motion_model": motion_name,
            "frame_shape_acc": frame_acc, "letters": labels, "from_videos": from_videos,
            "summary": summary}
    (OUT_DIR / "results.json").write_text(json.dumps(full, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    # для вкладки «Про модель»: додаємо рядок повної системи до таблиці статичних моделей
    rpath = REPORTS_DIR / "results.json"
    web = json.loads(rpath.read_text(encoding="utf-8")) if rpath.exists() else {"results": {}}
    key = "по вікнах ~1 с (як наживо)" if "по вікнах ~1 с (як наживо)" in summary else "по відео"
    web["results"] = {k: v for k, v in web.get("results", {}).items()
                      if not k.startswith("Повна система")}
    web["results"][f"Повна система: {name}"] = {
        "random_acc": summary[key]["all"], "random_f1": summary[key]["f1"], "latency_ms": lat}
    web.update(best=f"Повна система: {name}", classes=labels, full=full,
               eval=f"статичні моделі — кадри test; повна система — test-відео, {key}")
    rpath.write_text(json.dumps(web, ensure_ascii=False, indent=2), encoding="utf-8")
    import shutil
    shutil.copyfile(OUT_DIR / "confusion_matrix.png", REPORTS_DIR / "confusion_matrix.png")
    print(f"Збережено {CLASSIFIER_PATH}; звіти — у {OUT_DIR}/")


if __name__ == "__main__":
    main()
