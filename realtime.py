"""Розпізнавання дактильних літер у реальному часі.

    python realtime.py                # базовий режим
    python realtime.py --dynamic      # + евристика для Ґ, Ї, Й, Щ (за рухом)

Літеру утримують ~0.5 с — вона додається в рядок тексту.
Клавіші: ПРОБІЛ — пробіл, Backspace — стерти, C — очистити, Q/Esc — вихід.
"""
import argparse
import time
from collections import deque

import cv2
import joblib
import numpy as np

from src.config import CLASSIFIER_PATH, DYNAMIC_FROM_BASE
from src.features import feature_vector, normalize
from src.hand_detector import HandDetector, draw_hand
from src.ui import put_text


class Smoother:
    """Усереднення ймовірностей за останні N кадрів — прибирає мерехтіння."""

    def __init__(self, n):
        self.buf = deque(maxlen=n)

    def update(self, proba):
        self.buf.append(proba)
        return np.mean(self.buf, axis=0)

    def reset(self):
        self.buf.clear()


class Typer:
    """Додає літеру в текст, якщо вона стабільна hold_frames кадрів."""

    def __init__(self, hold_frames):
        self.hold = hold_frames
        self.text = ""
        self.cand, self.count, self.locked = None, 0, None

    def update(self, letter):
        if letter is None:
            self.cand, self.count, self.locked = None, 0, None
            return
        if letter == self.cand:
            self.count += 1
        else:
            self.cand, self.count = letter, 1
        if self.count >= self.hold and letter != self.locked:
            self.text += letter
            self.locked = letter  # повтор лише після зміни літери / прибирання руки

    @property
    def progress(self):
        return min(self.count / self.hold, 1.0) if self.cand != self.locked else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--hold", type=int, default=15)
    ap.add_argument("--dynamic", action="store_true")
    ap.add_argument("--motion-thr", type=float, default=0.25,
                    help="поріг руху зап'ястя (у довжинах долоні) для динамічних літер")
    args = ap.parse_args()

    bundle = joblib.load(CLASSIFIER_PATH)
    model, classes = bundle["model"], np.array(bundle["classes"])
    print(f"Класифікатор: {bundle['name']}, класів: {len(classes)}")

    smoother, typer = Smoother(args.smooth), Typer(args.hold)
    wrist_hist = deque(maxlen=15)  # (x, y, palm_size) для оцінки руху
    cap = cv2.VideoCapture(args.camera)
    fps, t_prev = 0.0, time.perf_counter()

    with HandDetector("video") as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = det.detect(frame)

            letter, conf, top3 = None, 0.0, []
            if hands:
                pts, handed, _ = hands[0]
                draw_hand(frame, pts)
                feats = feature_vector(normalize(pts, handed))[None]
                proba = smoother.update(model.predict_proba(feats)[0])
                order = np.argsort(proba)[::-1][:3]
                top3 = [(classes[i], proba[i]) for i in order]
                conf = float(proba[order[0]])
                if conf >= args.threshold:
                    letter = str(classes[order[0]])

                palm = np.linalg.norm(pts[9, :2] - pts[0, :2]) + 1e-6
                wrist_hist.append((pts[0, 0], pts[0, 1], palm))
                if args.dynamic and letter in DYNAMIC_FROM_BASE and len(wrist_hist) >= 8:
                    h = np.array(wrist_hist)
                    path = np.linalg.norm(np.diff(h[:, :2], axis=0), axis=1).sum()
                    if path / h[:, 2].mean() > args.motion_thr:
                        letter = DYNAMIC_FROM_BASE[letter]
            else:
                smoother.reset()
                wrist_hist.clear()
            typer.update(letter)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
            if typer.progress > 0:
                cv2.rectangle(frame, (20, 135), (20 + int(120 * typer.progress), 145),
                              (0, 255, 0), -1)
            items = [
                (letter or "—", (20, 10), 110, (0, 255, 0) if letter else (150, 150, 150)),
                (f"{conf:.2f}", (150, 60), 28, (255, 255, 255)),
                (f"FPS {fps:.0f}", (w - 130, 10), 24, (255, 255, 0)),
                (typer.text[-40:] + "▌", (20, h - 60), 40, (255, 255, 255)),
            ]
            for k, (c, p) in enumerate(top3):
                items.append((f"{c} {p:.2f}", (w - 130, 50 + k * 30), 24, (220, 220, 220)))
            put_text(frame, items)
            cv2.imshow("Dactyl UA", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                typer.text += " "
            elif key == 8:
                typer.text = typer.text[:-1]
            elif key == ord("c"):
                typer.text = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
