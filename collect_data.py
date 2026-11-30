"""Збір датасету з вебкамери.

    python collect_data.py --signer ivan

Керування:
  ПРОБІЛ  почати / зупинити запис поточної літери
  D / A   наступна / попередня літера
  Q, Esc  вийти
Запис автоматично зупиняється після --per-letter зразків.
Під час запису трохи рухайте кистю (поворот, відстань до камери) —
так датасет буде різноманітнішим.
"""
import argparse

import cv2

from src.config import DATA_DIR, STATIC_LETTERS
from src.dataset import append_rows, count_by_label
from src.features import normalize
from src.hand_detector import HandDetector, draw_hand
from src.ui import put_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="ім'я/ID людини, що показує")
    ap.add_argument("--per-letter", type=int, default=150)
    ap.add_argument("--every", type=int, default=2, help="брати кожен N-й кадр")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--letters", default="".join(STATIC_LETTERS))
    args = ap.parse_args()

    letters = list(args.letters)
    out = DATA_DIR / f"{args.signer}.csv"
    counts = count_by_label(out)
    idx = next((i for i, l in enumerate(letters) if counts.get(l, 0) < args.per_letter), 0)

    cap = cv2.VideoCapture(args.camera)
    recording, frame_no, session = False, 0, 0
    with HandDetector("video") as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # дзеркало, як у селфі
            hands = det.detect(frame)
            letter = letters[idx]
            frame_no += 1

            if hands:
                pts, handed, _ = hands[0]
                draw_hand(frame, pts)
                if recording and frame_no % args.every == 0:
                    append_rows(out, [(letter, args.signer, normalize(pts, handed))])
                    counts[letter] = counts.get(letter, 0) + 1
                    session += 1
                    if session >= args.per_letter:
                        recording = False
                        idx = min(idx + 1, len(letters) - 1)

            n = counts.get(letter, 0)
            color = (0, 0, 255) if recording else (255, 255, 255)
            status = "ЗАПИС" if recording else "пробіл — запис"
            put_text(frame, [
                (letter, (20, 10), 110, color),
                (f"{n}/{args.per_letter}  {status}", (20, 140), 28, color),
                ("D/A — наступна/попередня, Q — вихід", (20, frame.shape[0] - 40), 22,
                 (200, 200, 200)),
                ("" if hands else "кисть не знайдено", (20, 180), 26, (0, 165, 255)),
            ])
            cv2.imshow("collect", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                recording, session = not recording, 0
            elif key == ord("d"):
                idx, recording = min(idx + 1, len(letters) - 1), False
            elif key == ord("a"):
                idx, recording = max(idx - 1, 0), False

    cap.release()
    cv2.destroyAllWindows()
    print(f"Збережено в {out}")
    for l in letters:
        print(f"  {l}: {counts.get(l, 0)}")


if __name__ == "__main__":
    main()
