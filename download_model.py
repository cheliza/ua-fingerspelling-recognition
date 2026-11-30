"""Завантажує модель MediaPipe HandLandmarker (~7.5 МБ) у models/."""
import urllib.request

from src.config import HAND_MODEL_PATH, HAND_MODEL_URL

if __name__ == "__main__":
    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if HAND_MODEL_PATH.exists():
        print(f"Вже є: {HAND_MODEL_PATH}")
    else:
        print(f"Завантаження {HAND_MODEL_URL} ...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print(f"Готово: {HAND_MODEL_PATH} ({HAND_MODEL_PATH.stat().st_size // 1024} КБ)")
