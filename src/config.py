"""Спільні налаштування проєкту."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
# Сюди кладемо розпакований датасет Zenodo (у git не потрапляє, див. .gitignore)
DATASET_DIR = ROOT / "datasets" / "frame data"
ZENODO_CSV_DIR = DATA_DIR / "zenodo"

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
CLASSIFIER_PATH = MODELS_DIR / "classifier.joblib"

# Повна українська абетка (33 літери)
ALPHABET = list("АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ")

# Літери, що в дактилі показуються з РУХОМ кисті. Статичний класифікатор
# вчиться лише на базовій формі, а динамічну літеру розпізнаємо за рухом
# (див. realtime.py --dynamic). Перевірте список за вашим довідником дактилю
# і за потреби відредагуйте.
DYNAMIC_FROM_BASE = {
    "Г": "Ґ",
    "І": "Ї",
    "И": "Й",
    "Ш": "Щ",
}
DYNAMIC_LETTERS = set(DYNAMIC_FROM_BASE.values())

# Літери, які збираємо і на яких вчимо класифікатор
STATIC_LETTERS = [ch for ch in ALPHABET if ch not in DYNAMIC_LETTERS]

NUM_LANDMARKS = 21


def alphabet_key(letter: str) -> int:
    """Для сортування літер в абетковому порядку (sorted() ставить Є, І перед А)."""
    return ALPHABET.index(letter) if letter in ALPHABET else len(ALPHABET)
