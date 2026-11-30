"""Веб-інтерфейс для тестування моделі.

    python web_app.py
    → відкрийте у браузері http://127.0.0.1:5000

Як працює:
  * браузер бере кадр з вебкамери (або завантажене фото) і сам запускає
    MediaPipe HandLandmarker (JS-версія тієї самої моделі) → 21 точка;
  * точки надсилаються сюди, на /api/predict;
  * сервер робить ту саму нормалізацію й ознаки, що й під час навчання,
    і повертає ймовірності літер від нашого класифікатора.
"""
import json
import mimetypes

from flask import Flask, abort, jsonify, request, send_from_directory

from src.config import CLASSIFIER_PATH, HAND_MODEL_PATH, REPORTS_DIR, ROOT, alphabet_key
from src.predictor import LetterPredictor

WEB_DIR = ROOT / "web"
# На Windows реєстр інколи віддає для .js/.mjs неправильний тип — браузер тоді не запускає модуль
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
app = Flask(__name__, static_folder=None)
_predictor = None
_model_error = None


def predictor():
    """Завантажує модель один раз. Якщо файл навчено іншою версією scikit-learn,
    не падаємо, а показуємо зрозуміле повідомлення в інтерфейсі."""
    global _predictor, _model_error
    if _predictor is None and _model_error is None and CLASSIFIER_PATH.exists():
        try:
            _predictor = LetterPredictor()
        except Exception as e:
            _model_error = (f"Не вдалося відкрити модель ({type(e).__name__}). Найчастіше її "
                            f"навчено на іншій версії бібліотек — запустіть 3_train.bat")
            print("⚠", _model_error, "\n ", e)
    return _predictor


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(WEB_DIR, name)


@app.get("/model/hand_landmarker.task")
def hand_model():
    if not HAND_MODEL_PATH.exists():
        abort(404, "Запустіть python download_model.py")
    return send_from_directory(HAND_MODEL_PATH.parent, HAND_MODEL_PATH.name)


@app.get("/reports/<path:name>")
def reports(name):
    return send_from_directory(REPORTS_DIR, name)


@app.get("/api/info")
def info():
    p = predictor()
    results = None
    rpath = REPORTS_DIR / "results.json"
    if rpath.exists():
        results = json.loads(rpath.read_text(encoding="utf-8"))
    return jsonify({
        "model": p.name if p else None,
        "model_error": _model_error,
        "classes": sorted(p.classes, key=alphabet_key) if p else [],
        "results": results,
        "has_confusion": (REPORTS_DIR / "confusion_matrix.png").exists(),
        "has_comparison": (REPORTS_DIR / "model_comparison.png").exists(),
        "hand_model": HAND_MODEL_PATH.exists(),
        "has_motion": bool(p and p.has_motion),
    })


@app.post("/api/predict")
def predict():
    p = predictor()
    if p is None:
        return jsonify({"error": _model_error or "Модель не навчена. Запустіть 3_train.bat"}), 503
    data = request.get_json(force=True)
    pts = data.get("landmarks")
    if not pts or len(pts) != 21:
        return jsonify({"error": "Потрібно 21 точку"}), 400
    history = None
    if data.get("history"):
        history = [(float(h["t"]), h["landmarks"], h.get("handedness", "Right"))
                   for h in data["history"] if len(h.get("landmarks", [])) == 21]
    proba = p.proba(pts, data.get("handedness", "Right"), history)
    return jsonify({"classes": list(p.classes), "proba": [round(float(v), 5) for v in proba]})


@app.post("/api/reload")
def reload_model():
    global _predictor, _model_error
    _predictor, _model_error = None, None
    p = predictor()
    return jsonify({"model": p.name if p else None})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    if not HAND_MODEL_PATH.exists():
        print("⚠ Немає моделі MediaPipe. Запустіть: python download_model.py")
    if not CLASSIFIER_PATH.exists():
        print("⚠ Немає навченого класифікатора. Запустіть train.py (див. README).")
    print(f"Відкрийте у браузері: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
