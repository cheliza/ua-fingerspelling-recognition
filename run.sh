#!/usr/bin/env bash
# macOS / Linux:  ./run.sh setup | data [шлях] | train | web
set -e
cd "$(dirname "$0")"
case "$1" in
  setup) python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python download_model.py ;;
  data)  . .venv/bin/activate && shift && python extract_frame_dataset.py "$@" ;;
  train) . .venv/bin/activate && shift && python train.py "$@" ;;
  web)   . .venv/bin/activate && python web_app.py ;;
  *) echo "Використання: ./run.sh setup | data [шлях] | train | web" ;;
esac
