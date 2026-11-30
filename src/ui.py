"""Виведення кирилиці на кадр (cv2.putText кирилицю не підтримує)."""
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]


@lru_cache(maxsize=16)
def get_font(size: int):
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        import matplotlib
        path = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf")
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def put_text(frame_bgr, items):
    """items: список (text, (x, y), size, (B, G, R)). Малює все за один прохід."""
    img = Image.fromarray(frame_bgr[:, :, ::-1])
    draw = ImageDraw.Draw(img)
    for text, xy, size, bgr in items:
        draw.text(xy, text, font=get_font(size), fill=(bgr[2], bgr[1], bgr[0]))
    frame_bgr[:] = np.asarray(img)[:, :, ::-1]
    return frame_bgr
