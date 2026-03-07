from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
]


def _find_font_path() -> str | None:
    for path in FONT_CANDIDATES:
        if path.exists():
            return str(path)
    return None


@lru_cache(maxsize=16)
def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_font_path()
    if font_path is not None:
        return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def draw_text(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
    font_size: int = 22,
    background_color: tuple[int, int, int] | None = None,
    padding: tuple[int, int] = (6, 4),
) -> np.ndarray:
    if not text:
        return frame

    font = _get_font(font_size)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(pil_image)

    x, y = position
    text_bbox = draw.textbbox((x, y), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    pad_x, pad_y = padding

    if background_color is not None:
        bg_rgb = (background_color[2], background_color[1], background_color[0])
        bg_rect = (
            x - pad_x,
            y - pad_y,
            x + text_width + pad_x,
            y + text_height + pad_y,
        )
        draw.rounded_rectangle(bg_rect, radius=6, fill=bg_rgb)

    text_rgb = (color[2], color[1], color[0])
    draw.text((x, y), text, font=font, fill=text_rgb)

    frame[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return frame

