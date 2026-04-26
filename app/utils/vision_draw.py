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
    x, y = position
    pad_x, pad_y = padding
    text_bbox = font.getbbox(text)
    text_width = max(1, text_bbox[2] - text_bbox[0])
    text_height = max(1, text_bbox[3] - text_bbox[1])
    frame_height, frame_width = frame.shape[:2]
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(frame_width, x + text_width + pad_x)
    bottom = min(frame_height, y + text_height + pad_y)
    if right <= left or bottom <= top:
        return frame

    roi = frame[top:bottom, left:right]
    rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_roi)
    draw = ImageDraw.Draw(pil_image)
    local_x = x - left
    local_y = y - top

    if background_color is not None:
        bg_rgb = (background_color[2], background_color[1], background_color[0])
        bg_rect = (
            local_x - pad_x,
            local_y - pad_y,
            local_x + text_width + pad_x,
            local_y + text_height + pad_y,
        )
        draw.rounded_rectangle(bg_rect, radius=6, fill=bg_rgb)

    text_rgb = (color[2], color[1], color[0])
    draw.text((local_x, local_y), text, font=font, fill=text_rgb)
    frame[top:bottom, left:right] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    return frame
