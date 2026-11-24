"""VALIDATION_SIM: Video overlay helper for FlashSAC playback."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _velocity_font():
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSansMono.ttf", 18)
    except OSError:
        return ImageFont.load_default()


def draw_velocity_overlay(frame, sample):
    """Add readable vx/vy telemetry without modifying the renderer's frame."""
    import numpy as np
    from PIL import Image, ImageDraw

    picture = Image.fromarray(frame)
    draw = ImageDraw.Draw(picture, "RGBA")
    draw.rounded_rectangle((10, 10, 330, 112), radius=8, fill=(10, 15, 25, 220))
    font = _velocity_font()
    draw.text((20, 16), "BODY FRAME | m/s", font=font, fill=(255, 255, 255, 255))
    draw.text((20, 39), "          vx       vy", font=font, fill=(190, 200, 215, 255))
    for label, values, y, color in (
        ("CMD", sample["command"], 61, (255, 210, 90, 255)),
        ("ACT", sample["actual"], 83, (100, 230, 255, 255)),
    ):
        draw.text((20, y), f"{label}  {values[0]:+8.3f} {values[1]:+8.3f}", font=font, fill=color)
    return np.asarray(picture)
