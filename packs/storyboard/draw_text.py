"""ComfyUI node: draw a line (or lines) of text on images in a chosen font file and weight.

Works like the core Draw Text Overlay (same size, colour, position and alignment inputs), but the font is picked from
this pack's fonts folder, so a design's own typeface can be used. Variable fonts take the weight input.
"""
import os

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFont

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
DEFAULT_FONT = "Outfit[wght].ttf"


def font_files():
    names = sorted(f for f in os.listdir(FONT_DIR) if f.lower().endswith((".ttf", ".otf"))) if os.path.isdir(FONT_DIR) else []
    return names or [DEFAULT_FONT]


def load_font(name, size, weight):
    font = ImageFont.truetype(os.path.join(FONT_DIR, name), size)
    try:  # variable font: set the weight axis; static fonts have no axes and keep their own weight
        axes = font.get_variation_axes()
        values = []
        for ax in axes:
            tag = ax.get("name", b"")
            tag = tag.decode() if isinstance(tag, bytes) else str(tag)
            if tag.lower() in ("weight", "wght"):
                values.append(max(ax["minimum"], min(ax["maximum"], weight)))
            else:
                values.append(ax.get("default", ax["minimum"]))
        font.set_variation_by_axes(values)
    except (OSError, AttributeError):
        pass
    return font


def wrap(text, font, max_width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            trial = (line + " " + word).strip()
            if line and font.getlength(trial) > max_width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def render(width, height, text, name, weight, size_pct, position, align, spacing=1.2):
    """Transparent RGBA layer with the text; size_pct is the font size as a share of the image height."""
    margin = int(round(0.01 * min(width, height)))
    layer = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(layer)
    size = max(1, int(round(size_pct / 100.0 * height)))
    while True:
        font = load_font(name, size, weight)
        lines = wrap(text, font, max(1, width - 2 * margin))
        gap = int(round(size * spacing))
        asc, desc = font.getmetrics()
        block_h = asc + desc + gap * (len(lines) - 1)
        if block_h <= height - 2 * margin or size <= 6:
            break
        size = max(6, int(size * 0.9))
    top = {"top": margin, "center": (height - block_h) / 2.0, "bottom": height - margin - block_h}[position]
    x, anchor = {"left": (margin, "la"), "center": (width / 2.0, "ma"), "right": (width - margin, "ra")}[align]
    for i, line in enumerate(lines):
        draw.text((x, top + i * gap), line, font=font, fill=255, anchor=anchor)
    return np.asarray(layer, dtype=np.float32) / 255.0


class StoryboardDrawText:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "text": ("STRING", {"multiline": True, "default": ""}),
                "font": (font_files(), {"default": DEFAULT_FONT,
                                        "tooltip": "A font file from this pack's fonts folder."}),
                "weight": ("INT", {"default": 500, "min": 100, "max": 900, "step": 100,
                                   "tooltip": "Weight for variable fonts (400 regular, 500 medium, 700 bold); "
                                              "a fixed-weight font keeps its own."}),
                "font_size": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 50.0, "step": 0.1,
                                        "tooltip": "Font size as a percentage of the image height."}),
                "color": ("STRING", {"default": "#ffffff", "tooltip": "Text colour, e.g. #ffffff."}),
                "position": (["top", "center", "bottom"], {"default": "top"}),
                "align": (["left", "center", "right"], {"default": "center"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "storyboard"
    DESCRIPTION = ("Draws text on images in a chosen font file and weight, wrapped to the width, with the same size, "
                   "position and alignment rules as Draw Text Overlay. Empty text returns the images unchanged.")

    def run(self, images, text, font, weight, font_size, color, position, align):
        if not text.strip():
            return (images,)
        b, h, w, c = images.shape
        alpha = torch.from_numpy(render(w, h, text, font, weight, font_size, position, align))
        alpha = alpha.to(images.device, images.dtype)[None, :, :, None]
        rgb = torch.tensor([v / 255.0 for v in ImageColor.getrgb(color)[:3]], device=images.device,
                           dtype=images.dtype)
        out = images[..., :3] * (1.0 - alpha) + rgb * alpha
        if c == 4:
            out = torch.cat((out, torch.maximum(images[..., 3:], alpha)), dim=-1)
        return (out,)


NODE_CLASS_MAPPINGS = {"StoryboardDrawText": StoryboardDrawText}
NODE_DISPLAY_NAME_MAPPINGS = {"StoryboardDrawText": "Draw Text (Font)"}
