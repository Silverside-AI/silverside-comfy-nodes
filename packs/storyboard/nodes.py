"""ComfyUI node: the storyboard sheets. Everything before it (the prompt, the video, the cut detection, the stills,
the end card) is done with existing nodes."""
import json

import numpy as np
import torch
from PIL import Image

from . import storyboard_core as core

CATEGORY = "storyboard"


def _to_pil(t):
    return Image.fromarray((t.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def _to_tensor(images):
    return torch.from_numpy(np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in images]))


class StoryboardSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "stills": ("IMAGE", {"tooltip": "One still per shot, in order."}),
                "script": ("STRING", {"forceInput": True, "tooltip": "The script, as written. Blank lines "
                                                                     "separate paragraphs."}),
                "notes": ("STRING", {"forceInput": True,
                                     "tooltip": "The language model's sheet notes, one line each: 'Title: ...', "
                                                "'<shot numbers> | <a paragraph's opening words>', "
                                                "'hide | <opening words>' for a paragraph not seen on screen."}),
                "theme": (["dark", "light"], {"default": "dark"}),
                "width": ("INT", {"default": 3840, "min": 1280, "max": 7680, "step": 16,
                                  "tooltip": "Sheet width in px; the height is 9/16 of it."}),
            },
            "optional": {
                "end_cards": ("IMAGE", {"tooltip": "End-card frames, placed after the shots. The script's "
                                                   "on-screen lines (SUPER: ...) are numbered with them, in order."}),
                "video_prompt": ("STRING", {"forceInput": True,
                                            "tooltip": "The video prompt: its '[a-bs]' shot times match detected "
                                                       "shots to planned ones when their counts differ."}),
                "cut_list": ("STRING", {"forceInput": True, "tooltip": "Split Video by Scene's cut list."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("sheet", "sheet_with_script")
    OUTPUT_TOOLTIPS = ("16:9 sheet: title and every shot, numbered, filling the frame.",
                       "16:9 sheet: the shots on the left half, the script on the right with each paragraph's "
                       "shot numbers.")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Lays the stills out as a numbered storyboard under the script's title, as two 16:9 sheets: "
                   "shots only, and shots beside the script.")

    def run(self, stills, script, notes, theme, width, end_cards=None, video_prompt="", cut_list=""):
        sb = core.read_notes(script, notes, video_prompt)
        shots = [_to_pil(stills[i]) for i in range(stills.shape[0])]
        cards = [_to_pil(end_cards[i]) for i in range(end_cards.shape[0])] if end_cards is not None else []
        try:
            cl = json.loads(cut_list) if cut_list else None
        except json.JSONDecodeError:
            cl = None
        tiles = shots + [c.resize(shots[0].size, Image.LANCZOS) if c.size != shots[0].size else c for c in cards]
        paras = core.tile_paragraphs(sb, len(shots), cl, len(cards))
        print(f"[Storyboard Sheet] {len(shots)} shots + {len(cards)} end cards, {len(sb['shots'])} planned, "
              f"title {sb['title']!r}")
        full = core.compose(tiles, sb, paras, "full", theme, width)
        with_script = core.compose(tiles, sb, paras, "script", theme, width)
        return (_to_tensor([full]), _to_tensor([with_script]))


NODE_CLASS_MAPPINGS = {"StoryboardSheet": StoryboardSheet}
NODE_DISPLAY_NAME_MAPPINGS = {"StoryboardSheet": "Storyboard Sheet"}
