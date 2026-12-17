"""ComfyUI node: an image stored inside the workflow itself, as base64 text.

For a fixed graphic (a logo, an overlay, a watermark) that every run needs: the image travels with the workflow file,
so nothing has to be uploaded to the server and the workflow runs anywhere. Outputs match Load Image (the image, and
a mask that is 1 where the image is transparent), so it can replace a Load Image node as is.
"""
import base64
import binascii
import io

import numpy as np
import torch
from PIL import Image, ImageOps


def decode(data):
    text = "".join((data or "").split())
    if text.startswith("data:"):
        text = text.split(",", 1)[-1]
    if not text:
        raise ValueError("Image From Embedded Data: no image data. Paste the image as base64 text (PNG, JPEG or WebP).")
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"Image From Embedded Data: the text is not valid base64 ({e}).")
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:
        raise ValueError(f"Image From Embedded Data: the data is not a readable image ({e}).")
    return ImageOps.exif_transpose(im)


class StoryboardEmbeddedImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "data": ("STRING", {"multiline": True, "default": "",
                                    "tooltip": "The image as base64 text (PNG, JPEG or WebP); a 'data:image/...;"
                                               "base64,' prefix is fine. Keep it small: it is saved in the workflow."}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    OUTPUT_TOOLTIPS = ("The image (RGB).",
                       "1 where the image is transparent, 0 where it is opaque, as Load Image gives it.")
    FUNCTION = "run"
    CATEGORY = "storyboard"
    DESCRIPTION = ("An image stored inside the workflow as base64 text, for a fixed graphic such as a logo: nothing to "
                   "upload, so the workflow runs on any server. Same outputs as Load Image.")

    def run(self, data):
        im = decode(data)
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        image = torch.from_numpy(rgba[..., :3].copy())[None]
        if "A" in im.getbands() or im.mode == "P" and "transparency" in im.info:
            mask = 1.0 - torch.from_numpy(rgba[..., 3].copy())
        else:
            mask = torch.zeros(rgba.shape[:2], dtype=torch.float32)
        return (image, mask[None])


NODE_CLASS_MAPPINGS = {"StoryboardEmbeddedImage": StoryboardEmbeddedImage}
NODE_DISPLAY_NAME_MAPPINGS = {"StoryboardEmbeddedImage": "Image From Embedded Data"}
