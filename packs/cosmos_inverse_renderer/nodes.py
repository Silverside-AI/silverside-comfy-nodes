"""Cosmos DiffusionRenderer inverse pass (video -> base colour, metallic, roughness, normal, depth).

Runs NVIDIA's Diffusion_Renderer_Inverse_Cosmos_7B on ComfyUI's own Cosmos-1 GeneralDIT
(comfy.ldm.cosmos.model), with the renderer's two differences added: the RGB latent is
concatenated to the noisy latent (in_channels 32) and a learned 16-entry context embedding
replaces the T5 text embedding (one entry per G-buffer). Sampling is the EDM Euler schedule
the reference code uses (diffusers EDMEulerScheduler: Karras sigmas 80 -> 0.02, rho 7,
epsilon prediction, sigma_data 0.5, no CFG).

Built on NVIDIA Cosmos. Weights: NVIDIA Open Model License. Reference code: Apache-2.0
(nv-tlabs/cosmos-transfer1-diffusion-renderer).
"""
import logging
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.ops
import comfy.utils
import folder_paths
from comfy.ldm.cosmos.model import GeneralDIT

log = logging.getLogger("CosmosInverseRenderer")

PASSES = {"basecolor": 0, "metallic": 1, "roughness": 2, "normal": 3, "depth": 4}
TRAIN_W, TRAIN_H, CHUNK = 1280, 704, 57
SIGMA_DATA = 0.5

DIT_CFG = dict(
    max_img_h=240, max_img_w=240, max_frames=128, in_channels=32, out_channels=16,
    patch_spatial=2, patch_temporal=1, model_channels=4096, block_config="FA-CA-MLP",
    num_blocks=28, num_heads=32, concat_padding_mask=True, pos_emb_cls="rope3d",
    pos_emb_learnable=False, pos_emb_interpolation="crop", block_x_format="THWBD",
    affline_emb_norm=True, use_adaln_lora=True, adaln_lora_dim=256,
    rope_h_extrapolation_ratio=1.0, rope_w_extrapolation_ratio=1.0, rope_t_extrapolation_ratio=1.0,
    extra_per_block_abs_pos_emb=False,  # added below as fixed sin-cos (the renderer's type)
)


def _sincos_1d(dim, pos):
    omega = np.arange(dim // 2, dtype=np.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class SinCosPosEmbAxis(torch.nn.Module):
    """Fixed per-block absolute position embedding (cosmos_predict1 training/module/position_embedding.py)."""

    def __init__(self, model_channels, len_h, len_w, len_t):
        super().__init__()
        dim_h = model_channels // 6 * 2
        dim_t = model_channels - 2 * dim_h
        self.register_buffer("pos_emb_h", torch.from_numpy(_sincos_1d(dim_h, np.arange(len_h, dtype=np.float64))).float(), persistent=False)
        self.register_buffer("pos_emb_w", torch.from_numpy(_sincos_1d(dim_h, np.arange(len_w, dtype=np.float64))).float(), persistent=False)
        self.register_buffer("pos_emb_t", torch.from_numpy(_sincos_1d(dim_t, np.arange(len_t, dtype=np.float64))).float(), persistent=False)

    def forward(self, x_B_T_H_W_C, fps=None, device=None, dtype=None):
        B, T, H, W, _ = x_B_T_H_W_C.shape
        dev = device or x_B_T_H_W_C.device
        t = self.pos_emb_t[:T].to(dev)[None, :, None, None, :].expand(B, T, H, W, -1)
        h = self.pos_emb_h[:H].to(dev)[None, None, :, None, :].expand(B, T, H, W, -1)
        w = self.pos_emb_w[:W].to(dev)[None, None, None, :, :].expand(B, T, H, W, -1)
        return torch.cat([t, h, w], dim=-1).to(dtype or x_B_T_H_W_C.dtype)


class _DR:
    def __init__(self, net, ctx):
        self.net, self.ctx = net, ctx


def _load_dit(path):
    dev = mm.get_torch_device()
    sd = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    ctx = sd.pop("context_embedding.weight").to(torch.float32)
    sd.pop("pos_embedder.seq", None)
    net = GeneralDIT(**DIT_CFG, device=dev, dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init)
    net.extra_per_block_abs_pos_emb = True
    net.extra_pos_embedder = SinCosPosEmbAxis(4096, 240 // 2, 240 // 2, 128).to(dev)
    # ComfyUI's ops may adopt state-dict tensors as-is (lazy init), so hand them over already on the GPU in bf16
    sd = {k: v.to(device=dev, dtype=torch.bfloat16) for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if not k.startswith("extra_pos_embedder")]
    if missing or unexpected:
        raise RuntimeError(f"Diffusion Renderer weights don't match: missing {missing[:8]} unexpected {unexpected[:8]}")
    del sd
    net.to(device=dev, dtype=torch.bfloat16)
    net.extra_pos_embedder.to(dev)
    log.info("Cosmos DR loaded: params on %s", {str(p.device) + "/" + str(p.dtype) for p in net.parameters()})
    net.eval().requires_grad_(False)
    return _DR(net, ctx)


def _karras(n, smin=0.02, smax=80.0, rho=7.0):
    ramp = torch.linspace(0, 1, n, dtype=torch.float64)
    s = (smax ** (1 / rho) + ramp * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)])


def _resize(frames, w, h):  # frames [T,H,W,C] 0..1
    x = frames.movedim(-1, 1)
    x = F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    return x.movedim(1, -1).clamp(0, 1)


class CosmosDRLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("COSMOS_DR",)
    FUNCTION = "load"
    CATEGORY = "CosmosInverseRenderer"

    def load(self, model_name):
        return (_load_dit(folder_paths.get_full_path_or_raise("diffusion_models", model_name)),)


class CosmosDRInverse:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("COSMOS_DR",),
            "vae": ("VAE", {"tooltip": "cosmos_cv8x8x8_1.0.safetensors"}),
            "images": ("IMAGE",),
            "basecolor": ("BOOLEAN", {"default": True}),
            "metallic": ("BOOLEAN", {"default": False}),
            "roughness": ("BOOLEAN", {"default": True}),
            "normal": ("BOOLEAN", {"default": True}),
            "depth": ("BOOLEAN", {"default": False}),
            "steps": ("INT", {"default": 15, "min": 1, "max": 100}),
            "seed": ("INT", {"default": 1000, "min": 0, "max": 0xffffffffffffffff}),
            "overlap_frames": ("INT", {"default": 24, "min": 0, "max": 48, "tooltip": "Frames shared by neighbouring 57-frame chunks, cross-faded."}),
            "fit": (["stretch", "crop"], {"default": "stretch", "tooltip": "How the frame is brought to the model's 1280x704: stretch keeps the whole frame."}),
            "normalize_normal": ("BOOLEAN", {"default": True}),
        }}


    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("basecolor", "metallic", "roughness", "normal", "depth")
    FUNCTION = "run"
    CATEGORY = "CosmosInverseRenderer"

    def run(self, model, vae, images, basecolor, metallic, roughness, normal, depth, steps, seed, overlap_frames, fit, normalize_normal):
        want = {"basecolor": basecolor, "metallic": metallic, "roughness": roughness, "normal": normal, "depth": depth}
        todo = [p for p, on in want.items() if on]
        N, H0, W0, _ = images.shape
        dev = mm.get_torch_device()
        t0 = time.time()

        # bring frames to the training size
        if fit == "crop":
            s = max(TRAIN_W / W0, TRAIN_H / H0)
            rw, rh = math.ceil(W0 * s), math.ceil(H0 * s)
            src = _resize(images, rw, rh)
            ox, oy = (rw - TRAIN_W) // 2, (rh - TRAIN_H) // 2
            src = src[:, oy:oy + TRAIN_H, ox:ox + TRAIN_W]
        else:
            src = _resize(images, TRAIN_W, TRAIN_H)

        L = 1 if N == 1 else CHUNK  # a still runs as one frame (the model's image mode), not a padded clip
        stride = max(1, L - overlap_frames)
        starts = [0]
        while starts[-1] + L < N:
            starts.append(starts[-1] + stride)

        sig = _karras(steps)
        pbar = comfy.utils.ProgressBar(len(starts) * len(todo) * steps)
        acc = {p: torch.zeros((N, TRAIN_H, TRAIN_W, 3), dtype=torch.float32) for p in todo}
        wsum = torch.zeros((N, 1, 1, 1), dtype=torch.float32)
        net = model.net
        fps = torch.tensor([24.0], device=dev)

        for ci, st in enumerate(starts):
            idx = [min(i, N - 1) for i in range(st, st + L)]
            real = min(L, N - st)
            chunk = src[idx]
            cond = vae.encode(chunk[..., :3]).to(dev, torch.bfloat16)  # [1,16,8,88,160], *sigma_data inside
            # cross-fade weights over the real frames of this chunk
            w = torch.ones(real)
            ss = lambda t: t * t * (3 - 2 * t)  # smoothstep cross-fade
            if ci > 0 and overlap_frames > 0:
                k = min(overlap_frames, real)
                w[:k] = ss(torch.linspace(0, 1, k + 2)[1:-1])
            if st + L < N and overlap_frames > 0:
                k = min(overlap_frames, real)
                w[real - k:] = torch.minimum(w[real - k:], ss(torch.linspace(1, 0, k + 2)[1:-1]))
            mm.unload_all_models()
            for p in todo:
                g = torch.Generator(device="cpu").manual_seed(seed)
                x = torch.randn(tuple(cond.shape), generator=g, dtype=torch.float32).to(dev) * math.sqrt(80.0 ** 2 + 1)
                ctx = model.ctx[PASSES[p]].view(1, 1, -1).to(dev, torch.bfloat16)
                with torch.inference_mode():
                    for i in range(steps):
                        s, s_next = float(sig[i]), float(sig[i + 1])
                        c_in = 1.0 / math.sqrt(s * s + SIGMA_DATA ** 2)
                        t = torch.tensor([0.25 * math.log(s)], device=dev).to(torch.bfloat16)
                        inp = torch.cat([(x * c_in).to(torch.bfloat16), cond], dim=1)
                        out = net(inp, t, ctx, fps=fps).float()
                        c_skip = SIGMA_DATA ** 2 / (s * s + SIGMA_DATA ** 2)
                        c_out = s * SIGMA_DATA / math.sqrt(s * s + SIGMA_DATA ** 2)
                        den = c_skip * x + c_out * out
                        x = x + (x - den) / s * (s_next - s)
                        pbar.update(1)
                lat = x.to(torch.bfloat16)
                dec = vae.decode(lat)  # [1,T,H,W,3] or [T,H,W,3], 0..1
                dec = dec.reshape(-1, dec.shape[-3], dec.shape[-2], dec.shape[-1])[:L].float().cpu()
                if p == "normal" and normalize_normal:
                    v = dec * 2 - 1
                    n = v.norm(dim=-1, keepdim=True)
                    blend = ((n - 0.2) / 0.2).clamp(0, 1)
                    v = v / n.clamp(min=1e-12) * blend + v * (1 - blend)
                    dec = ((v + 1) / 2).clamp(0, 1)
                acc[p][st:st + real] += dec[:real] * w.view(-1, 1, 1, 1)
            wsum[st:st + real] += w.view(-1, 1, 1, 1)

        outs = []
        for p in PASSES:
            if p not in acc:
                outs.append(torch.zeros((1, H0, W0, 3)))
                continue
            v = acc[p] / wsum.clamp(min=1e-6)
            if fit == "crop":
                full = torch.zeros((N, rh, rw, 3))
                full[:, oy:oy + TRAIN_H, ox:ox + TRAIN_W] = v
                outs.append(_resize(full, W0, H0))
            else:
                outs.append(_resize(v, W0, H0))
        log.info("Cosmos DR: %d frames, %d chunks, passes %s, %.1f s", N, len(starts), todo, time.time() - t0)
        return tuple(outs)


class GuidedTemporalSmooth:
    """Steadies a per-frame pass (normals, materials) by carrying the previous output wherever
    the GUIDE (the source video) did not change. Moving areas pass through untouched, so no ghosting
    on motion; flicker in still areas drops sharply."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "guide": ("IMAGE", {"tooltip": "The source frames the pass was made from."}),
            "strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 0.98, "step": 0.01, "tooltip": "How much of the previous frame is kept where the source is still."}),
            "threshold": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 64.0, "step": 0.5, "tooltip": "Source change (0-255 scale) above which a pixel counts as moving."}),
            "block": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Size of the blocks the change is averaged over."}),
            "spread": ("INT", {"default": 0, "min": 0, "max": 8, "tooltip": "Blocks around any movement that also count as moving (stops trails at motion edges)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "CosmosInverseRenderer"

    def run(self, images, guide, strength, threshold, block, spread=0):
        n = min(images.shape[0], guide.shape[0])
        if n < 2:
            return (images,)
        dev = mm.get_torch_device()
        H, W = images.shape[1:3]
        out = torch.empty_like(images)
        prev_out = images[0].to(dev).float()
        out[0] = images[0]
        prev_g = None
        thr = threshold / 255.0
        for i in range(n):
            g = guide[i].to(dev).float()
            if g.shape[:2] != (H, W):
                g = F.interpolate(g.permute(2, 0, 1)[None], size=(H, W), mode="area")[0].permute(1, 2, 0)
            if i > 0:
                d = (g - prev_g).abs().mean(-1)[None, None]
                d = F.avg_pool2d(d, block, stride=block, ceil_mode=True)
                # spread motion to neighbouring blocks, then upsample smoothly, so no block edges or torn borders
                d = F.max_pool2d(d, 2 * spread + 1, stride=1, padding=spread) if spread > 0 else d
                d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                w = (strength * (1 - d / thr).clamp(0, 1))[..., None]
                cur = images[i].to(dev).float()
                prev_out = w * prev_out + (1 - w) * cur
                out[i] = prev_out.to(out.device, out.dtype)
            prev_g = g
        if images.shape[0] > n:
            out[n:] = images[n:]
        return (out,)


NODE_CLASS_MAPPINGS = {"CosmosDRLoader": CosmosDRLoader, "CosmosDRInverse": CosmosDRInverse, "GuidedTemporalSmooth": GuidedTemporalSmooth}
NODE_DISPLAY_NAME_MAPPINGS = {"CosmosDRLoader": "Cosmos Inverse Renderer Loader", "CosmosDRInverse": "Cosmos Inverse Renderer (G-buffers)", "GuidedTemporalSmooth": "Guided Temporal Smooth"}
