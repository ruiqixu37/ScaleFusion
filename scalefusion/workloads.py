"""Workloads (the paper's eight, plus small test shapes) and the fixed inputs every run uses.

T is latent frames and S tokens per frame, from Open-Sora v1.2's own size
arithmetic: OpenSoraVAE_V1_2 with micro_frame_size=17 maps every 17 frames to
5 latent frames (remainders: ceil(r / 4)), the spatial VAE divides H and W by 8,
and the (1, 2, 2) patch embed pads H and W up to even sizes.
"""
import math
import os

PAPER = {
    # name: (frames, height, width)  -- 24 fps; 1080p/2k/4k are Open-Sora's 9:16 "base" sizes
    "8s-1080p": (204, 1080, 1920),
    "16s-1080p": (408, 1080, 1920),
    "32s-1080p": (816, 1080, 1920),
    "64s-1080p": (1632, 1080, 1920),
    "8s-2k": (204, 1440, 2560),
    "16s-2k": (408, 1440, 2560),
    "8s-4k": (204, 2160, 3840),
    "16s-4k": (408, 2160, 3840),
}
TEST = {
    # small shapes that fit an fp32 single-GPU reference with the plain attention path
    "t-240p-51": (51, 240, 426),      # T=15, S=15*27=405   (jagged for P=2,3,4)
    "t-144p-34": (34, 144, 256),      # T=10, S=9*16=144
    "t-360p-68": (68, 360, 640),      # T=20, S=23*40=920
    "t-480p-102": (102, 480, 854),    # T=30, S=30*53=1590 (bf16 + flash test)
    "t-720p-51": (51, 720, 1280),     # T=15, S=45*80=3600
    "4s-720p": (102, 720, 1280),      # T=30, S=3600
}
WORKLOADS = {**PAPER, **TEST}

FPS = 24
TIMESTEP = 750.0                       # one fixed timestep for every run
SEED = 42


def latent_size(frames, height, width, micro=17):
    t = (frames // micro) * 5
    r = frames % micro
    if r:
        t += math.ceil(r / 4)
    return t, height // 8, width // 8


def token_grid(frames, height, width, patch=(1, 2, 2)):
    t, h, w = latent_size(frames, height, width)
    T = math.ceil(t / patch[0])
    H = math.ceil(h / patch[1])
    W = math.ceil(w / patch[2])
    return T, H, W


def describe(name, C=1152, B=2):
    f, h, w = WORKLOADS[name]
    T, H, W = token_grid(f, h, w)
    return {"name": name, "frames": f, "pixels": [h, w], "latent": list(latent_size(f, h, w)),
            "T": T, "S": H * W, "hidden_GiB": B * T * H * W * C * 2 / 2**30}


def text_embedding(path=None):
    """The cached T5 prompt embedding {y: [1, 1, 300, 4096], mask: [1, 300], prompt}."""
    import torch
    path = path or os.path.join(os.environ["SF_FAST"], "cache", "t5_prompt.pt")
    return torch.load(path, map_location="cpu")


def make_inputs(model, name, device, dtype=None, seed=SEED, text=None, x_mask=True):
    """Classifier-free guidance batch (B = 2) exactly as RFLOW.sample builds it."""
    import torch
    dtype = dtype or torch.bfloat16
    f, h, w = WORKLOADS[name]
    t, lh, lw = latent_size(f, h, w)
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(1, model.in_channels, t, lh, lw, generator=g)
    text = text if text is not None else text_embedding()
    y = text["y"].to(device=device, dtype=dtype)                         # [1, 1, 300, 4096]
    y_null = model.y_embedder.y_embedding[None].repeat(1, 1, 1)[:, None].to(dtype)
    args = dict(
        x=torch.cat([z, z], 0).to(device=device, dtype=dtype),
        timestep=torch.tensor([TIMESTEP, TIMESTEP], device=device, dtype=dtype),
        y=torch.cat([y, y_null], 0),
        mask=text["mask"].to(device),                                    # [1, 300]; repeated inside
        x_mask=torch.ones(2, t, dtype=torch.bool, device=device) if x_mask else None,
        fps=torch.tensor([FPS, FPS], device=device, dtype=dtype),
        height=torch.tensor([h, h], device=device, dtype=dtype),
        width=torch.tensor([w, w], device=device, dtype=dtype),
    )
    return args
