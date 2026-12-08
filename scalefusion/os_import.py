"""Fast, side-effect-free import of Open-Sora v1.2's STDiT3 and its blocks.

`import opensora.models.stdit.stdit3` normally executes opensora/models/__init__.py
(every model family: VAE -> diffusers, text encoders, PixArt, Latte) and
opensora/utils/ckpt_utils.py (colossalai's Booster, for training checkpoints).
On Lustre that costs minutes per process start, and none of it is used by the
STDiT3 forward. `install()` registers the two package modules as bare namespace
packages (submodules still load from the real files) and replaces ckpt_utils and
the mmengine registry with stubs. Model code (stdit3.py, blocks.py,
communications.py, parallel_states.py) is imported unchanged from the Open-Sora
v1.2.0 checkout.

Call install() before anything imports `opensora.models`; SF_FULL_OPENSORA_IMPORT=1
disables the shim (the stock import then runs).
"""
import importlib
import os
import sys
import types

_installed = False


class _StubRegistry:
    """Stands in for mmengine's Registry: only `register_module` is used by model files."""

    def __init__(self, name):
        self.name = name
        self.modules = {}

    def register_module(self, name=None, force=False, module=None):
        def deco(obj):
            self.modules[name or obj.__name__] = obj
            return obj
        return deco if module is None else deco(module)

    def get(self, name):
        return self.modules[name]


def _namespace(name, path):
    mod = types.ModuleType(name)
    mod.__path__ = [path]
    mod.__package__ = name
    mod.__file__ = os.path.join(path, "__init__.py")
    sys.modules[name] = mod
    return mod


def install():
    global _installed
    if _installed or os.environ.get("SF_FULL_OPENSORA_IMPORT") == "1":
        return
    if "opensora.models" in sys.modules and not getattr(sys.modules["opensora.models"], "_sf_stub", False):
        _installed = True       # the stock package is already imported; nothing to do
        return
    import opensora           # top-level __init__ is empty
    root = os.path.dirname(opensora.__file__)
    for name, sub in (("opensora.models", "models"), ("opensora.models.stdit", os.path.join("models", "stdit"))):
        if name not in sys.modules:
            _namespace(name, os.path.join(root, sub))._sf_stub = True
    if "opensora.registry" not in sys.modules:
        reg = types.ModuleType("opensora.registry")
        reg.MODELS = _StubRegistry("model")
        reg.SCHEDULERS = _StubRegistry("scheduler")
        reg.DATASETS = _StubRegistry("dataset")
        reg._sf_stub = True
        sys.modules["opensora.registry"] = reg
    if "opensora.utils.ckpt_utils" not in sys.modules:
        importlib.import_module("opensora.utils")
        ck = types.ModuleType("opensora.utils.ckpt_utils")

        def load_checkpoint(*args, **kwargs):
            raise RuntimeError("opensora.utils.ckpt_utils is stubbed by scalefusion.os_import; "
                               "load weights with STDiT3.from_pretrained(<dir>)")
        ck.load_checkpoint = load_checkpoint
        ck._sf_stub = True
        sys.modules["opensora.utils.ckpt_utils"] = ck
    _installed = True


def install_xattn_mask_cache():
    """Build each xformers BlockDiagonalMask once per (q_seqlen, kv_seqlen).

    MultiHeadCrossAttention.forward calls BlockDiagonalMask.from_seqlens([N] * B, y_lens)
    on every call, which makes a pageable CPU int32 tensor and copies it to the GPU
    inside the attention op; a pageable host-to-device copy can synchronize with the
    stream, so the host loses its lead over the GPU inside the block loop (rule 4 in scalefusion/comm.py).
    A cached mask keeps its seqstart tensors on the GPU after the first call, so the
    copy happens once per distinct slice size (during warm-up). Same math, every system.
    Off by default (SF_XATTN_MASK_CACHE=1 enables it): bench/hostsync_probe.py showed the
    pageable copy and every block call return to the host in microseconds on Polaris, so
    the cache changes nothing there; it is kept only for the A/B measurement.
    """
    if os.environ.get("SF_XATTN_MASK_CACHE", "0") != "1":
        return False
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask
    if getattr(BlockDiagonalMask, "_sf_cached", False):
        return True
    orig = BlockDiagonalMask.from_seqlens.__func__
    cache = {}

    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        key = (cls, tuple(q_seqlen), None if kv_seqlen is None else tuple(kv_seqlen))
        m = cache.get(key)
        if m is None:
            m = cache[key] = orig(cls, q_seqlen, kv_seqlen)
        return m

    BlockDiagonalMask.from_seqlens = classmethod(from_seqlens)
    BlockDiagonalMask._sf_cached = True
    return True


def stdit3_module():
    install()
    install_xattn_mask_cache()
    return importlib.import_module("opensora.models.stdit.stdit3")


def load_stdit3(weights_dir, device="cuda", dtype=None, enable_flash_attn=True):
    """STDiT3-XL/2 from a local HF directory (config.json + model.safetensors), eval mode."""
    import torch
    mod = stdit3_module()
    model = mod.STDiT3.from_pretrained(
        weights_dir,
        enable_flash_attn=enable_flash_attn,
        enable_layernorm_kernel=False,          # stock nn.LayerNorm, apex kernel off
        enable_sequence_parallelism=False,
    )
    model = model.to(device=device, dtype=dtype or torch.bfloat16).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
