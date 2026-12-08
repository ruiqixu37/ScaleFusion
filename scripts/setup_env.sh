#!/bin/bash
# One-time environment build with pinned versions: Python 3.9, torch 2.2.2 (cu121,
# NCCL 2.19.3), xformers 0.0.25.post1, flash-attn 2.5.8 (prebuilt wheel, no
# compile), Open-Sora v1.2.0 editable with --no-deps so its torch 2.3.0 pin is
# ignored. Only prebuilt wheels plus pure-Python sdists: nothing compiles, so it
# is safe on a login node (run it under nice). Idempotent.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export TMPDIR=$SF_FAST/tmp CONDA_PKGS_DIRS=$SF_FAST/.cache/conda-pkgs
mkdir -p "$TMPDIR" "$CONDA_PKGS_DIRS"

if [ ! -x "$SF_ENV/bin/python" ]; then
  "$HOME/miniforge3/bin/conda" create -y -p "$SF_ENV" python=3.9 pip
fi
PIP="$SF_ENV/bin/python -m pip"
$PIP install --upgrade "pip<25"

CONS=$SF_FAST/tmp/constraints.txt
cat > "$CONS" <<'EOF'
torch==2.2.2
torchvision==0.17.2
xformers==0.0.25.post1
transformers==4.36.2
numpy<2
EOF

$PIP install -c "$CONS" torch==2.2.2 torchvision==0.17.2 xformers==0.0.25.post1
$PIP install -c "$CONS" --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.2cxx11abiFALSE-cp39-cp39-linux_x86_64.whl"
$PIP install -c "$CONS" colossalai==0.3.7 "mmengine>=0.10.3" "pandas>=2.0.3" timm==0.9.16 \
  rotary_embedding_torch==0.5.3 "ftfy>=6.2.0" diffusers==0.27.2 accelerate==0.29.2 "av>=12.0.0" \
  "numpy<2" sentencepiece "huggingface_hub<0.26" einops packaging ninja pytest hypothesis
$PIP install -c "$CONS" --no-deps -e "$SF_OPENSORA"
$PIP check || true
"$SF_ENV/bin/python" - <<'EOF'
import torch, xformers, flash_attn, transformers, colossalai
print("torch", torch.__version__, "cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version())
print("xformers", xformers.__version__, "flash_attn", flash_attn.__version__,
      "transformers", transformers.__version__, "colossalai", colossalai.__version__)
EOF
echo SETUP_OK
