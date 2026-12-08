#!/bin/bash
# Fetch the STDiT3-XL/2 checkpoint (Open-Sora v1.2) and the T5-XXL encoder used
# once to cache one prompt embedding. Plain
# resumable curl into $SF_WEIGHTS; network-bound only. Idempotent.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
fetch() {  # $1=repo $2=dir $3..=files
  local repo=$1 dir=$SF_WEIGHTS/$2; shift 2; mkdir -p "$dir"
  for f in "$@"; do
    if [ -s "$dir/$f.ok" ]; then continue; fi
    curl -sSfL --retry 5 -C - -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f"
    stat -c %s "$dir/$f" > "$dir/$f.ok"
    echo "fetched $repo/$f ($(cat "$dir/$f.ok") bytes)"
  done
}
fetch hpcai-tech/OpenSora-STDiT-v3 OpenSora-STDiT-v3 config.json model.safetensors
fetch DeepFloyd/t5-v1_1-xxl t5-v1_1-xxl config.json special_tokens_map.json spiece.model \
  tokenizer_config.json pytorch_model.bin.index.json pytorch_model-00001-of-00002.bin pytorch_model-00002-of-00002.bin
echo WEIGHTS_OK
