"""Cache one T5-XXL prompt embedding to disk, the fixed text input of every run.

Mirrors Open-Sora v1.2's T5Embedder.get_text_embeddings: max_length=300,
padding="max_length", truncation, special tokens, attention mask; the encoder
runs in fp32 as in scripts/inference.py (T5Encoder's default dtype). Output:
{y: [1, 1, 300, 4096] fp32, mask: [1, 300] int64, prompt: str}.
"""
import argparse
import os

import torch
from transformers import AutoTokenizer, T5EncoderModel

PROMPT = ("A majestic beauty of a waterfall cascading down a cliff into a serene lake. The waterfall, "
          "with its powerful flow, is the central focus of the video. The surrounding landscape is lush "
          "and green, with trees and foliage adding to the natural beauty of the scene.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t5", default=os.path.join(os.environ["SF_WEIGHTS"], "t5-v1_1-xxl"))
    ap.add_argument("--out", default=os.path.join(os.environ["SF_FAST"], "cache", "t5_prompt.pt"))
    ap.add_argument("--prompt", default=PROMPT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        print("exists:", args.out)
        return
    tok = AutoTokenizer.from_pretrained(args.t5)
    model = T5EncoderModel.from_pretrained(args.t5, torch_dtype=torch.float32, low_cpu_mem_usage=True).cuda().eval()
    t = tok([args.prompt], max_length=300, padding="max_length", truncation=True,
            return_attention_mask=True, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        y = model(input_ids=t["input_ids"].cuda(), attention_mask=t["attention_mask"].cuda())["last_hidden_state"]
    out = {"y": y[:, None].float().cpu(), "mask": t["attention_mask"].cpu(), "prompt": args.prompt}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(out, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print("saved", args.out, tuple(out["y"].shape), "valid tokens", int(out["mask"].sum()))


if __name__ == "__main__":
    main()
