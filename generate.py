"""Generate text from a trained checkpoint.

Usage:
    python generate.py --prompt "ROMEO:" --max-new-tokens 300
"""

import argparse
import os

import torch

from myllm import GPT, BPETokenizer, GPTConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/model.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--prompt", default="\n")
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
    out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
