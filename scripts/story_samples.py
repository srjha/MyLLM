"""Stories from 10 fixed openings with fixed seeds, for the stage 3 TinyStories demo.

    python scripts/story_samples.py models/tinystories-small/model.pt --data-dir data/shards/tinystories

Each prompt starts with <|endoftext|>, as every training document does, and a story stops at the next one.
Writes a Markdown file (the owner marks each story as coherent or not) and a JSON file beside it.
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from myllm import GPT, BPETokenizer, GPTConfig  # noqa: E402

PROMPTS = [
    "Once upon a time, there was a little girl named", "One day, a boy went to the park and", "Tom had a red ball. He",
    "The cat was very hungry, so", "Lily and her mom went to the store.", "There was a big tree in the garden.",
    "Sam wanted to fly like a bird.", "It was raining outside, and Ben was sad.", "A little dog found a shiny key.",
    "Mia had a new friend at school.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "shards", "tinystories"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "stage-03", "tinystories-samples.md"))
    ap.add_argument("--max-new-tokens", type=int, default=250)
    args = ap.parse_args()

    tok = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    eot = tok.special["<|endoftext|>"]
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()

    stories = []
    for i, prompt in enumerate(PROMPTS):
        torch.manual_seed(2000 + i)
        idx = torch.tensor([[eot] + tok.encode(prompt)], dtype=torch.long)
        with torch.no_grad():
            out = model.generate(idx, args.max_new_tokens, temperature=0.8, top_k=50)[0, idx.shape[1]:].tolist()
        ended = eot in out
        story = prompt + tok.decode(out[:out.index(eot)] if ended else out)
        stories.append({"prompt": prompt, "seed": 2000 + i, "story": story.strip(), "finished": ended})

    lines = ["# TinyStories demo samples", "",
             f"Model: `{os.path.relpath(args.checkpoint, ROOT)}`. Temperature 0.8, top-k 50, up to "
             f"{args.max_new_tokens} tokens, seed 2000 + n. Coherent: to be judged by the owner.", ""]
    for i, s in enumerate(stories, 1):
        lines += [f"## {i}. {s['prompt']}", "", s["story"] + ("" if s["finished"] else " […]"), "",
                  "Coherent: ☐ yes ☐ no", ""]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(stories, f, indent=2)
    print("\n\n".join(f"{i}. {s['story']}" for i, s in enumerate(stories, 1)))


if __name__ == "__main__":
    main()
