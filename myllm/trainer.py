"""Training loop shared by the train.py CLI and the web back office."""

import contextlib
import math
import os

import numpy as np
import torch

PRESETS = {
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0),
    "small": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.1),
}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data, block_size, batch_size, device, generator=None):
    """generator, if given, picks the windows, so the data order doesn't depend on what else used the global RNG."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, batch_size, device, iters):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, model.cfg.block_size, batch_size, device))[1].item() for _ in range(iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def save_atomic(obj, path):
    """Write to a temp file then rename, so an interrupted save never leaves a corrupt checkpoint."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def lr_at(step, max_steps, warmup, max_lr):
    """Linear warmup followed by cosine decay to 10% of max_lr."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model, lr):
    # Weight decay on matrices only, not on biases / LayerNorm parameters.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95),
    )


def train_loop(model, opt, splits, *, max_steps, batch_size, lr, warmup, eval_interval, eval_iters, device,
               start_step=0, skip_first_eval=False, on_eval=None, should_stop=None, amp_dtype=None, on_step=None,
               batch_rng=None):
    """Train until max_steps. Calls on_eval(step, losses) at every eval.

    should_stop() is checked before each step; if it returns True the loop evaluates
    once more and returns early. Returns the last step reached.
    amp_dtype (e.g. torch.bfloat16) runs the forward pass under autocast; weights and optimizer stay float32.
    on_step(step, loss) is called after every optimizer step with the loss tensor (call .item() only if needed).
    batch_rng (a torch.Generator) picks the training batches. Models of different shapes use up different amounts
    of the global RNG when they are built, so a separate generator is what gives them the same batches.
    """
    def autocast():
        if amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=str(device).split(":")[0], dtype=amp_dtype)

    model.train()
    for step in range(start_step, max_steps + 1):
        stopping = should_stop is not None and should_stop()
        is_eval_step = step % eval_interval == 0 or step == max_steps or stopping
        if is_eval_step and not (skip_first_eval and step == start_step):
            losses = estimate_loss(model, splits, batch_size, device, eval_iters)
            if on_eval is not None:
                on_eval(step, losses)
        if step == max_steps or stopping:
            return step

        for group in opt.param_groups:
            group["lr"] = lr_at(step, max_steps, warmup, lr)
        x, y = get_batch(splits["train"], model.cfg.block_size, batch_size, device, batch_rng)
        with autocast():
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if on_step is not None:
            on_step(step, loss)
    return max_steps
