"""Training loop shared by the train.py CLI and the web back office."""

import contextlib
import math
import os
import time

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


def lr_at(step, max_steps, warmup, max_lr, schedule="cosine", decay_steps=0):
    """The learning rate at a step.

    cosine: linear warmup, then cosine decay to 10% of max_lr at max_steps.
    wsd (warmup-stable-decay): linear warmup, then max_lr until the last decay_steps steps, then a straight line down
    to 0 at max_steps. The stable part doesn't depend on max_steps, so a run can be extended while it is still
    stable, and any stable checkpoint can be decayed on its own to see what the model would score if stopped there.
    """
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if schedule == "wsd":
        start = max_steps - decay_steps
        if step < start:
            return max_lr
        return max_lr * max(0.0, (max_steps - step) / max(1, decay_steps))
    progress = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


class LossSpike(Exception):
    """Raised by train_loop when the training loss jumps far above its recent average or stops being finite."""

    def __init__(self, step, loss, average):
        super().__init__(f"loss spike at step {step}: {loss:.4f} against a recent average of {average:.4f}")
        self.step, self.loss, self.average = step, loss, average


class SpikeGuard:
    """Keeps an exponential average of the loss and flags a step whose loss is above ratio x that average.

    It only starts judging after `patience` steps, when the loss has stopped falling fast.
    """

    def __init__(self, ratio=1.3, patience=200, beta=0.98):
        self.ratio, self.patience, self.beta = ratio, patience, beta
        self.avg, self.seen = None, 0

    def check(self, step, loss):
        if not math.isfinite(loss):
            raise LossSpike(step, loss, self.avg if self.avg is not None else float("nan"))
        if self.avg is not None and self.seen >= self.patience and loss > self.ratio * self.avg:
            raise LossSpike(step, loss, self.avg)
        self.avg = loss if self.avg is None else self.beta * self.avg + (1 - self.beta) * loss
        self.seen += 1

    def state_dict(self):
        return {"avg": self.avg, "seen": self.seen}

    def load_state_dict(self, d):
        self.avg, self.seen = d["avg"], d["seen"]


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
               batch_rng=None, grad_accum=1, schedule="cosine", decay_steps=0, on_metrics=None, spike_guard=None):
    """Train until max_steps. Calls on_eval(step, losses) at every eval.

    should_stop() is checked before each step; if it returns True the loop evaluates
    once more and returns early. Returns the last step reached.
    amp_dtype (e.g. torch.bfloat16) runs the forward pass under autocast; weights and optimizer stay float32.
    on_step(step, loss) is called after every optimizer step with the loss tensor (call .item() only if needed).
    batch_rng (a torch.Generator) picks the training batches. Models of different shapes use up different amounts
    of the global RNG when they are built, so a separate generator is what gives them the same batches.
    grad_accum: each optimizer step adds up the gradients of this many batches of batch_size, so a step sees
    grad_accum * batch_size sequences without needing the memory for all of them at once.
    schedule and decay_steps: see lr_at.
    on_metrics(step, m) gets {"loss", "lr", "grad_norm", "step_time", "tokens"} after every step.
    spike_guard (a SpikeGuard) raises LossSpike after a bad step, before the next one starts.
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

        t0 = time.perf_counter()
        step_lr = lr_at(step, max_steps, warmup, lr, schedule, decay_steps)
        for group in opt.param_groups:
            group["lr"] = step_lr
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(splits["train"], model.cfg.block_size, batch_size, device, batch_rng)
            with autocast():
                _, loss = model(x, y)
            (loss / grad_accum).backward()
            loss_sum = loss_sum + loss.detach()
        loss = loss_sum / grad_accum
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if on_step is not None:
            on_step(step, loss)
        if on_metrics is not None or spike_guard is not None:
            value = loss.item()  # waits for the GPU, so step_time below is real
            if on_metrics is not None:
                on_metrics(step, {"loss": value, "lr": step_lr, "grad_norm": grad_norm.item(),
                                  "step_time": time.perf_counter() - t0,
                                  "tokens": (step + 1) * grad_accum * batch_size * model.cfg.block_size})
            if spike_guard is not None:
                spike_guard.check(step, value)
    return max_steps
