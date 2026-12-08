"""
Train a small Llama 2 style Kannada science model using llama2.c's Transformer & export.py.

Works on:
- Google Colab GPU: python train_kannada.py --device=cuda --dtype=bfloat16 --compile=True
- Apple Silicon Mac: python train_kannada.py --device=mps --dtype=float32 --compile=False
- CPU fallback: python train_kannada.py --device=cpu --dtype=float32 --compile=False
"""

import json
import math
import os
import sys
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LLAMA2_C_ROOT = ROOT.parent
sys.path.insert(0, str(LLAMA2_C_ROOT))
sys.path.insert(0, str(ROOT))

from export import model_export  # noqa: E402
from kannada_data import Task  # noqa: E402
from model import ModelArgs, Transformer  # noqa: E402

# -----------------------------------------------------------------------------
out_dir = str(ROOT / "out")
eval_interval = 100
log_interval = 25
eval_iters = 20
batch_size = 32
max_seq_len = 256
vocab_source = "custom"
vocab_size = 4096

# Small ~3.4M parameter model matched to the Kannada science corpus
dim = 192
n_layers = 6
n_heads = 6
n_kv_heads = 6
multiple_of = 32
dropout = 0.1

gradient_accumulation_steps = 1
learning_rate = 6e-4
max_iters = 1000
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 100
min_lr = 6e-5

device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = "float32" if device in ("cpu", "mps") else "bfloat16"
compile = False
# -----------------------------------------------------------------------------
config_keys = [
    k for k, v in globals().items() if not k.startswith("_") and isinstance(v, (int, float, bool, str))
]
exec(open(LLAMA2_C_ROOT / "configurator.py").read())
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

lr_decay_iters = max_iters
os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337)

device_type = "cuda" if "cuda" in device else ("mps" if "mps" in device else "cpu")
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = nullcontext() if device_type in ("cpu", "mps") else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

iter_batches = partial(
    Task.iter_batches,
    batch_size=batch_size,
    max_seq_len=max_seq_len,
    vocab_size=vocab_size,
    vocab_source=vocab_source,
    device=device,
    num_workers=0,
)

model_args = dict(
    dim=dim,
    n_layers=n_layers,
    n_heads=n_heads,
    n_kv_heads=n_kv_heads,
    vocab_size=vocab_size,
    multiple_of=multiple_of,
    max_seq_len=max_seq_len,
    dropout=dropout,
)
gptconf = ModelArgs(**model_args)
model = Transformer(gptconf)
model.to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Device: {device} | Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")

optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
raw_model = model
if compile and device_type == "cuda":
    model = torch.compile(model)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        batch_iter = iter_batches(split=split)
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = next(batch_iter)
            with ctx:
                model(X, Y)
                loss = raw_model.last_loss
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


def get_lr(it: int) -> float:
    if it < warmup_iters:
        return learning_rate * (it + 1) / max(1, warmup_iters)
    if it >= lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


train_batch_iter = iter_batches(split="train")
X, Y = next(train_batch_iter)
t0 = time.time()
start_time = t0
best_val_loss = float("inf")
best_iter = 0
history = []

for iter_num in range(max_iters + 1):
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        elapsed = time.time() - start_time
        print(f"step {iter_num:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, lr {lr:.6f}, elapsed {elapsed:.1f}s")
        history.append({"iter": iter_num, "train_loss": losses["train"], "val_loss": losses["val"], "lr": lr, "elapsed_s": round(elapsed, 2)})
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            best_iter = iter_num
            ckpt = {
                "model": raw_model.state_dict(),
                "model_args": model_args,
                "iter_num": iter_num,
                "best_val_loss": best_val_loss,
                "config": config,
            }
            torch.save(ckpt, os.path.join(out_dir, "ckpt.pt"))
            model_export(raw_model, os.path.join(out_dir, "model.bin"), version=0)
            model_export(raw_model, os.path.join(out_dir, "model_q80.bin"), version=2)
            print(f"  -> Saved new best checkpoint & binaries at step {iter_num} (val_loss={best_val_loss:.4f})")

    if iter_num == max_iters:
        break

    for _ in range(gradient_accumulation_steps):
        with ctx:
            model(X, Y)
            loss = raw_model.last_loss / gradient_accumulation_steps
        X, Y = next(train_batch_iter)
        loss.backward()

    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        lossf = loss.item() * gradient_accumulation_steps
        print(f"iter {iter_num:4d} | loss {lossf:.4f} | time {dt*1000:.1f}ms | lr {lr:.6f}")

metrics = {
    "device": device,
    "n_params": n_params,
    "vocab_size": vocab_size,
    "max_seq_len": max_seq_len,
    "max_iters": max_iters,
    "best_iter": best_iter,
    "best_val_loss": best_val_loss,
    "total_train_time_s": round(time.time() - start_time, 2),
    "history": history,
}
Path(out_dir, "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"Training complete in {metrics['total_train_time_s']}s. Best val_loss={best_val_loss:.4f} at step {best_iter}.")
