"""
Decode throughput with and without the KV cache, on a trained checkpoint.

$ python bench_decode.py                       # defaults to out-llama-shakespeare
$ python bench_decode.py --out_dir=out-llama-576 --device=cuda

Greedy (top_k=1) so both paths emit the identical token sequence and the timing
compares equal work. Both paths are warmed up once and discarded before timing.
"""

import os
import sys
import time

import torch

from model import GPTConfig, GPT

from torch.profiler import profile, ProfilerActivity

# -----------------------------------------------------------------------------
out_dir = 'out-llama-shakespeare'
device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
prompt_len = 8
new_tokens = [32, 64, 128, 248] # each must satisfy prompt_len + n <= block_size
batch_size = 1
repeats = 3 # report the fastest run: slower ones are contention, not the model
seed = 1337
# -----------------------------------------------------------------------------
for arg in sys.argv[1:]:
    assert arg.startswith('--') and '=' in arg
    k, v = arg[2:].split('=', 1)
    assert k in globals(), f"unknown key {k}"
    globals()[k] = type(globals()[k])(v) if not isinstance(globals()[k], list) else [int(x) for x in v.split(',')]

def sync():
    # timing an unsynchronized queue measures enqueue speed, not execution
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elif device == 'mps':
        torch.mps.synchronize()

ckpt_path = os.path.join(out_dir, 'ckpt.pt')
ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
conf = GPTConfig(**ckpt['model_args'])
model = GPT(conf)
state_dict = ckpt['model']
for k in list(state_dict): # present only if trained with compile=True
    if k.startswith('_orig_mod.'):
        state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)
model.load_state_dict(state_dict)
model.eval().to(device) # eval() matters: this checkpoint has dropout=0.2
model = torch.compile(model)

print(f"{ckpt_path}: iter {ckpt['iter_num']}, val loss {float(ckpt['best_val_loss']):.4f}")
print(f"n_layer={conf.n_layer} n_head={conf.n_head} n_kv_head={conf.n_kv_head} "
      f"n_embd={conf.n_embd} block_size={conf.block_size}")
kv_bytes_per_token = 2 * conf.n_layer * conf.n_kv_head * (conf.n_embd // conf.n_head) * 4
print(f"device={device} batch_size={batch_size} prompt_len={prompt_len} "
      f"| KV cache {kv_bytes_per_token/1024:.1f} KiB/token (fp32)")

torch.manual_seed(seed)
prompt = torch.randint(0, conf.vocab_size, (batch_size, prompt_len), device=device)

# import torch._dynamo as dynamo
# explanation = dynamo.explain(model)(prompt, start_pos=0)
# print(explanation)

def run(n, use_cache, reps=1):
    best, out = float('inf'), None
    for _ in range(reps):
        torch.manual_seed(seed) # same sampling decisions on both paths
        sync(); t0 = time.perf_counter()
        out = model.generate(prompt, n, top_k=1, use_cache=use_cache)
        sync()
        best = min(best, time.perf_counter() - t0)
    return best, out

print("\nwarming up...")

print("\nprofiling...")
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run(64, use_cache=True)
prof.export_chrome_trace("trace.json")
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))


for use_cache in (False, True):
    run(8, use_cache)

hdr = f"\n{'new tokens':>10} | {'no cache (s)':>12} {'tok/s':>8} | {'cache (s)':>10} {'tok/s':>8} | {'speedup':>7} | match"
print(hdr)
print('-' * (len(hdr) - 1))
for n in new_tokens:
    assert prompt_len + n <= conf.block_size, f"{prompt_len}+{n} > block_size {conf.block_size}"
    t_off, out_off = run(n, False, repeats)
    t_on, out_on = run(n, True, repeats)
    same = torch.equal(out_off, out_on)
    print(f"{n:>10} | {t_off:>12.3f} {n/t_off:>8.1f} | {t_on:>10.3f} {n/t_on:>8.1f} "
          f"| {t_off/t_on:>6.2f}x | {same}")

with torch.no_grad():
    print(f"\nper-step decode cost at the largest size, cached: "
          f"{t_on/new_tokens[-1]*1000:.2f} ms/token")
