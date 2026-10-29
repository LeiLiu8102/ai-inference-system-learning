import torch, time

def bench(fn, n=2000, warmup=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6  # us/call

device = 'cuda'

# 场景 A：几乎不用算什么的小 tensor
tiny_a = torch.randn(1, 1, device=device)
tiny_b = torch.randn(1, 1, device=device)
print(f"tiny  (1x1):     {bench(lambda: tiny_a @ tiny_b):.2f} us/call")

# 场景 B：稍微大一点，但还是很小
small_a = torch.randn(64, 64, device=device)
small_b = torch.randn(64, 64, device=device)
print(f"small (64x64):   {bench(lambda: small_a @ small_b):.2f} us/call")

# 场景 C：真正有计算量的大矩阵乘法
big_a = torch.randn(4096, 4096, device=device)
big_b = torch.randn(4096, 4096, device=device)
print(f"big   (4096x4096): {bench(lambda: big_a @ big_b):.2f} us/call")


# Result

tiny  (1x1):     12.20 us/call
small (64x64):   12.32 us/call
big   (4096x4096): 6286.81 us/call
