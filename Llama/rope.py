"""
Rotary Position Embedding (Su et al., 2104.09864), Section 3.

Sits alongside nanoGPT/model.py; nothing in nanoGPT is modified. The intended
wiring is inside CausalSelfAttention.forward, after q/k are reshaped to
(B, nh, T, hs) and before the attention scores are computed. v is never rotated.
"""

import torch


def precompute_freqs_cis(dim, max_len, base=10000.0, device=None):
    """
    Angle tables for RoPE. Paper Eq. (15): theta_i = base^(-2i/d), i in [0, d/2).

    dim     : head dimension hs (must be even), NOT n_embd
    max_len : largest position to precompute
    base    : 10000 in the paper; Llama 2 uses 10000, Llama 3 uses ~500000

    Returns (cos, sin), each (max_len, dim//2) float32.
      cos[m, i] = cos(m * theta_i)

    One angle per 2D subspace, so the table is dim//2 wide and says nothing
    about how the pairs are laid out in memory. apply_rope decides that.

    Built once at model init and reused; cost is irrelevant.
    """
    assert dim % 2 == 0, f"head dim must be even for RoPE, got {dim}"

    # arange(0, dim, 2) = [0, 2, 4, ..., dim-2], i.e. the 2i in the exponent
    exponent = torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
    theta = base ** (-exponent)                                # (dim//2,) fast -> slow
    pos = torch.arange(max_len, dtype=torch.float32, device=device)  # (max_len,)
    angles = torch.outer(pos, theta)                           # (max_len, dim//2)

    # float32 on purpose: cos/sin of large m loses precision badly in bf16
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin, interleaved=True):
    """
    Rotate each 2D subspace of x by its position's angle. Paper Eq. (34).

    x   : (B, nh, T, hs) -- q or k, after the head reshape
    cos : (T, hs//2)     -- caller slices the table to the positions in x
    sin : (T, hs//2)

    Returns the same shape and dtype as x.

    interleaved=True  pairs (x0,x1), (x2,x3), ...      <- the paper, Meta's llama repo
    interleaved=False pairs (x_i, x_{i+hs/2})          <- HF's rotate_half

    Both satisfy Eq. (11); they differ only in which elements share a rotation
    plane. HF's checkpoint conversion permutes W_q and W_k to match its choice,
    so loading an HF checkpoint with interleaved=True gives wrong logits.

    Positions come from how the caller slices cos/sin, which is what makes KV
    cache decode work: at step t pass cos[t:t+1], sin[t:t+1].

    ~3 FLOPs and ~4 bytes per element -> arithmetic intensity < 1, memory-bound.
    """
    *_, T, hs = x.shape
    assert cos.shape == (T, hs // 2), f"expected cos {(T, hs // 2)}, got {tuple(cos.shape)}"

    # (T, hs//2) -> (1, 1, T, hs//2) to broadcast over batch and heads
    cos = cos.view(1, 1, T, hs // 2).to(x.dtype)
    sin = sin.view(1, 1, T, hs // 2).to(x.dtype)

    if interleaved:
        x1 = x[..., 0::2]  # (B, nh, T, hs//2) even indices
        x2 = x[..., 1::2]  # (B, nh, T, hs//2) odd indices
    else:
        x1 = x[..., : hs // 2]
        x2 = x[..., hs // 2:]

    # the 2x2 rotation of Eq. (13), applied to every pair at once
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos

    if interleaved:
        # (B, nh, T, hs//2, 2) -> (B, nh, T, hs), restoring even/odd order
        return torch.stack((o1, o2), dim=-1).flatten(-2)
    return torch.cat((o1, o2), dim=-1)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, nh, T, hs = 2, 4, 16, 8
    cos, sin = precompute_freqs_cis(hs, max_len=64)

    for interleaved in (True, False):
        q = torch.randn(B, nh, T, hs)
        k = torch.randn(B, nh, T, hs)

        # Eq. (11): the score must depend on m-n only. Rotating the same pair at
        # (m, n) and at (m+shift, n+shift) must give the same inner product.
        m, n, shift = 3, 7, 5
        qm = apply_rope(q, cos[:T], sin[:T], interleaved)
        kn = apply_rope(k, cos[:T], sin[:T], interleaved)
        near = (qm[:, :, m] * kn[:, :, n]).sum(-1)

        qm2 = apply_rope(q, cos[shift:shift + T], sin[shift:shift + T], interleaved)
        kn2 = apply_rope(k, cos[shift:shift + T], sin[shift:shift + T], interleaved)
        far = (qm2[:, :, m] * kn2[:, :, n]).sum(-1)

        # Orthogonality: rotation must not change the norm.
        norm_err = (qm.norm(dim=-1) - q.norm(dim=-1)).abs().max()
        # Position 0 is unrotated (Eq. 22).
        q0 = q[:, :, :1]  # (B, nh, 1, hs), just position 0
        zero_err = (apply_rope(q0, cos[:1], sin[:1], interleaved) - q0).abs().max()

        print(f"interleaved={interleaved}")
        print(f"  shift invariance : {(near - far).abs().max():.2e}")
        print(f"  norm preserved   : {norm_err:.2e}")
        print(f"  position 0 no-op : {zero_err:.2e}")
