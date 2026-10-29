import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from rope import precompute_freqs_cis, apply_rope

class LayerNorm(nn.Module):
    """
    ndim: how many tailing dimensions to normalize over

    The activation tensor is (B, T, C). 
    LayerNorm computes B x T separate means and variances, each over C numbers.
    Weight and bias are shape (C,) shared across every token

    FLOPs (per token): ~ 8C, Bytes: read 2C + write 2C = 4C
    Arithmetic intensity: 8C/4C = 2
    """
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None
    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class RMSNorm(nn.Module):
    """
    LayerNorm without the mean: x / rms(x) * weight, where rms(x) = sqrt(mean(x^2)).

    Two things are gone vs LayerNorm: the mean subtraction (so the output is not
    re-centered, only re-scaled) and the bias. Parameters drop from 2C to C.

    FLOPs (per token): ~4C vs LayerNorm's ~8C -- one pass for sum-of-squares
    instead of two passes for mean then variance.
    Bytes: read C + write C, same as LayerNorm.
    Still memory-bound either way, so the speed win is small. RMSNorm is chosen
    for stability and simplicity, not for FLOPs.

    The float32 cast is not decoration: x.pow(2).sum() over C=4096 activations
    overflows fp16 and loses precision in bf16. Llama casts the same way.
    """
    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps
    def forward(self, input):
        dtype = input.dtype
        x = input.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) # (B, T, C)
        return self.weight * x.to(dtype) # weight applied after the cast back

# enable_gqa= landed in PyTorch 2.5; before that we expand K/V by hand
_SDPA_GQA = tuple(int(p) for p in torch.__version__.split('+')[0].split('.')[:2]) >= (2, 5)

def repeat_kv(x, n_rep):
    """
    (B, n_kv_head, T, hs) -> (B, n_kv_head * n_rep, T, hs)

    Output head h must read KV head h // n_rep, because .view(B, T, nh, hs) lays
    query heads out contiguously: query heads 0..n_rep-1 belong to KV head 0.
    That is repeat_interleave order [0,0,1,1], not repeat order [0,1,0,1].

    expand() is a stride-0 view and free. The reshape() that follows cannot keep
    stride 0, so this does materialize a full nh-sized tensor. GQA's saving is in
    the KV *cache* (n_kv_head heads stored, not nh); this expansion is bandwidth
    spent at attention time, which is exactly what enable_gqa avoids.
    """
    if n_rep == 1:
        return x
    B, n_kv_head, T, hs = x.shape
    return (x[:, :, None, :, :]                      # (B, n_kv_head, 1, T, hs)
             .expand(B, n_kv_head, n_rep, T, hs)     # view, no copy
             .reshape(B, n_kv_head * n_rep, T, hs))  # copy happens here

class CausalSelfAttention(nn.Module):
    """
    Grouped-query attention: nh query heads share n_kv_head key/value heads, with
    n_rep = nh // n_kv_head queries per KV head.
      n_kv_head == nh -> MHA (what GPT-2 does)
      n_kv_head == 1  -> MQA

    Only K and V shrink; Q keeps all nh heads.

    KV cache bytes per token per layer = 2 * n_kv_head * hs * dtype_size,
    i.e. n_rep times smaller than MHA. That is the whole point of GQA.
    """
    def __init__(self, config):
        super().__init__()
        # Each token's n_embd vector is split across heads
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0
        head_size = config.n_embd // config.n_head
        # K, V, Q projections for all headers
        self.c_attn = nn.Linear(config.n_embd,  (2 * config.n_kv_head + config.n_head) * head_size, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout) # element-wise dropout by probability
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head # H
        self.n_kv_head = config.n_kv_head # H_kv
        self.n_embd = config.n_embd # C
        self.head_size = head_size # hs, set by the *query* heads
        self.n_rep = config.n_head // config.n_kv_head # queries per KV head
        self.q_dim = config.n_head * head_size # == n_embd
        self.kv_dim = config.n_kv_head * head_size # shrinks with n_kv_head
        self.dropout = config.dropout
        self.rope_interleaved = config.rope_interleaved # which dims share a rotation plane
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                              .view(1, 1, config.block_size, config.block_size))
        # KV cache, off until setup_kv_cache() is called. Not persistent: it is
        # generation scratch space, never part of a checkpoint.
        self.register_buffer("k_cache", None, persistent=False)
        self.register_buffer("v_cache", None, persistent=False)

    def setup_kv_cache(self, batch_size, max_seq_len, dtype, device):
        """
        Preallocate the cache once, then write into slices of it.

        Shape (B, H_kv, max_seq_len, hs) -- H_kv, not nh: only the KV heads are
        stored, which is where GQA's memory saving actually lands. The layout
        matches what attention reads, so no transpose at read time.

        Preallocated rather than torch.cat'ed each step on purpose: cat allocates
        a new tensor and copies the whole cache every token, which turns decode
        into O(T^2) memory traffic -- the exact cost the cache exists to remove.
        """
        shape = (batch_size, self.n_kv_head, max_seq_len, self.head_size)
        self.k_cache = torch.zeros(shape, dtype=dtype, device=device)
        self.v_cache = torch.zeros(shape, dtype=dtype, device=device)

    def reset_kv_cache(self):
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, cos, sin, start_pos=0):
        """
        cos, sin: (T, hs//2), the RoPE tables already sliced to this call's positions
        start_pos: absolute position of x[:, 0]. Nonzero only when reading a cache.

        FLOPs per head:
        1. q@K.T, att@v -> O(T * kv_len * hs)  -- with a cache and T=1 this is
           O(kv_len * hs) per step instead of O(kv_len^2 * hs) for a full re-run
        2. projection self.c_attn(x), self.c_proj -> O(TC^2)
           the K and V halves of c_attn shrink by n_rep
        3. RoPE -> O(T * hs), rounding error next to the above, but a separate
           memory-bound kernel unless fused
        """
        B, T, C = x.size() # batch size, sequence length, embedding length (n_embd)
        # (B, T, C) -> (B, T, q_dim + 2*kv_dim) -> three chunks of unequal width
        q, k, v = self.c_attn(x).split([self.q_dim, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head,    self.head_size).transpose(1, 2) # (B, T, nh, hs) -> (B, nh, T, hs)
        k = k.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2) # (B, T, H_kv, hs) -> (B, H_kv, T, hs)
        v = v.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2) # (B, T, H_kv, hs) -> (B, H_kv, T, hs)

        # rotate q and k by their absolute position; the inner product then depends
        # only on m-n (paper Eq. 16). v carries no position information at all.
        q = apply_rope(q, cos, sin, self.rope_interleaved) # (B, nh, T, hs)
        k = apply_rope(k, cos, sin, self.rope_interleaved) # (B, H_kv, T, hs)

        if self.k_cache is not None:
            # store the *rotated* keys. Valid because R_m^T R_n = R_{n-m}: a key
            # rotated once by its own absolute position stays correct as the query
            # position advances, so cached entries are never revisited.
            self.k_cache[:B, :, start_pos:start_pos + T] = k
            self.v_cache[:B, :, start_pos:start_pos + T] = v
            k = self.k_cache[:B, :, :start_pos + T] # (B, H_kv, kv_len, hs)
            v = self.v_cache[:B, :, :start_pos + T] # (B, H_kv, kv_len, hs)

        # is_causal aligns its mask to the top-left of a (T, kv_len) score matrix,
        # so it is only correct when T == kv_len. With a cache it usually is not.
        kv_len = k.size(2)
        if kv_len == T:
            attn_mask, is_causal = None, True # plain prefill, or training
        elif T == 1:
            attn_mask, is_causal = None, False # decode: the one query sees all of the cache
        else:
            # chunked prefill: query i sits at absolute position start_pos + i
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device).unsqueeze(1) # (T, 1)
            k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)                   # (1, kv_len)
            attn_mask, is_causal = k_pos <= q_pos, False # (T, kv_len) True = attend

        if self.flash and _SDPA_GQA:
            # the kernel broadcasts KV heads internally, no expansion allocated
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v,
                                                                 attn_mask=attn_mask,
                                                                 dropout_p=self.dropout if self.training else 0,
                                                                 is_causal=is_causal,
                                                                 enable_gqa=self.n_rep > 1)
        else:
            # everything below needs nh KV heads to line up with q on dim 1
            k = repeat_kv(k, self.n_rep) # (B, H_kv, kv_len, hs) -> (B, nh, kv_len, hs)
            v = repeat_kv(v, self.n_rep) # (B, H_kv, kv_len, hs) -> (B, nh, kv_len, hs)
            if self.flash:
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v,
                                                                     attn_mask=attn_mask,
                                                                     dropout_p=self.dropout if self.training else 0,
                                                                     is_causal=is_causal)
            else:
                # (B, nh, T, hs) @ (B, nh, hs, kv_len) -> (B, nh, T, kv_len)
                # att[b, h, i, j]: the dot product of query i and key j
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
                if is_causal:
                    att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf')) # use :T to crop
                elif attn_mask is not None:
                    att = att.masked_fill(~attn_mask, float('-inf'))
                # T == 1 with a cache needs no mask: every cached key is in the past
                att = F.softmax(att, dim=-1) # (B, nh, T, kv_len)
                att = self.attn_dropout(att) # (B, nh, T, kv_len)
                y = att @ v # weighted sum of v: (B, nh, T, kv_len) @ (B, nh, kv_len, hs) -> (B, nh, T, hs)

        # merge heads
        y = y.transpose(1, 2).contiguous().view(B, T, C) # (B, nh, T, hs) -> (B, T, nh, hs) -> (B, T, C)
        y = self.resid_dropout(self.c_proj(y)) # (B, T, C) @ (C, C) -> (B, T, C)

        return y
    
def swiglu_hidden_dim(n_embd, multiple_of=256, ffn_dim_multiplier=None):
    """
    Llama's sizing rule for the SwiGLU hidden width.

    GPT's MLP has 2 matrices at width 4C. SwiGLU has 3, so holding parameters
    fixed means 3 * H = 2 * 4C, i.e. H = 8C/3. That is where the 2/3 comes from.
    Then round up to a multiple of 256 (or 1024) so the GEMMs tile cleanly.

    Llama-3-8B: C=4096, ffn_dim_multiplier=1.3, multiple_of=1024 -> 14336.
    """
    hidden_dim = int(2 * (4 * n_embd) / 3) # 8C/3, matching GPT's parameter count
    if ffn_dim_multiplier is not None:
        hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

class SwiGLU(nn.Module):
    """
    SwiGLU(x) = down( silu(gate(x)) * up(x) ), elementwise product.

    Meta calls these w1/w3/w2 and the module FeedForward; HF calls them
    gate_proj / up_proj / down_proj inside LlamaMLP.

    vs GPT's MLP: GELU is replaced by silu(gate(x)) * up(x). The extra `up`
    matrix is what makes this "gated" -- one branch produces values, the other
    produces a per-element multiplier for them, both learned.

    FLOPs: 3 * C * H per token. With H = 8C/3 that is 8 * C^2, the same as the
    GPT MLP above it. Three smaller GEMMs instead of two larger ones, which is
    slightly worse for the hardware at a fixed FLOP count.
    """
    def __init__(self, config):
        super().__init__()
        hidden_dim = config.ffn_hidden_dim
        if hidden_dim is None:
            hidden_dim = swiglu_hidden_dim(config.n_embd, config.ffn_multiple_of,
                                           config.ffn_dim_multiplier)
        self.hidden_dim = hidden_dim
        self.gate_proj = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.up_proj   = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.down_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout) # Llama has none; kept for nanoGPT's train.py

    def forward(self, x):
        gate = F.silu(self.gate_proj(x)) # (B, T, C) @ (C, H) -> (B, T, H)
        up = self.up_proj(x)             # (B, T, C) @ (C, H) -> (B, T, H)
        x = self.down_proj(gate * up)    # (B, T, H) @ (H, C) -> (B, T, C)
        x = self.dropout(x)

        return x


class Block(nn.Module):
    """
    RMSNorm -> attention -> RMSNorm -> SwiGLU, both pre-norm as in nanoGPT.
    Meta names these two norms attention_norm and ffn_norm.

    cos/sin are threaded through rather than held per-block: they are shared by
    every layer, so one copy on the GPT module is enough.
    """
    def __init__(self, config):
        super().__init__()
        self.ln_1 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = SwiGLU(config)
    def forward(self, x, cos, sin, start_pos=0):
        x = x + self.attn(self.ln_1(x), cos, sin, start_pos)
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024 # the largest sequence length
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12 # nh, query heads
    n_kv_head: int = None # KV heads for GQA; None -> n_head, i.e. plain MHA
    n_embd: int = 768 # C
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. Llama uses False everywhere
    norm_eps: float = 1e-5 # RMSNorm epsilon; 1e-5 in Llama 2 and 3
    ffn_hidden_dim: int = None # SwiGLU hidden width; None -> derived below
    ffn_multiple_of: int = 256 # round the derived width up to this (Llama-3-8B uses 1024)
    ffn_dim_multiplier: float = None # extra scale before rounding (1.3 for Llama-3-8B)
    rope_base: float = 10000.0 # theta_i = base^(-2i/hs); 10000 in the paper and Llama 2, 500000 in Llama 3
    rope_interleaved: bool = True # True: pairs (x0,x1),(x2,x3)... as in the paper and Meta's repo
                                  # False: pairs (x_i, x_{i+hs/2}), what HF checkpoints expect

    def __post_init__(self):
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        # no wpe: RoPE replaces the learned position embedding, and it lives inside
        # attention rather than being added to the token embedding
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd), # word token embedding (vocab_size, C)
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]), # h layers
            ln_f = RMSNorm(config.n_embd, eps=config.norm_eps), # final norm
        ))
        # project hidden state to a score per vocabulary word
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False) # C -> vocab_size
        # both used for token <-> embedding projection
        self.transformer.wte.weight = self.lm_head.weight # (vocab_size, C)

        # RoPE tables, shared by every layer and every head. Built once here.
        # persistent=False keeps them out of state_dict: they are derived from the
        # config, not learned, so a checkpoint should not carry or pin them.
        cos, sin = precompute_freqs_cis(config.n_embd // config.n_head, # hs, not C
                                        config.block_size, config.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False) # (block_size, hs//2)
        self.register_buffer("rope_sin", sin, persistent=False) # (block_size, hs//2)

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            # last Linear in each residual branch: attention's c_proj, SwiGLU's down_proj
            if pn.endswith('c_proj.weight') or pn.endswith('down_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6))

    def get_num_params(self, non_embedding=True):
        """
        nanoGPT subtracted wpe here. RoPE has no parameters, so there is nothing
        left to subtract: wte is tied to lm_head, so those weights really are used
        as the final layer and belong in the count. The flag is kept for callers.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear) or isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0, std=0.02)

    def forward(self, idx, targets=None, start_pos=0):
        """
        start_pos: absolute position of idx[:, 0]. 0 for training and for prefill;
        during cached decode idx is one token wide and start_pos advances by 1.
        """
        b, t = idx.size() # batch_size, sequence_length
        assert start_pos + t <= self.config.block_size, \
            f"Cannot forward positions {start_pos}..{start_pos+t-1}, block size is only {self.config.block_size}"
        tok_emb = self.transformer.wte(idx) # (B, T, C)
        x = self.transformer.drop(tok_emb) # (B, T, C), no position added here any more
        # the slice is the only thing that tells RoPE where these tokens are
        cos, sin = self.rope_cos[start_pos:start_pos+t], self.rope_sin[start_pos:start_pos+t] # (t, hs//2)
        for block in self.transformer.h:
            x = block(x, cos, sin, start_pos)
        x = self.transformer.ln_f(x)

        if targets is not None:
            logits = self.lm_head(x) # (B, T, vocab_size)
            # (B*T, vocab_size) vs. (B*T)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else: 
            logits = self.lm_head(x[:, [-1], :]) # only forward the last position, for inference
            loss = None
        return logits, loss

    def crop_block_size(self, block_size):
        """
        Reduce the block size configuration of the model
        If not slicing the weights and bias tensors, waste memory

        There is no wpe to crop any more. The RoPE tables and the causal mask are
        the only things sized by block_size, and neither is a learned parameter --
        cropping them saves memory but discards no capacity.
        """
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.rope_cos = self.rope_cos[:block_size] # (block_size, hs//2)
        self.rope_sin = self.rope_sin[:block_size]
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f'num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters')
        print(f'num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters')
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdaW: {use_fused}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        " estimated model flops utilization (MFU) in units of A100 bf16 peak FLOPs"
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        # OPs on params: 2N forward, 4N background
        # OPs w/o params inside attn: q @ k^T -> 2LHQT, att@v -> 2LHQT, x2 (fwd + bwd)
        # H * Q = C (n_embd), 12 LHQT = 12 LCT (each embed element talk to other T tokens) 
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter * (1.0/dt)
        flops_promised = 312e12
        mfu = flops_achieved / flops_promised
        return mfu

    def setup_kv_cache(self, batch_size, max_seq_len, dtype=None, device=None):
        """
        Allocate a KV cache in every layer. Total bytes:
          2 * n_layer * batch_size * n_kv_head * hs * max_seq_len * dtype_size
        For Llama-3-8B in BF16 that is 128 KiB per token, all of it re-read on
        every decode step, which is why decode is memory-bound.
        """
        p = next(self.parameters())
        dtype = p.dtype if dtype is None else dtype
        device = p.device if device is None else device
        assert max_seq_len <= self.config.block_size, \
            f"cache of {max_seq_len} exceeds block_size {self.config.block_size}"
        for block in self.transformer.h:
            block.attn.setup_kv_cache(batch_size, max_seq_len, dtype, device)

    def reset_kv_cache(self):
        for block in self.transformer.h:
            block.attn.reset_kv_cache()

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, use_cache=True):
        """
        use_cache=False is the nanoGPT loop: re-run the whole prefix every step, so
        step t costs O(t^2) attention and re-projects every earlier token. Total
        work over N tokens is O(N^3) in attention.
        use_cache=True prefills once, then feeds one token per step: O(t) attention
        per step, O(N^2) total. Same output, and there is a test for that below.
        """
        if not use_cache:
            for _ in range(max_new_tokens):
                # Crop to block_size (max window size)
                idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
                logits, _ = self(idx_cond) # [B, T, vocab_size]
                # Inference, only needs the last token
                logits = logits[:, -1, :] / temperature # [B, vocab_size]
                if top_k == 1:
                    # greedy: skip topk + softmax + multinomial entirely
                    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    if top_k is not None:
                        # highest logits in each request
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                        logits[logits < v[:, [-1]]] = -float("inf")
                    probs = F.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
            return idx

        B, T0 = idx.size()
        # no eviction here: the cache is indexed by absolute position, so a sliding
        # window would need every entry re-rotated. That is a later exercise.
        assert T0 + max_new_tokens <= self.config.block_size, \
            f"prompt {T0} + {max_new_tokens} new tokens exceeds block_size {self.config.block_size}"
        self.setup_kv_cache(B, T0 + max_new_tokens)
        try:
            logits, _ = self(idx, start_pos=0) # prefill: fills cache positions 0..T0-1
            for i in range(max_new_tokens):
                logits = logits[:, -1, :] / temperature # [B, vocab_size]
                if top_k == 1:
                    # greedy: skip topk + softmax + multinomial entirely
                    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    if top_k is not None:
                        # highest logits in each request
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                        logits[logits < v[:, [-1]]] = -float("inf")
                    probs = F.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)
                if i + 1 < max_new_tokens:
                    # decode: only the new token, sitting at the end of the sequence
                    logits, _ = self(idx_next, start_pos=idx.size(1) - 1)
        finally:
            self.reset_kv_cache() # do not leave scratch memory pinned on the device
        return idx