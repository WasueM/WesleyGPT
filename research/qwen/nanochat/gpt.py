# Wesley wrote this
# mine/nanochat/gpt.py plus four pieces of Qwen3.5-0.8B, each behind a switch that is off by default. With every
# switch off this is his model bit for bit (tests/test_qwen.py checks it), so a run differs from d12 only in what it turns on.

from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0, COMPUTE_DTYPE
from nanochat.optim import MuonAdamW
from nanochat.flash_attention import flash_attn

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 65536
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    attn_gate: bool = False          # a sigmoid gate on every head's output, before c_proj
    layer_pattern: str = "A"         # tiled like window_pattern: A = attention, D = Gated DeltaNet; the last layer is always A
    mtp_weight: float = 0.0          # above 0, a head that predicts token t+2 adds its loss at this weight
    swiglu: bool = False             # the MLP is silu(gate) * up instead of relu(x)^2
    zero_centred_norm: bool = False  # every RMSNorm learns a per-channel gain, stored as w and applied as (1 + w)
    rope_fraction: float = 1.0       # share of each head's dims that RoPE rotates; the rest carry no position

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

class Linear(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))

class RMSNorm(nn.Module):
    # zero-centred so weight decay pulls the gain toward 1, not toward 0 (Qwen3.5's form); off, it has no parameters at all
    def __init__(self, dim, zero_centred):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim)) if zero_centred else None

    def forward(self, x):
        x = norm(x)
        return x if self.weight is None else x * (1 + self.weight.to(x.dtype))

def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2

def layer_kinds(config):
    pattern = config.layer_pattern.upper()
    assert pattern and all(c in "AD" for c in pattern), f"Invalid layer_pattern: {pattern}. Use only A and D."
    kinds = [pattern[i % len(pattern)] for i in range(config.n_layer)]
    kinds[-1] = "A"
    return kinds

def rotary_dim(config):
    head_dim = config.n_embd // config.n_head
    dim = round(head_dim * config.rope_fraction)
    assert dim % 2 == 0 and 0 < dim <= head_dim, f"rope_fraction {config.rope_fraction} of {head_dim} dims must be an even count"
    return dim

def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = cos.shape[3]  # partial RoPE: only the first 2d dims turn, the rest pass through
    x1, x2, rest = x[..., :d], x[..., d:2 * d], x[..., 2 * d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2, rest], dim=-1)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        self.c_gate = Linear(self.n_embd, self.n_head * self.head_dim, bias=False) if config.attn_gate else None
        self.q_norm = RMSNorm(self.head_dim, config.zero_centred_norm)
        self.k_norm = RMSNorm(self.head_dim, config.zero_centred_norm)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        B, T, C = x.size()

        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = self.q_norm(q), self.k_norm(k)
        q = q * 1.2
        k = k * 1.2

        if kv_cache is None:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=kv_cache.cache_seqlens, causal=True, window_size=window_size)

            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)

        if self.c_gate is not None:
            y = y * torch.sigmoid(self.c_gate(x)).view(B, T, self.n_head, self.head_dim)
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y

def recurrent_gated_delta_rule(q, k, v, g, beta):
    """The gated delta rule one token at a time, in float32. Each head keeps a K x V memory S: it fades by e^g, then
    the value it would recall for k is moved a fraction beta of the way to v, and q reads it. Slow, but it is the
    definition that fla's kernel computes in chunks; the CPU runs this, the GPU runs fla."""
    B, T, H, K = q.shape
    dtype = v.dtype
    q, k, v, g, beta = q.float() * K**-0.5, k.float(), v.float(), g.float(), beta.float()
    S = q.new_zeros(B, H, K, v.size(-1))
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, t], S)
        S = S + k[:, t, :, :, None] * (beta[:, t, :, None] * (v[:, t] - recalled))[:, :, None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, dim=1).to(dtype)

@torch.compiler.disable  # fla's Triton kernels (and the CPU loop) stay outside the compiled graph
def gated_delta_rule(q, k, v, g, beta):
    if not q.is_cuda:
        return recurrent_gated_delta_rule(q, k, v, g, beta)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    return chunk_gated_delta_rule(q, k, v, g, beta)[0]

class GatedDeltaNet(nn.Module):
    """Qwen3.5's linear attention: a fixed-size memory per head instead of a growing KV cache. Short causal conv on
    q, k, v; L2-normed q and k; write strength beta = sigmoid(b); decay g = -exp(A_log) * softplus(a + dt_bias); the
    output is RMS-normed and gated by silu(z). Heads are as wide as d12's attention heads, so q, k, v keep their size."""
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        assert config.n_kv_head == config.n_head, "Gated DeltaNet has one memory per head; it does not share keys (GQA)"
        dim = self.n_head * self.head_dim
        self.c_q = Linear(config.n_embd, dim, bias=False)
        self.c_k = Linear(config.n_embd, dim, bias=False)
        self.c_v = Linear(config.n_embd, dim, bias=False)
        self.c_z = Linear(config.n_embd, dim, bias=False)
        self.c_b = Linear(config.n_embd, self.n_head, bias=False)
        self.c_a = Linear(config.n_embd, self.n_head, bias=False)
        self.conv = nn.Parameter(torch.empty(3 * dim, 1, 4))
        self.A_log = nn.Parameter(torch.empty(self.n_head))
        self.dt_bias = nn.Parameter(torch.empty(self.n_head))
        self.out_norm = nn.Parameter(torch.empty(self.head_dim))
        self.c_proj = Linear(dim, config.n_embd, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, self.n_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        if kv_cache is not None:
            raise NotImplementedError("Gated DeltaNet layers carry a recurrent state, not a KV cache, and generating with them is not written yet")
        B, T, C = x.size()
        H, D = self.n_head, self.head_dim

        qkv = torch.cat([self.c_q(x), self.c_k(x), self.c_v(x)], dim=-1).transpose(1, 2)
        qkv = F.silu(F.conv1d(F.pad(qkv, (self.conv.size(-1) - 1, 0)), self.conv.to(qkv.dtype), groups=qkv.size(1)))
        q, k, v = qkv.transpose(1, 2).reshape(B, T, 3, H, D).unbind(2)

        if ve is not None:
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve.view(B, T, H, D)

        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.c_b(x))
        g = -self.A_log.float().exp() * F.softplus(self.c_a(x).float() + self.dt_bias)
        y = gated_delta_rule(q.contiguous(), k.contiguous(), v.contiguous(), g, beta)
        y = norm(y) * self.out_norm.to(y.dtype) * F.silu(self.c_z(x).view(B, T, H, D))
        return self.c_proj(y.reshape(B, T, -1))

def swiglu_hidden(n_embd):
    # three matrices of width 8/3 * n_embd hold what his two of width 4 * n_embd do: 2048 at 768
    return -(-8 * n_embd // 3 // 128) * 128

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = swiglu_hidden(config.n_embd) if config.swiglu else 4 * config.n_embd
        self.c_fc = Linear(config.n_embd, hidden, bias=False)
        self.c_gate = Linear(config.n_embd, hidden, bias=False) if config.swiglu else None
        self.c_proj = Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        if self.c_gate is not None:
            x = F.silu(self.c_gate(x)) * self.c_fc(x)
        else:
            x = self.c_fc(x)
            x = F.relu(x).square()
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config, layer_idx, kind="A"):
        super().__init__()

        self.attn = CausalSelfAttention(config, layer_idx) if kind == "A" else GatedDeltaNet(config, layer_idx)
        self.mlp = MLP(config)
        self.attn_norm = RMSNorm(config.n_embd, config.zero_centred_norm)
        self.mlp_norm = RMSNorm(config.n_embd, config.zero_centred_norm)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(self.attn_norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(self.mlp_norm(x))
        return x

def mtp_targets(targets):
    """What the extra head predicts at position t: token t+2, or -1 (ignored) where there is none or token t+1 is padding."""
    ahead = F.pad(targets[:, 1:], (0, 1), value=-1)
    return ahead.masked_fill(targets < 0, -1)

class MTP(nn.Module):
    """DeepSeek-V3's multi-token prediction module: the main stack's last state at t, joined with the embedding of
    token t+1, through one more full-attention block, read out by the shared lm_head as a guess at token t+2."""
    def __init__(self, config):
        super().__init__()
        self.proj = Linear(2 * config.n_embd, config.n_embd, bias=False)
        self.block = Block(config, config.n_layer)

    def forward(self, h, next_embedding, cos_sin, window_size):
        h = self.proj(torch.cat([norm(h), norm(next_embedding)], dim=-1))
        return self.block(h, None, cos_sin, window_size, None)

class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.layer_kinds = layer_kinds(config)
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx, kind) for layer_idx, kind in enumerate(self.layer_kinds)]),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        self.mtp = MTP(config) if config.mtp_weight > 0 else None
        self.final_norm = RMSNorm(config.n_embd, config.zero_centred_norm)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, rotary_dim(config))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):

        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        blocks = [*self.transformer.h, *([self.mtp.block] if self.mtp is not None else [])]
        for block in blocks:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            if isinstance(block.attn, GatedDeltaNet):
                self._init_deltanet(block.attn, s)
            elif block.attn.c_gate is not None:
                torch.nn.init.zeros_(block.attn.c_gate.weight)  # sigmoid(0): every gate starts half open, whatever the input
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            if block.mlp.c_gate is not None:
                torch.nn.init.uniform_(block.mlp.c_gate.weight, -s * 0.4, s * 0.4)  # silu(a) * b is quadratic in scale like relu(a)^2, so his 0.4 carries over
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        if self.mtp is not None:
            torch.nn.init.uniform_(self.mtp.proj.weight, -s, s)
        for module in self.modules():
            if isinstance(module, RMSNorm) and module.weight is not None:
                torch.nn.init.zeros_(module.weight)

        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
        for i in range(n_layer):
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))

        torch.nn.init.zeros_(self.smear_lambda)
        torch.nn.init.constant_(self.backout_lambda, 0.2)
        torch.nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)

        for ve in self.value_embeds.values():
            torch.nn.init.uniform_(ve.weight, -s, s)

        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)

        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, rotary_dim(self.config))
        self.cos, self.sin = cos, sin

        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    @staticmethod
    def _init_deltanet(layer, s):
        torch.nn.init.uniform_(layer.c_z.weight, -s, s)
        torch.nn.init.zeros_(layer.c_b.weight)  # every head starts writing at beta = 1/2
        torch.nn.init.zeros_(layer.c_a.weight)  # and fading at its own rate, set by A_log and dt_bias below
        torch.nn.init.uniform_(layer.conv, -0.5, 0.5)  # PyTorch's own Conv1d init for a kernel of 4
        layer.A_log.copy_(torch.empty_like(layer.A_log).uniform_(0, 16).log())  # Qwen3.5's spread of memory lengths
        torch.nn.init.ones_(layer.dt_bias)
        torch.nn.init.ones_(layer.out_norm)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.to(COMPUTE_DTYPE), sin.to(COMPUTE_DTYPE)
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern), f"Invalid window_pattern: {pattern}. Use only S and L."
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128
        char_to_window = {
            "L": (long_window, 0),
            "S": (short_window, 0),
        }
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        attn_flops = 0
        for kind, window_size in zip(self.layer_kinds, self.window_sizes):
            if kind != "A":
                continue  # shortcut: DeltaNet's own state updates are left out, so its MFU reads a little low
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        num_flops_per_token = 6 * self.num_matmul_params() + attn_flops
        return num_flops_per_token

    def num_matmul_params(self):
        matmul_params = sum(m.weight.numel() for m in self.modules() if isinstance(m, Linear))
        return matmul_params

    def estimate_decode_flops(self, context_len):
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = sum(4 * h * q * min(context_len, window) for window, _ in self.window_sizes)
        decode_flops = 2 * self.num_matmul_params() + attn_flops
        return decode_flops

    def estimate_prefill_flops(self, num_tokens):
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        attn_flops = 0
        for window, _ in self.window_sizes:
            w = min(window, num_tokens)
            attended_tokens = w * (w + 1) // 2 + (num_tokens - w) * w
            attn_flops += 4 * h * q * attended_tokens
        prefill_flops = 2 * self.num_matmul_params() * num_tokens + attn_flops
        return prefill_flops

    def kv_bytes_per_token(self):
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        return self.config.n_layer * 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes

    def kv_read_bytes(self, context_len):
        head_dim = self.config.n_embd // self.config.n_head
        kv_dtype_bytes = COMPUTE_DTYPE.itemsize
        total = 0
        for window, _ in self.window_sizes:
            total += 2 * self.config.n_kv_head * head_dim * kv_dtype_bytes * min(context_len, window)
        return total

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        transformer_matrices = sum(p.numel() for p in self._block_params())
        scalars = self.resid_lambdas.numel() + self.x0_lambdas.numel() + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        scalars += sum(p.numel() for p in self.final_norm.parameters())
        total = wte + value_embeds + lm_head + transformer_matrices + scalars
        assert total == sum(p.numel() for p in self.parameters()), "Parameter count mismatch"
        return {
            'wte': wte,
            'value_embeds': value_embeds,
            'lm_head': lm_head,
            'transformer_matrices': transformer_matrices,
            'scalars': scalars,
            'total': total,
        }

    def _block_params(self):
        return [*self.transformer.h.parameters(), *(self.mtp.parameters() if self.mtp is not None else [])]

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, scalar_lr=0.5):
        model_dim = self.config.n_embd

        # Muon takes every matrix in the blocks, new ones included; norm gains and DeltaNet's conv, decay and output-norm
        # vectors are not matrices, so AdamW takes them
        gain_params = [m.weight for m in self.modules() if isinstance(m, RMSNorm) and m.weight is not None]
        gains = {id(p) for p in gain_params}
        matrix_params = [p for p in self._block_params() if p.ndim == 2]
        other_params = [p for p in self._block_params() if p.ndim != 2 and id(p) not in gains]
        value_embeds_params = list(self.value_embeds.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params) + len(value_embeds_params) + len(resid_params) + len(x0_params) + len(smear_params) + len(gain_params) + len(other_params)

        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")

        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind='adamw', params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind='adamw', params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind='adamw', params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        # norm gains are learned multipliers on the stream like resid_lambdas, so they get resid_lambdas' settings; the
        # decay toward w = 0 (a gain of 1) is the only thing the zero-centred form changes under Adam
        if gain_params:
            param_groups.append(dict(kind='adamw', params=gain_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05))
        if other_params:
            param_groups.append(dict(kind='adamw', params=other_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))

        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind='muon', params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay,
            ))

        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == COMPUTE_DTYPE, f"Rotary embeddings must be in {COMPUTE_DTYPE}, got {self.cos.dtype}"
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]

        x = self.transformer.wte(idx)
        x = x.to(COMPUTE_DTYPE)
        x = norm(x)

        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear

        x0 = x
        n_layer = self.config.n_layer
        backout_layer = n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        h = x
        x = self.final_norm(x)

        logits = self._logits(x)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            if self.mtp is not None and self.training:  # in eval the loss, and so val bpb, is the main head's alone
                next_embedding = self.transformer.wte(targets.clamp(min=0)).to(h.dtype)
                h2 = self.mtp(h, next_embedding, cos_sin, (self.config.sequence_len, 0))
                logits2 = self._logits(norm(h2))
                loss = loss + self.config.mtp_weight * F.cross_entropy(logits2.view(-1, logits2.size(-1)), mtp_targets(targets).view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            return logits

    def _logits(self, x):
        softcap = 15
        logits = self.lm_head(x)
        logits = logits[..., :self.config.vocab_size]
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)
        return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            logits = self.forward(ids)
            logits = logits[:, -1, :]
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
