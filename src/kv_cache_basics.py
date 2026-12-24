"""Foundational KV Cache from Scratch + Real Small-Model Speedup & GQA Memory Analysis.

Why KV Cache Exists:
In causal self-attention, generating token `t + 1` only requires the query vector `q_t` of the
newest token dotted against all historical keys `K_{0..t}` and values `V_{0..t}`:

    Attention(q_t, K_{0..t}, V_{0..t}) = softmax( q_t @ K_{0..t}^T / sqrt(d) ) @ V_{0..t}

Because causal masking prevents past tokens `0..t-1` from seeing token `t`, their `K` and `V`
vectors NEVER change! Recomputing `K_{0..t-1}` and `V_{0..t-1}` at every decode step wastes
`O(T^2)` projection & attention work. Caching them reduces each decode step from `O(T)` token
projections down to `O(1)` single-token projection — with **zero numerical approximation**.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)
import yaml


class MinimalCausalSelfAttention(nn.Module):
    """Minimal multi-head causal self-attention demonstrating exact KV Cache mechanics."""

    def __init__(self, hidden_size: int = 128, num_heads: int = 4) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward_full_no_cache(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Recomputes Q, K, V for the ENTIRE prefix `[B, L, D]` from scratch (`O(L^2)`)."""
        bsz, seq_len, _ = x_seq.shape
        q = self._split_heads(self.q_proj(x_seq))
        k = self._split_heads(self.k_proj(x_seq))
        v = self._split_heads(self.v_proj(x_seq))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=x_seq.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = (probs @ v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(out)

    def forward_with_kv_cache(
        self,
        x_step: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Prefills `[B, P, D]` once, then processes ONLY `x_step` `[B, 1, D]` per decode step!"""
        bsz, step_len, _ = x_step.shape
        q_new = self._split_heads(self.q_proj(x_step))
        k_new = self._split_heads(self.k_proj(x_step))
        v_new = self._split_heads(self.v_proj(x_step))

        if kv_cache is None:
            # Prefill phase: populate initial KV cache `[B, H, P, D_h]`
            k_all, v_all = k_new, v_new
        else:
            # Decode phase: append single token `[B, H, 1, D_h]` along sequence axis
            k_past, v_past = kv_cache
            k_all = torch.cat([k_past, k_new], dim=2)
            v_all = torch.cat([v_past, v_new], dim=2)

        scores = (q_new @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if step_len > 1:
            total_len = k_all.shape[2]
            causal_mask = torch.triu(
                torch.ones((step_len, total_len), device=x_step.device, dtype=torch.bool),
                diagonal=1 + (total_len - step_len),
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        probs = F.softmax(scores, dim=-1)
        out = (probs @ v_all).transpose(1, 2).contiguous().view(bsz, step_len, self.hidden_size)
        return self.o_proj(out), (k_all, v_all)


@torch.no_grad()
def verify_from_scratch_kv_equivalence(device: str) -> float:
    """Prove hand-written KV-cached decoding produces the EXACT same output as full recomputation."""
    torch.manual_seed(42)
    attn = MinimalCausalSelfAttention(hidden_size=128, num_heads=4).to(device).eval()
    embed = nn.Embedding(256, 128).to(device)
    head = nn.Linear(128, 256, bias=False).to(device)

    prompt_ids = torch.randint(0, 256, (2, 16), device=device)
    gen_steps = 20

    # Path A: No KV Cache (recomputes entire growing sequence every step)
    seq_no_cache = prompt_ids.clone()
    last_hidden_a = torch.empty((2, 128), device=device)
    for _ in range(gen_steps):
        h_all = attn.forward_full_no_cache(embed(seq_no_cache))
        last_hidden_a = h_all[:, -1, :]
        next_tok = head(last_hidden_a).argmax(dim=-1, keepdim=True)
        seq_no_cache = torch.cat([seq_no_cache, next_tok], dim=1)

    # Path B: With KV Cache (prefill once, then feed 1 token `[B, 1]` at a time)
    seq_cached = prompt_ids.clone()
    prefill_out, cache = attn.forward_with_kv_cache(embed(prompt_ids), kv_cache=None)
    last_hidden_b = prefill_out[:, -1, :]
    next_tok = head(last_hidden_b).argmax(dim=-1, keepdim=True)
    seq_cached = torch.cat([seq_cached, next_tok], dim=1)

    for _ in range(gen_steps - 1):
        step_out, cache = attn.forward_with_kv_cache(embed(next_tok), kv_cache=cache)
        last_hidden_b = step_out[:, -1, :]
        next_tok = head(last_hidden_b).argmax(dim=-1, keepdim=True)
        seq_cached = torch.cat([seq_cached, next_tok], dim=1)

    max_diff = float((last_hidden_a - last_hidden_b).abs().max().item())
    assert torch.equal(seq_no_cache, seq_cached), "Generated token IDs diverged!"
    assert max_diff < 1e-4, f"KV cache numerical drift too large: {max_diff}"
    return max_diff


@torch.no_grad()
def greedy_decode_hf_model(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    gen_len: int,
    use_cache: bool,
) -> tuple[torch.Tensor, float]:
    """Explicit greedy decode loop toggling `use_cache=False` vs `use_cache=True` on a CausalLM."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if not use_cache:
        seq = prompt_ids.clone()
        for _ in range(gen_len):
            logits = model(input_ids=seq, use_cache=False).logits[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
    else:
        out = model(input_ids=prompt_ids, use_cache=True)
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_tok]
        for _ in range(gen_len - 1):
            out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
        seq = torch.cat([prompt_ids] + generated, dim=1)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    return seq, elapsed_s


def compute_kv_cache_vram_formula(config: Any, seq_len: int, batch_size: int, bytes_per_elem: int) -> dict[str, float]:
    """Calculate exact KV Cache memory footprint & GQA compression ratio from model config."""
    n_layers = int(config.num_hidden_layers)
    n_q_heads = int(config.num_attention_heads)
    n_kv_heads = int(getattr(config, "num_key_value_heads", n_q_heads))
    head_dim = int(config.hidden_size) // n_q_heads

    # Formula: 2 (K & V) * layers * batch * kv_heads * seq_len * head_dim * dtype_bytes
    gqa_bytes = 2 * n_layers * batch_size * n_kv_heads * seq_len * head_dim * bytes_per_elem
    mha_bytes = 2 * n_layers * batch_size * n_q_heads * seq_len * head_dim * bytes_per_elem
    return {
        "gqa_kv_mb": gqa_bytes / (1024 ** 2),
        "standard_mha_kv_mb": mha_bytes / (1024 ** 2),
        "gqa_compression_factor": n_q_heads / n_kv_heads,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Foundational KV Cache tutorial & benchmark.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true", help="Use tiny 2-layer Qwen2 on CPU/GPU.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    max_diff = verify_from_scratch_kv_equivalence(device)
    print(f"[1/2] Hand-written Causal Self-Attention KV Cache exact equivalence verified! (max_diff={max_diff:.2e})")

    if args.synthetic_tiny:
        q_cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
        )
        model = Qwen2ForCausalLM(q_cfg).to(device=device, dtype=dtype).eval()
        prompt_ids = torch.randint(4, 500, (1, 32), device=device)
    else:
        m_cfg = cfg["model"]
        model_name = str(m_cfg["model_name_or_path"])
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=m_cfg.get("cache_dir"))
        model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=m_cfg.get("cache_dir"), torch_dtype=dtype
        ).to(device).eval()
        prompt_ids = tokenizer(cfg["kv_cache"]["prompt_text"], return_tensors="pt")["input_ids"].to(device)

    # Warmup
    _ = greedy_decode_hf_model(model, prompt_ids, gen_len=4, use_cache=True)

    rows: list[dict[str, float | int]] = []
    print("\n[2/2] Benchmarking Decode Latency: `use_cache=False` (O(T^2)) vs `use_cache=True` (O(T))")
    print("| Gen Tokens | No Cache (s) | With KV Cache (s) | Speedup | Exact Token Match |")
    print("| ---: | ---: | ---: | ---: | :---: |")

    for gen_len in cfg["kv_cache"]["gen_lengths"]:
        g_len = int(gen_len)
        seq_no, t_no = greedy_decode_hf_model(model, prompt_ids, gen_len=g_len, use_cache=False)
        seq_kv, t_kv = greedy_decode_hf_model(model, prompt_ids, gen_len=g_len, use_cache=True)
        exact_match = bool(torch.equal(seq_no, seq_kv))
        speedup = t_no / max(t_kv, 1e-9)
        print(f"| {g_len} | {t_no:.4f} | {t_kv:.4f} | **{speedup:.2f}x** | {exact_match} |")
        rows.append(
            {
                "gen_tokens": g_len,
                "no_cache_s": round(t_no, 4),
                "with_kv_cache_s": round(t_kv, 4),
                "speedup": round(speedup, 2),
            }
        )

    bytes_per = 2 if dtype in {torch.float16, torch.bfloat16} else 4
    mem_4k = compute_kv_cache_vram_formula(model.config, seq_len=4096, batch_size=1, bytes_per_elem=bytes_per)
    print(
        f"\n[KV Cache Memory Formula @ seq_len=4096, batch=1]: "
        f"GQA KV Cache = {mem_4k['gqa_kv_mb']:.2f} MB "
        f"(vs Standard MHA = {mem_4k['standard_mha_kv_mb']:.2f} MB, "
        f"GQA saves {mem_4k['gqa_compression_factor']:.1f}x KV VRAM!)"
    )

    out_path = out_dir / "kv_cache_benchmark.json"
    out_path.write_text(json.dumps({"benchmarks": rows, "kv_memory_4k": mem_4k}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
