"""Foundational FlashAttention-2 Tiling & Online Softmax Rescaling from Scratch.

Why Standard Attention Hits a Memory Wall:
Standard attention computes `S = Q @ K^T / sqrt(d)` (`[B, H, N, N]`) and writes `S` and `P = softmax(S)`
to slow GPU HBM (`O(N^2)` memory & bandwidth).

How FlashAttention Solves It (`O(N)` Memory, Exact Same Math!):
FlashAttention tiles `Q` into blocks `Q_i` (`[B_r, d]`) and `K, V` into blocks `K_j, V_j` (`[B_c, d]`)
inside fast on-chip SRAM, using **Online Softmax** to update the running row-maximum `m_i`, running
denominator `l_i`, and output accumulator `O_i` in a single pass WITHOUT ever storing `[N, N]`:

    m_new = max(m_old, rowmax(S_ij))
    alpha = exp(m_old - m_new)
    P_ij  = exp(S_ij - m_new)
    l_new = alpha * l_old + rowsum(P_ij)
    O_new = alpha * O_old + P_ij @ V_j

At the end of the inner loop over `j`, `O_i = O_new / l_new` equals exact softmax attention!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import yaml


def naive_standard_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """Materializes the full `[B, H, N, N]` score & probability matrices in memory (`O(N^2)`)."""
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    if causal:
        mask = torch.triu(
            torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores.to(torch.float32), dim=-1).to(q.dtype)
    return probs @ v


def tiled_flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_q: int = 64,
    block_kv: int = 64,
    causal: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch implementation of FlashAttention-2 Tiling + Online Softmax (`O(N)` memory).

    Peak intermediate score memory is bounded by `[B, H, block_q, block_kv]` instead of `[B, H, N, N]`,
    and causal blocks strictly above the diagonal (`k_start > q_end - 1`) are skipped completely!
    """
    assert q.ndim == 4 and q.shape == k.shape == v.shape
    bsz, n_heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty_like(q, dtype=torch.float32)

    for q_start in range(0, seq_len, block_q):
        q_end = min(q_start + block_q, seq_len)
        br = q_end - q_start
        q_tile = q[:, :, q_start:q_end, :].to(torch.float32)  # [B, H, B_r, D]

        # On-chip SRAM running accumulators per Q-tile: row-max m_i, sum-exp l_i, unnormalized output o_i
        m_i = torch.full((bsz, n_heads, br, 1), float("-inf"), device=q.device, dtype=torch.float32)
        l_i = torch.zeros((bsz, n_heads, br, 1), device=q.device, dtype=torch.float32)
        o_i = torch.zeros((bsz, n_heads, br, head_dim), device=q.device, dtype=torch.float32)

        # FlashAttention-2 causal block skipping: stop inner loop as soon as k_start >= q_end
        kv_limit = q_end if causal else seq_len
        for k_start in range(0, kv_limit, block_kv):
            k_end = min(k_start + block_kv, seq_len)
            k_tile = k[:, :, k_start:k_end, :].to(torch.float32)  # [B, H, B_c, D]
            v_tile = v[:, :, k_start:k_end, :].to(torch.float32)  # [B, H, B_c, D]

            # Tile attention scores `[B, H, B_r, B_c]`
            s_ij = (q_tile @ k_tile.transpose(-2, -1)) * scale

            # Apply intra-tile causal mask ONLY on diagonal tiles where `k_end - 1 > q_start`
            if causal and (k_end - 1 > q_start):
                q_pos = torch.arange(q_start, q_end, device=q.device).unsqueeze(1)
                k_pos = torch.arange(k_start, k_end, device=q.device).unsqueeze(0)
                s_ij = s_ij.masked_fill(k_pos > q_pos, float("-inf"))

            # Online Softmax rescaling update
            tile_max = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, tile_max)
            alpha = torch.exp(m_i - m_new)
            p_tilde = torch.exp(s_ij - m_new)

            l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
            o_i = alpha * o_i + (p_tilde @ v_tile)
            m_i = m_new

        # Final deferred normalization (FlashAttention-2 moves division outside the inner loop!)
        out[:, :, q_start:q_end, :] = o_i / l_i

    return out.to(q.dtype)


@torch.no_grad()
def profile_fn(fn, *args, repeats: int = 5) -> tuple[torch.Tensor, float, float]:
    """Return `(output, mean_latency_ms, peak_vram_mb)`."""
    has_cuda = torch.cuda.is_available()
    _ = fn(*args)
    if has_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    res = None
    for _ in range(repeats):
        res = fn(*args)
    if has_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if has_cuda else 0.0
    assert res is not None
    return res, elapsed_ms, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser(description="Foundational FlashAttention tiling tutorial & benchmark.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    fa_cfg = cfg["flash_attention"]
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    bsz = int(fa_cfg["batch_size"])
    n_heads = int(fa_cfg["num_heads"])
    head_dim = int(fa_cfg["head_dim"])
    block_q = int(fa_cfg["block_q"])
    block_kv = int(fa_cfg["block_kv"])
    causal = bool(fa_cfg["causal"])

    print(
        f"=== FlashAttention-2 Tiling & Online Softmax Verification (device={device}, dtype={dtype}) ==="
    )
    print(
        "| Seq Len | Naive O(N^2) (ms / MB) | Hand-Written Tiled Online-Softmax | PyTorch Native Flash SDPA (ms / MB) |"
    )
    print("| ---: | ---: | :---: | ---: |")

    records: list[dict[str, float | int]] = []
    torch.manual_seed(42)
    for seq_len in fa_cfg["seq_lengths"]:
        n = int(seq_len)
        q = torch.randn(bsz, n_heads, n, head_dim, device=device, dtype=dtype)
        k = torch.randn(bsz, n_heads, n, head_dim, device=device, dtype=dtype)
        v = torch.randn(bsz, n_heads, n, head_dim, device=device, dtype=dtype)

        out_naive, ms_naive, mb_naive = profile_fn(naive_standard_attention, q, k, v, causal)
        out_tiled = tiled_flash_attention_forward(
            q, k, v, block_q=block_q, block_kv=block_kv, causal=causal
        )
        out_sdpa, ms_sdpa, mb_sdpa = profile_fn(
            lambda qq, kk, vv, cc: F.scaled_dot_product_attention(qq, kk, vv, is_causal=cc),
            q,
            k,
            v,
            causal,
        )

        diff_tiled = float((out_naive.to(torch.float32) - out_tiled.to(torch.float32)).abs().max().item())
        diff_sdpa = float((out_naive.to(torch.float32) - out_sdpa.to(torch.float32)).abs().max().item())
        tol = 5e-3 if dtype == torch.float16 else 1e-5
        assert diff_tiled < tol, f"Hand-written tiled FlashAttention mismatch: {diff_tiled}"
        assert diff_sdpa < tol, f"PyTorch SDPA mismatch: {diff_sdpa}"

        print(
            f"| {n} | {ms_naive:.2f} ms / {mb_naive:.1f} MB | "
            f"**Exact Match** (`max_diff={diff_tiled:.2e}`) | {ms_sdpa:.2f} ms / {mb_sdpa:.1f} MB |"
        )
        records.append(
            {
                "seq_len": n,
                "naive_ms": round(ms_naive, 3),
                "naive_peak_mb": round(mb_naive, 2),
                "sdpa_ms": round(ms_sdpa, 3),
                "sdpa_peak_mb": round(mb_sdpa, 2),
                "tiled_max_abs_diff": diff_tiled,
            }
        )

    out_path = out_dir / "flash_attention_benchmark.json"
    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"\nSaved FlashAttention benchmark results to {out_path}")


if __name__ == "__main__":
    main()
