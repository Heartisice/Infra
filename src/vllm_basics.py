"""Foundational vLLM Concepts from Scratch: PagedAttention + Continuous Batching + Real vLLM.

Demystifies the TWO core systems breakthroughs behind vLLM (Kwon et al., SOSP 2023):

1. **PagedAttention (`MiniPagedKVCache`)**:
   Traditional serving pre-allocates contiguous `[B, max_seq_len, H, D]` KV tensors per request,
   wasting 60%+ GPU VRAM on reserved-but-unused slots and padding fragmentation.
   PagedAttention borrows OS Virtual Memory paging:
   - Splits GPU KV VRAM into fixed-size **Physical Blocks** (`block_size` tokens each).
   - Maps each request's logical sequence via a **Block Table** (`logical_block -> physical_block_id`).
   - Enables zero-copy **Prefix Block Sharing** (multiple prompts sharing the same System Prompt point
     to the exact same physical block IDs with `ref_count > 1`!).

2. **Continuous Batching / Iteration-Level Scheduling**:
   In **Static Batching**, if 3 requests generate `[10, 14, 44]` tokens, finished slots 1 & 2 sit idle
   until step 44. **Continuous Batching** evicts a request the exact step it hits EOS and immediately
   prefills a waiting request from the queue into the freed slot at the very next iteration!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)
import yaml


class MiniPagedKVCache:
    """Minimal OS-style PagedAttention physical block allocator, page table, and attention kernel."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        device: str = "cpu",
    ) -> None:
        assert num_blocks >= 2 and block_size >= 1
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device

        # Non-contiguous global physical KV memory pool: `[num_blocks, block_size, H, D]`
        self.k_pool = torch.zeros((num_blocks, block_size, num_heads, head_dim), device=device)
        self.v_pool = torch.zeros((num_blocks, block_size, num_heads, head_dim), device=device)
        self.free_blocks: list[int] = list(range(num_blocks))
        self.ref_counts: dict[int, int] = {b: 0 for b in range(num_blocks)}

        # Per-request logical-to-physical page tables & token lengths
        self.block_tables: dict[str, list[int]] = {}
        self.seq_lens: dict[str, int] = {}

    def _alloc_block(self) -> int:
        assert self.free_blocks, "Out of physical KV blocks!"
        bid = self.free_blocks.pop(0)
        self.ref_counts[bid] = 1
        return bid

    def register_request(self, req_id: str, shared_prefix_from: str | None = None, shared_tokens: int = 0) -> None:
        """Register a request, optionally zero-copy sharing full prefix physical blocks (`Copy-on-Write`)."""
        assert req_id not in self.block_tables
        if shared_prefix_from is None:
            self.block_tables[req_id] = []
            self.seq_lens[req_id] = 0
            return

        assert shared_tokens % self.block_size == 0, "Shared prefix must align to block_size for demo"
        num_shared_blocks = shared_tokens // self.block_size
        src_blocks = self.block_tables[shared_prefix_from][:num_shared_blocks]
        for bid in src_blocks:
            self.ref_counts[bid] += 1
        self.block_tables[req_id] = list(src_blocks)
        self.seq_lens[req_id] = shared_tokens

    def append_token_kv(self, req_id: str, k_tok: torch.Tensor, v_tok: torch.Tensor) -> None:
        """Append 1 token's `k_tok, v_tok` (`[H, D]`) into `req_id`'s paged physical blocks."""
        assert k_tok.shape == (self.num_heads, self.head_dim)
        cur_len = self.seq_lens[req_id]
        offset_in_block = cur_len % self.block_size

        if offset_in_block == 0:
            new_bid = self._alloc_block()
            self.block_tables[req_id].append(new_bid)
        else:
            # Copy-on-Write if writing into a shared physical block (`ref_count > 1`)
            tail_bid = self.block_tables[req_id][-1]
            if self.ref_counts[tail_bid] > 1:
                self.ref_counts[tail_bid] -= 1
                cow_bid = self._alloc_block()
                self.k_pool[cow_bid].copy_(self.k_pool[tail_bid])
                self.v_pool[cow_bid].copy_(self.v_pool[tail_bid])
                self.block_tables[req_id][-1] = cow_bid

        phys_bid = self.block_tables[req_id][-1]
        self.k_pool[phys_bid, offset_in_block].copy_(k_tok)
        self.v_pool[phys_bid, offset_in_block].copy_(v_tok)
        self.seq_lens[req_id] = cur_len + 1

    def free_request(self, req_id: str) -> None:
        """Decrement block reference counts and return 0-ref blocks back to `free_blocks`."""
        for bid in self.block_tables.pop(req_id):
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self.free_blocks.append(bid)
        self.seq_lens.pop(req_id)

    def paged_attention_query(self, req_id: str, q_tok: torch.Tensor) -> torch.Tensor:
        """Compute exact single-token attention `[H, D]` by gathering non-contiguous physical blocks."""
        total_len = self.seq_lens[req_id]
        table = self.block_tables[req_id]
        assert total_len > 0 and q_tok.shape == (self.num_heads, self.head_dim)

        # Gather `[num_mapped_blocks, block_size, H, D]` -> flatten -> trim valid `total_len`
        k_gathered = self.k_pool[table].reshape(-1, self.num_heads, self.head_dim)[:total_len]
        v_gathered = self.v_pool[table].reshape(-1, self.num_heads, self.head_dim)[:total_len]

        # Compute attention per head: q `[H, 1, D]`, k `[H, L, D]`, v `[H, L, D]`
        q_h = q_tok.unsqueeze(1)
        k_h = k_gathered.permute(1, 0, 2)
        v_h = v_gathered.permute(1, 0, 2)

        scores = (q_h @ k_h.transpose(-2, -1)) / math.sqrt(self.head_dim)
        probs = torch.softmax(scores, dim=-1)
        return (probs @ v_h).squeeze(1)


def verify_paged_attention_and_prefix_sharing(cfg_vllm: dict[str, int], device: str) -> dict[str, float | int]:
    """Verify non-contiguous PagedAttention + Prefix Block Sharing matches contiguous KV attention."""
    torch.manual_seed(42)
    block_size = int(cfg_vllm["block_size"])
    num_blocks = int(cfg_vllm["num_physical_blocks"])
    n_heads = int(cfg_vllm["num_heads"])
    head_dim = int(cfg_vllm["head_dim"])

    pager = MiniPagedKVCache(num_blocks, block_size, n_heads, head_dim, device=device)

    # 8-token shared system prompt + 5 unique tokens for Req-A, 7 unique tokens for Req-B
    prefix_len = block_size * 2
    k_prefix = torch.randn(prefix_len, n_heads, head_dim, device=device)
    v_prefix = torch.randn(prefix_len, n_heads, head_dim, device=device)

    pager.register_request("req_A")
    for t in range(prefix_len):
        pager.append_token_kv("req_A", k_prefix[t], v_prefix[t])

    # Req-B zero-copy shares Req-A's 2 physical prefix blocks!
    pager.register_request("req_B", shared_prefix_from="req_A", shared_tokens=prefix_len)
    shared_block_refs = [pager.ref_counts[b] for b in pager.block_tables["req_A"]]
    assert all(r == 2 for r in shared_block_refs), "Prefix blocks should have ref_count == 2"

    k_b_extra = torch.randn(7, n_heads, head_dim, device=device)
    v_b_extra = torch.randn(7, n_heads, head_dim, device=device)
    for t in range(7):
        pager.append_token_kv("req_B", k_b_extra[t], v_b_extra[t])

    q_test = torch.randn(n_heads, head_dim, device=device)
    out_paged = pager.paged_attention_query("req_B", q_test)

    # Compare against standard contiguous `[prefix + 7, H, D]` attention
    k_contig = torch.cat([k_prefix, k_b_extra], dim=0).permute(1, 0, 2)
    v_contig = torch.cat([v_prefix, v_b_extra], dim=0).permute(1, 0, 2)
    scores_ref = (q_test.unsqueeze(1) @ k_contig.transpose(-2, -1)) / math.sqrt(head_dim)
    out_contig = (torch.softmax(scores_ref, dim=-1) @ v_contig).squeeze(1)

    max_diff = float((out_paged - out_contig).abs().max().item())
    assert max_diff < 1e-5, f"PagedAttention numerical mismatch: {max_diff}"

    blocks_used_with_sharing = num_blocks - len(pager.free_blocks)
    blocks_without_sharing = math.ceil((prefix_len + 0) / block_size) + math.ceil((prefix_len + 7) / block_size)
    pager.free_request("req_A")
    pager.free_request("req_B")
    assert len(pager.free_blocks) == num_blocks, "Memory leak: all freed blocks must return to pool!"

    return {
        "max_abs_diff": max_diff,
        "blocks_used_with_prefix_sharing": blocks_used_with_sharing,
        "blocks_needed_without_sharing": blocks_without_sharing,
    }


@torch.no_grad()
def compare_static_vs_continuous_batching(
    model: torch.nn.Module,
    target_lengths: list[int],
    max_slots: int,
    device: str,
) -> dict[str, float | int]:
    """Compare Static Batching vs Iteration-Level Continuous Batching on a small CausalLM."""
    total_tokens = sum(target_lengths)
    prompt_len = 8

    # --- 1. Static Batching: processes fixed waves of `max_slots`; short requests wait for longest ---
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    static_total_slot_steps = 0
    static_active_slot_steps = 0

    for wave_start in range(0, len(target_lengths), max_slots):
        wave = target_lengths[wave_start : wave_start + max_slots]
        b_wave = len(wave)
        wave_max_gen = max(wave)
        prompts = torch.randint(4, 200, (b_wave, prompt_len), device=device)

        out = model(input_ids=prompts, use_cache=True)
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for step in range(1, wave_max_gen):
            out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        static_total_slot_steps += b_wave * wave_max_gen
        static_active_slot_steps += sum(wave)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    static_s = time.perf_counter() - t0

    # --- 2. Continuous Batching: iteration-level scheduler refills any finished slot immediately ---
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    queue = list(target_lengths)
    # Each active slot holds `(remaining_tokens, past_key_values, next_token)`
    active_slots: list[tuple[int, object, torch.Tensor]] = []
    cont_total_slot_steps = 0
    cont_active_slot_steps = 0

    while queue or active_slots:
        # Immediately prefill waiting requests into any empty concurrency slots!
        while len(active_slots) < max_slots and queue:
            req_target = queue.pop(0)
            p_ids = torch.randint(4, 200, (1, prompt_len), device=device)
            out = model(input_ids=p_ids, use_cache=True)
            next_t = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if req_target > 1:
                active_slots.append((req_target - 1, out.past_key_values, next_t))
            cont_total_slot_steps += 1
            cont_active_slot_steps += 1

        if not active_slots:
            break

        # Step active slots 1 token forward and immediately evict completed requests
        next_active: list[tuple[int, object, torch.Tensor]] = []
        for rem, kv, tok in active_slots:
            out = model(input_ids=tok, past_key_values=kv, use_cache=True)
            nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cont_total_slot_steps += 1
            cont_active_slot_steps += 1
            if rem - 1 > 0:
                next_active.append((rem - 1, out.past_key_values, nt))
        active_slots = next_active

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    cont_s = time.perf_counter() - t1

    return {
        "total_generated_tokens": total_tokens,
        "static_slot_utilization": round(static_active_slot_steps / max(static_total_slot_steps, 1), 4),
        "continuous_slot_utilization": round(cont_active_slot_steps / max(cont_total_slot_steps, 1), 4),
        "static_wasted_decode_steps": static_total_slot_steps - static_active_slot_steps,
        "continuous_wasted_decode_steps": cont_total_slot_steps - cont_active_slot_steps,
        "static_elapsed_s": round(static_s, 4),
        "continuous_elapsed_s": round(cont_s, 4),
    }


def run_real_vllm_demo(model_name: str, cache_dir: str | None, gpu_util: float) -> dict[str, float]:
    """Run real `vllm.LLM` engine on Colab Linux GPU with PagedAttention + Continuous Batching."""
    from vllm import LLM, SamplingParams

    shared_sys = (
        "You are an AI systems tutor explaining GPU memory management, KV caching, "
        "FlashAttention SRAM tiling, and PagedAttention block tables concisely.\n"
    )
    prompts = [f"{shared_sys}Question {i + 1}: Why is batching important for LLM decode?" for i in range(16)]
    llm = LLM(
        model=model_name,
        download_dir=cache_dir,
        enable_prefix_caching=True,
        gpu_memory_utilization=gpu_util,
        max_model_len=512,
    )
    params = SamplingParams(temperature=0.7, max_tokens=64)
    _ = llm.generate(prompts[:2], params, use_tqdm=False)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    num_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    return {
        "num_prompts": 16,
        "generated_tokens": num_toks,
        "elapsed_s": round(elapsed, 4),
        "throughput_tok_per_s": round(num_toks / elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Foundational vLLM PagedAttention & Continuous Batching.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true", help="Use tiny 2-layer Qwen2 model.")
    parser.add_argument("--run-real-vllm", action="store_true", help="Also benchmark real vllm.LLM on Linux GPU.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    v_cfg = cfg["vllm_basics"]
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    paged_res = verify_paged_attention_and_prefix_sharing(v_cfg, device=device)
    print(
        f"[1/2] Mini-PagedAttention & Zero-Copy Prefix Block Sharing verified! "
        f"(max_diff={paged_res['max_abs_diff']:.2e}, physical blocks used: "
        f"{paged_res['blocks_used_with_prefix_sharing']} vs {paged_res['blocks_needed_without_sharing']} without sharing)"
    )

    if args.synthetic_tiny:
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
            )
        ).to(device=device, dtype=dtype).eval()
    else:
        m_cfg = cfg["model"]
        model = AutoModelForCausalLM.from_pretrained(
            str(m_cfg["model_name_or_path"]),
            cache_dir=m_cfg.get("cache_dir"),
            torch_dtype=dtype,
        ).to(device).eval()

    cb_res = compare_static_vs_continuous_batching(
        model=model,
        target_lengths=[int(x) for x in v_cfg["request_target_lengths"]],
        max_slots=int(v_cfg["max_active_slots"]),
        device=device,
    )
    print(
        f"[2/2] Static vs Continuous Batching (lengths={v_cfg['request_target_lengths']}, slots={v_cfg['max_active_slots']}):\n"
        f"      - Static Batching    : Slot Utilization = {cb_res['static_slot_utilization']:.1%} "
        f"(Wasted idle slot-steps = {cb_res['static_wasted_decode_steps']})\n"
        f"      - Continuous Batching: Slot Utilization = {cb_res['continuous_slot_utilization']:.1%} "
        f"(Wasted idle slot-steps = {cb_res['continuous_wasted_decode_steps']})"
    )

    summary: dict[str, object] = {"paged_attention": paged_res, "continuous_batching": cb_res}
    if args.run_real_vllm:
        assert torch.cuda.is_available(), "--run-real-vllm requires a Linux CUDA GPU."
        real_res = run_real_vllm_demo(
            str(cfg["model"]["model_name_or_path"]),
            cfg["model"].get("cache_dir"),
            float(v_cfg["gpu_memory_utilization"]),
        )
        print(
            f"[Real vLLM Engine] 16 prompts -> {real_res['generated_tokens']} tokens in "
            f"{real_res['elapsed_s']}s ({real_res['throughput_tok_per_s']} tok/s)"
        )
        summary["real_vllm"] = real_res

    out_path = out_dir / "vllm_basics_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
