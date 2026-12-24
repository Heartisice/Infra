# Infra — 大模型推理系统三大核心基石（KV Cache / FlashAttention / vLLM）

用**不到 500 行极简、可读、严格数学对齐的原生 PyTorch 代码**，带你从第一性原理手写并吃透现代大模型推理基础设施（LLM Inference Infra）最核心的三大技术，并在小模型 `Qwen/Qwen2.5-0.5B-Instruct` 上直接跑出加速比与显存对比。

---

## 1. 三大模块各自帮你搞懂什么核心思想？

| 模块 | 源码文件 | 传统做法的痛点 | 核心思想（代码里手写了什么） |
| :--- | :--- | :--- | :--- |
| **KV Cache** | `src/kv_cache_basics.py` | 每生成一个新词都把整句历史重新算一遍 $Q, K, V$，复杂度 $O(T^2)$。 | 因果掩码下历史词的 $K, V$ 永远不变！手写 `Prefill + 单 Token Decode` 缓存追加，验证**零精度损失**，并推导 **GQA（分组查询注意力）** 省 7 倍 KV 显存公式。 |
| **FlashAttention** | `src/flash_attention_basics.py` | 标准注意力把 $N \times N$ 分数矩阵写回显存（HBM），长文本瞬间爆显存。 | 手写 **SRAM 分块（Tiling）+ Online Softmax 动态最大值重缩放递推**，**全程不生成 $N \times N$ 矩阵**，并与原生 $O(N^2)$ 及 PyTorch `SDPA` 做 `1e-5` 精度校验。 |
| **vLLM 核心机制** | `src/vllm_basics.py` | 连续预分配最大长度 KV 造成 60%+ 显存碎片浪费；静态 Batch 中短句子等长句子空转。 | 1. 手写 **Mini-PagedAttention**（物理块池 + 逻辑页表 + 系统提示词物理块零拷贝共享 `Copy-on-Write`）；<br>2. 手写 **Continuous Batching** 迭代级槽位热替换，并支持 `--run-real-vllm` 调用真 vLLM 实测。 |

---

## 2. 目录结构

```text
Infra/
├── configs/
│   └── default.yaml                # Qwen2.5-0.5B 与三大实验分块/序列长度参数
├── notebooks/
│   └── colab_tutorial.ipynb        # Google Colab 一键拉取并运行全部三个实验（含真 vLLM）
├── src/
│   ├── __init__.py
│   ├── kv_cache_basics.py          # 从零手写 KV Cache + Qwen2.5 解码加速与 GQA 显存测算
│   ├── flash_attention_basics.py   # 从零手写分块 Online-Softmax 版 FlashAttention-2 前向
│   └── vllm_basics.py              # 从零手写 PagedAttention 页表 + Continuous Batching + 真 vLLM 演示
├── .gitignore
├── GEMINI.md
├── README.md
└── requirements.txt
```

---

## 3. 快速运行

### 方式 A：Google Colab GPU 完整体验（含真 `Qwen2.5-0.5B` 与真 `vLLM`）
在 Colab 中打开 `notebooks/colab_tutorial.ipynb` 依次运行单元格，或在终端执行：

```bash
pip install -r requirements.txt
pip install vllm
python -m src.kv_cache_basics        --config configs/default.yaml
python -m src.flash_attention_basics --config configs/default.yaml
python -m src.vllm_basics            --config configs/default.yaml --run-real-vllm
```

### 方式 B：本地 CPU 零下载 3 秒跑通原理验证（无需显卡、无需下载模型）

```bash
python -m src.kv_cache_basics        --config configs/default.yaml --synthetic-tiny
python -m src.flash_attention_basics --config configs/default.yaml
python -m src.vllm_basics            --config configs/default.yaml --synthetic-tiny
```
