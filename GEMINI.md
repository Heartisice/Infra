# GEMINI.md — Infra 推理与算子基础库编码规范

本仓库面向 **大模型推理与系统基础设施核心原理（KV Cache / FlashAttention / vLLM PagedAttention & Continuous Batching）的从零教学与小模型实测**。所有代码均须遵循以下准则：

## 1. 第一性原理，数学等价可验证
- 每个核心机制既要提供**手写极简原理解剖实现**（不依赖黑盒封装即可看清矩阵分块、Online Softmax 递推与页表寻址），又要与 **工业界标准实现（HuggingFace `use_cache`、PyTorch `SDPA`、`vLLM`）做严格数值对齐校验（`torch.allclose`）与定量耗时/显存对比**。

## 2. 直接暴露异常（Fail-Fast）
- **严禁编写冗余的 `try/except` 防御性样板代码**，禁止静默吞没报错。
- 关键张量形状、分块边界与物理块引用计数均使用显式 `assert` 校验。

## 3. 配置驱动，零硬编码路径
- 所有模型名称、序列长度、分块大小及输出路径统一通过 `configs/*.yaml` 或命令行参数传入，禁止硬编码本地机器路径，确保本地 CPU（`--synthetic-tiny`）与 Colab GPU 无缝运行。
