---
title: AI Infra Note
---

学习 AI Infra（AI 基础设施）的个人笔记仓库，基于 [Obsidian](https://obsidian.md/) 管理，内容涵盖 GPU 体系结构、CUDA 算子、大模型结构、分布式训练与推理优化等方向。

> 学习路线与计划见 [[路线计划]]，总览见 [[AI Infra概述]]。

## 目录结构

- **CS336/**：Stanford CS336 课程笔记（分词器、PyTorch 与资源核算、语言模型架构、GPU 优化、分布式训练）
- **GPU/**：GPU 体系结构与 CUDA（含 `CUDA/` 入门与 Kernel 性能优化基础）
- **LLM结构/**：大模型结构（`Layers/` Attention 变体、位置编码、归一化、激活函数；`Models/` 如 Qwen3 适配）
- **分布式训练/**：数据/张量/流水线/3D 并行、ZeRO、集合通信原语、优化器显存开销等
- **推理优化/**：vLLM 结构与核心算子、Continuous Batching / PagedAttention / Prefix Cache、投机解码（Medusa、EAGLE）、量化（SmoothQuant 等）
- **Excalidraw/**：模型结构与推理链路手绘图
