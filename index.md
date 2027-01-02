---
title: AI Infra Note
description: 新手向的关于训推、RL Infra的学习笔记
---

[English](README_EN.md)

学习 AI Infra（AI 基础设施）的个人笔记仓库，基于 [Obsidian](https://obsidian.md/) 管理，内容涵盖 GPU 体系结构、CUDA 算子、大模型结构、分布式训练与推理优化等方向，适合有编程、系统基础的同学阅读，
正在学习和更新中，读到未完整部分尽情见谅

> 学习路线与计划见 [[路线计划]]，总览见 [[AI Infra概述]]。

## 写在最前面
本站是笔者自己在各种网络资源总学习ai infra所有相关知识的笔记库。
不存在任何强制收费行为，
同时引用的网络资源如有任何侵权打扰，随时联系我～

个人联系方式在：https://half-island-box.github.io/
笔记仓库在： https://github.com/half-island-box/AI-Infra-Note.git


## 目录结构和学习计划

- **CS336/**：Stanford CS336 课程笔记 建立对LLM和infra认知的最佳课程
- **GPU/**：GPU 体系结构与 CUDA（含 `CUDA/` 入门与 Kernel 性能优化基础）
- **LLM结构/**：基本的大模型结构（`Layers/` Attention 变体、位置编码、归一化、激活函数；`Models/` 如 Qwen3 适配）
- **分布式训练/**：数据/张量/流水线/3D 并行、ZeRO、集合通信原语、优化器显存开销等
- **推理优化/**：vLLM 结构与核心算子、Continuous Batching / PagedAttention / Prefix Cache、投机解码、大模型量化
- **Excalidraw/**：模型结构与推理链路手绘图
- 集群通信：从MPI到NCCL的现代多卡通信


## buy me a cup of coffee
创作不易，路过的客官看过来～，不胜感激您的支持：
	纯自愿一次性支持，选择 1 个月即可
![[afdian-[未认证]我是会比较.jpeg]]