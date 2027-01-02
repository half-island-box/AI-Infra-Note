---
title: AI Infra Note (English)
description: Beginner-friendly notes on LLM training, inference, and RL infrastructure
---

[中文](index.md)

This is my personal note repository for learning AI Infra (AI Infrastructure), managed with [Obsidian](https://obsidian.md/). It covers GPU architecture, CUDA kernels, LLM architectures, distributed training, and inference optimization. It is aimed at readers with programming and systems fundamentals. The repository is actively being updated—thanks for your patience with any incomplete sections.

> See the learning roadmap in [[路线计划]] and the overview in [[AI Infra概述]].

## Before You Read

This site is a collection of my personal notes compiled while learning AI Infra from various online resources. There is no mandatory paywall or fee. If any referenced material raises copyright or attribution concerns, please feel free to reach out.

Contact: https://half-island-box.github.io/
Original Repo:  https://github.com/half-island-box/AI-Infra-Note.git

## Structure & Learning Plan

- **CS336/**: Notes on Stanford CS336—one of the best courses for building a solid foundation in LLMs and AI infrastructure.
- **GPU/**: GPU architecture and CUDA (including `CUDA/` fundamentals and kernel performance optimization).
- **LLM结构/**: Core LLM architecture (`Layers/` covering attention variants, positional encoding, normalization, and activations; `Models/` covering model implementations such as Qwen3).
- **分布式训练/**: Distributed training, including data/tensor/pipeline/3D parallelism, ZeRO, collective communication primitives, and optimizer memory overhead.
- **推理优化/**: Inference optimization, including vLLM architecture and core kernels, Continuous Batching / PagedAttention / Prefix Cache, speculative decoding, and LLM quantization.
- **Excalidraw/**: Hand-drawn diagrams of model architectures and inference pipelines.
- **集群通信/**: Modern multi-GPU cluster communication, from MPI to NCCL.

## Buy Me a Cup of Coffee

Maintaining these notes takes time—if you find them helpful, any support is greatly appreciated:

Voluntary one-time support only (just pick 1 month on Afdian):

![[afdian-[未认证]我是会比较.jpeg]]
