---
title: "Transformer Attention：原理、计算过程与机制演进"
date: 2026-12-01 00:24:34
categories:
  - 推理
tags:
  - 注意力机制
  - Transformer
  - 大模型推理
description: 沿四个 Token 复算单头与多头注意力，再用图解串起因果遮罩、RoPE、GQA 和 Llama 3.1-8B 的张量形状。
link: /papers/transformer-attention/
html_source: papers/transformer-attention/index.html
---

以 `I love deep learning` 为例，复算注意力权重和输出，再对照 Llama 3.1-8B 的实现理解张量形状与显存代价。

<!-- more -->

[阅读完整图文解析](/papers/transformer-attention/)
