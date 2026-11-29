---
title: "深入理解 PagedAttention：从 KV Cache 分页到 vLLM 推理调度"
date: 2026-11-29 11:21:36
categories:
  - 推理
tags:
  - KV Cache
  - 大模型推理
  - 注意力机制
  - vLLM
description: 从一条请求的 KV 块分配出发，解释 PagedAttention 的块表寻址、分块 Softmax、写时复制，以及 vLLM 如何用更高的显存利用率扩大可运行的 batch。
link: /papers/pagedattention/
html_source: papers/pagedattention/index.html
---

沿一次 prefill 和逐 token 解码，手算 KV 写入槽位与分块注意力，再看 GPU 访存、写时复制和张量并行。最后结合论文实验，分析为什么单次注意力内核有额外开销，服务却能在相近延迟下承载更多请求。

<!-- more -->

[阅读完整图文解析](/papers/pagedattention/)
