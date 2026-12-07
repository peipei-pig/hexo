---
title: "从零设计因果一维卷积"
date: 2026-12-07 08:00:06
categories:
  - 工具
tags:
  - FLA
  - Triton
  - GPU 算子
description: 从四个数字手算因果卷积与梯度，再读 Flash Linear Attention 的 Triton 前向、反向、变长分块和状态传递实现。
link: /papers/causal-conv1d/
html_source: papers/causal-conv1d/index.html
---

从滑动窗口和一个乘法出发，推导因果卷积的前向与反向，再把 Python 循环改写成 Triton 算子，对照 FLA 源码验证状态和变长分块的行为。

<!-- more -->

[阅读完整图文教程](/papers/causal-conv1d/)
