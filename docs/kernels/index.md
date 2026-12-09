---
title: 算子开发与微架构
---

# 算子开发与微架构

沉淀 Triton 融合算子实现、HIP C++ 底层内核拆解与 GPU/DCU 微架构分析。

## 已收录笔记

<SectionList section="kernels" />

## 独立专题与代码仓库

- [DCU 微架构指南](https://mantuoluozk.github.io/dcu-microarch-guide/)（独立专题站与 HIP 微基准实验）
- [KernelSwift Triton 算子实战](https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/)
- [Persistent LSTM (HIP)](https://github.com/mantuoluozk/persistent_lstm_hip)

## 后续选题计划

- Triton 融合算子：`Fused Add + RMSNorm + Per-Token INT8 Quant`
- Triton 融合算子：`Fused SiLU×Mul + Per-Token INT8 Quant`
- 稀疏专家 Persistent Kernel 拆解
- HIP C++ 源码精读：`topk_v2_hybrid.cuh` 与 `w4a8_gemm.cu`
