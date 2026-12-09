---
layout: home

hero:
  name: mantuoluozk
  text: 大模型全栈推理与 GPU 性能工程
  tagline: 从海光 DCU/HCU 微架构、Triton/HIP 算子、低比特量化到推理框架与 PD 分离调优的工程实战沉淀
  actions:
    - theme: brand
      text: GLM-5.3 W4A8 20 卡优化手册
      link: /inference/glm53-w4a8-handbook
    - theme: alt
      text: 海光模型量化笔记
      link: /quantization/one-click-quant
    - theme: alt
      text: DCU 微架构指南 ↗
      link: https://mantuoluozk.github.io/dcu-microarch-guide/
      target: _blank

features:
  - title: 全栈推理优化（20 张卡片）
    details: 基于 GLM-5.3 W4A8 PD 分离实测，覆盖算子融合、稀疏索引共享、PD 流水线、DP 调度、显存精算、双库 BLAS 搜优与 W4A8 分组 GEMM，每张卡均附源码入口与来源归属。
    link: /inference/glm53-w4a8-handbook
  - title: 模型量化与交互式架构图
    details: 整合海光 one-click-quant 全套量化笔记：从零讲解权重/激活/KV 量化原理、7 大主流开源模型族混合精度选层实战，并内置可交互模型量化架构图。
    link: /quantization/one-click-quant
  - title: 海光 DCU 微架构指南 ↗
    details: 独立维护的系统性微架构专题站：覆盖计算单元、访存层次、Warp 调度、性能建模与配套 HIP 微基准实验。
    link: https://mantuoluozk.github.io/dcu-microarch-guide/
  - title: 算子开发、框架源码与调优
    details: 持续记录 Triton / HIP 算子实践、SGLang / vLLM 框架源码拆解与压测复盘，支持全局本地中文检索。
    link: /kernels/
---

<div class="home-overview">

## 在线专题与代码项目

| 方向 | 项目 / 站点 | 简介 |
| --- | --- | --- |
| **全栈推理优化** | [GLM-5.3 W4A8 20 卡全栈优化手册](/inference/glm53-w4a8-handbook) | 涵盖 PD 分离启动脚本、20 张全栈优化卡片、算子库源码定位与上游来源归属 |
| **大模型量化** | [海光 one-click-quant 架构与量化笔记](/quantization/one-click-quant) | 零基础量化原理、7 大模型族混合精度实战与 [独立全屏交互架构图 ↗](/quantization/architecture/index.html) |
| **硬件微架构** | [DCU 微架构指南 ↗](https://mantuoluozk.github.io/dcu-microarch-guide/) · [源码 ↗](https://github.com/mantuoluozk/dcu-microarch-guide) | 海光 DCU 计算、访存、调度、性能建模解析与 HIP 微基准实验 |
| **推理部署实测** | [Qwen3.8-27B on BW100 ↗](https://github.com/mantuoluozk/qwen38-27b-BW100) | SGLang IFB / TP2 INT8 推理优化与复测记录（单卡 348.89 output tok/s） |
| **Triton 算子** | [KernelSwift ↗](https://github.com/mantuoluozk/kernelswift-2026-triton-kernels) · [在线文档 ↗](https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/) | Triton 算子竞赛实现与融合优化实践 |
| **HIP 算子** | [Persistent LSTM ↗](https://github.com/mantuoluozk/persistent_lstm_hip) | 基于 HIP 的持久化 LSTM 算子实现 |

## 开源贡献

- [HYGON-AI/one-click-quant #38](https://github.com/HYGON-AI/one-click-quant/pull/38) · 修复 GLM-5.3 INT4 转换时的 FP8 尾块缩放，已合并。
- AISBench [#578](https://github.com/AISBench/benchmark/pull/578) · [#581](https://github.com/AISBench/benchmark/pull/581) · 修复判题逻辑和二进制输出捕获。
- [LiveCodeBench #161](https://github.com/LiveCodeBench/LiveCodeBench/pull/161) · 修复判题器的二进制输入输出处理。
- [TensorRTX #1202](https://github.com/wang-xinyu/tensorrtx/pull/1202) · 增加 YOLOP 的 TensorRT 8 支持，已合并。

</div>
