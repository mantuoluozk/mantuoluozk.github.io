---
title: 项目与开源贡献
outline: [2, 3]
---

# 项目与开源贡献

本页集中归档独立维护的代码仓库、专题站点与开源社区 PR；日常学习与工程复盘文章统一收录在 [笔记首页](/)。

## 独立专题站

| 专题 | 在线地址 | 代码仓库 | 简介 |
| --- | --- | --- | --- |
| **DCU 微架构指南** | [在线阅读](https://mantuoluozk.github.io/dcu-microarch-guide/) | [dcu-microarch-guide](https://github.com/mantuoluozk/dcu-microarch-guide) | 海光 DCU 计算、访存、调度、性能建模解析与 HIP 微基准实验 |
| **KernelSwift Triton 算子** | [在线文档](https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/) | [kernelswift-2026-triton-kernels](https://github.com/mantuoluozk/kernelswift-2026-triton-kernels) | Triton 算子竞赛实现与融合优化实践 |

## 代码与实测项目

| 项目 | 仓库 | 简介 |
| --- | --- | --- |
| **Qwen3.8-27B on BW100** | [qwen38-27b-BW100](https://github.com/mantuoluozk/qwen38-27b-BW100) | SGLang IFB / TP2 INT8 推理优化与复测记录（4K 输入 / 1K 输出，并发 27，单卡 348.89 output tok/s） |
| **Persistent LSTM (HIP)** | [persistent_lstm_hip](https://github.com/mantuoluozk/persistent_lstm_hip) | 基于 HIP C++ 的持久化 LSTM 算子实现 |

## 开源社区 PR

- **[HYGON-AI/one-click-quant #38](https://github.com/HYGON-AI/one-click-quant/pull/38)**：修复 GLM-5.3 INT4 转换时的 FP8 尾块缩放（已合并）。
- **AISBench [#578](https://github.com/AISBench/benchmark/pull/578) / [#581](https://github.com/AISBench/benchmark/pull/581)**：修正 LiveCodeBench v6 判题逻辑并补充二进制输出捕获。
- **[LiveCodeBench #161](https://github.com/LiveCodeBench/LiveCodeBench/pull/161)**：修复代码生成判题器的二进制标准输入/输出处理。
- **[TensorRTX #1202](https://github.com/wang-xinyu/tensorrtx/pull/1202)**：增加 YOLOP 的 TensorRT 8 支持（已合并）。

查看全部公开 PR：[GitHub Public PRs](https://github.com/pulls?q=is%3Apr+author%3Amantuoluozk+is%3Apublic)
