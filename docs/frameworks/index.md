---
title: 推理框架源码
---

# SGLang / vLLM 推理框架源码

沉淀推理引擎框架层（调度器、PD 分离、Radix Cache、投机解码、并行通信）的源码研读记录。

## 已收录笔记

<SectionList section="frameworks" />

## 后续选题计划

- SGLang PD 分离（Mooncake RDMA + Early-Send + 流式 Index-K）源码链路
- EAGLE / MTP 投机解码状态机与稀疏索引共享
- DP Attention + EP MoE 调度同步与负载均衡机制
