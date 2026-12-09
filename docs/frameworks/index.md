# SGLang / vLLM 推理框架源码笔记

本目录用于沉淀推理引擎框架层（调度器、PD 分离、Radix Cache、投机解码、并行通信）的源码研读记录。

## 关联专题

- [GLM-5.3 W4A8 20 卡全栈优化手册](/inference/glm53-w4a8-handbook)（内含 SGLang 上游与海光 `sglang-das` 核心源码入口对照）

## 计划新增笔记清单

- [ ] SGLang PD 分离（Mooncake RDMA + Early-Send + 流式 Index-K）源码链路
- [ ] EAGLE / MTP 投机解码 `eagle_worker_v2.py` 状态机与 `IndexTopKShareState`
- [ ] DP Attention + EP MoE 调度同步（`dp_attn.py`）与负载均衡机制
