---
title: 压测与性能调优
---

# 压测与性能调优

沉淀 Profiler Trace 热点拆解、显存账本核算、BLAS 离线搜优与单变量 A/B 调优复盘。

## 已收录笔记

<SectionList section="tuning" />

## 关联实测项目

- [Qwen3.8-27B on BW100 推理复测](https://github.com/mantuoluozk/qwen38-27b-BW100)（INT8 TP2，单卡 348.89 output tok/s）

## 后续选题计划

- `torch.profiler` + `rocprof` 抓帧与 Roofline 瓶颈定性
- `hipBLASLt` / `rocBLAS` 自动化离线 Shape 搜优流水线
- 长上下文 `40k / 100k` PD 分离压测指标口径与尾延迟排障
