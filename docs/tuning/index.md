# 压测与性能调优复盘

本目录用于记录具体模型部署、Profiler Trace 热点拆解、OOM 显存账本与单变量 A/B 调优战报。

## 计划新增笔记清单

- [ ] `torch.profiler` + `rocprof` 抓帧与 Roofline 瓶颈定性实战
- [ ] `hipBLASLt` / `rocBLAS` 自动化离线 Shape 搜优流水线复现
- [ ] 长上下文 `40k / 100k` PD 分离压测指标口径与尾延迟排障清单
