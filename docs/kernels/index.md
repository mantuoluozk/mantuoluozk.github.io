# 算子开发与微架构

本目录用于沉淀 **Triton / HIP C++ 算子实现** 与 **GPU/HCU 微架构分析** 学习笔记。

## 已发布专题直达

- [海光 DCU 微架构解析 ↗](https://mantuoluozk.github.io/dcu-microarch-guide/)
- [KernelSwift 2026 Triton 算子优化实战 ↗](https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/)

## 计划新增笔记清单

- [ ] Triton 练手 01：`Fused Add + RMSNorm + Per-Token INT8 Quant`（对应 [GLM-5.3 卡片 01](/inference/glm53-w4a8-handbook)）
- [ ] Triton 练手 02：`Fused SiLU×Mul + Per-Token INT8 Quant`（对应 [GLM-5.3 卡片 02](/inference/glm53-w4a8-handbook)）
- [ ] Triton 练手 03：稀疏专家 Persistent Kernel 拆解（对应 [GLM-5.3 卡片 07](/inference/glm53-w4a8-handbook)）
- [ ] HIP C++ 精读：`topk_v2_hybrid.cuh` 与 `megamoe` `w4a8_gemm.cu` / `w4a8_intrinsics.h`
