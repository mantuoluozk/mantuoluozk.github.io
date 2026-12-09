---
title: GLM-5.3 W4A8 全栈推理优化学习手册
date: 2026-12-09
description: 基于 PD 分离实测拆解 20 项算子融合、稀疏索引、调度、显存与 W4A8 GEMM 优化，附源码入口与来源归属。
outline: [2, 4]
---

# GLM-5.3 W4A8 全栈推理优化学习手册（融合实战版）

> **怎么用这本手册**：每次选 1～2 张卡片，学完后在打卡表勾选，随时对照第二部分的现网 `P.sh / D.sh / router.sh` 脚本核对参数位置。遇到新模型时，可用第五部分的定位流程反查。全书 **20 张卡片**均按下面六部分统一组织：

1. **模型位置与优化目的**：先把优化放回 GLM-5.3 的模型结构或请求执行链路，点出前后模块、触发阶段，以及要解决的问题。调度、通信和运行时优化标明它们影响哪段推理。
2. **基础操作**：先说明原有操作、处理的数据和上下游关系，必要时给公式、shape 或小例子。
3. **新旧路径**：并排展示优化前后的数据流、执行步骤或调度时机。
4. **为什么快**：说明省掉了哪些计算、读写、通信或等待。有数据时注明口径和证据。
5. **通用性与适用条件**：保留 `Tier 1 / Tier 2 / Tier 3`，说明可迁移的思路和具体约束。
6. **源码与实操**：给出配置、源码入口或练习，并注明哪些结论已从源码或实测核验。

---

## 一、全局鸟瞰：4 句话先抓住 90% 的精髓

这次从旧版镜像（`v1-baseline`，`sglang 0.5.18-baseline`）升级到新版方案（`v2-opt`，`sglang 0.5.18-opt` + 本机显存/路由调优），底层的 `torch / triton / aiter / lightop / deepgemm / flash_mla` 版本其实**几乎没变**。真正把 `100k` 长上下文单步耗时从 `102.4 ms` 砍到 **`68.37 ms`（1.50× 提速）**、单 DP KV 容量扩了 **+70.2%**、`100k/1k B=16` 吞吐翻到 **2.74×** 的 20 个优化点，归根结底就干了 **4 件事**：

1. **少搬显存（模块 A，卡片 01–07）**：Decode 是典型的显存带宽受限（Memory-bound），把相邻小步骤融成一个算子或原地直写，少来回读写几遍 HBM。
2. **少干重复活（模块 B，卡片 08–09）**：投机解码的 5 个草稿位置（循环内 4 次 `draft_decode` + 1 次 `draft_extend`）不用每次重扫 100k 上下文（复用 Top-2048 索引）；Prefill 选 Top-2048 先用直方图粗筛再对极少数行精确兜底。
3. **少空等、别偏科（模块 C，卡片 10–15）**：P 端命中前缀提前发给 D、边算边传；D 端小包通信换 IPC、同步搬到 GPU、请求用 `round_robin` 均分给 8 张卡，谁都不空转也不堵车。
4. **算准显存与矩阵块（模块 D，卡片 16–20）**：挤掉白占的 4+ GB 静态缓冲区给 KV 翻倍扩容；大矩阵乘换上针对 BW1100 `gfx938` 离线搜出来的最快分块表；锁住硬件频率与 HIP 运行时开销。

```mermaid
flowchart LR
    R["Router<br/>(卡片15: round_robin + 抗熔断)"] --> P["Prefill 节点 (CP8 + EP8)<br/>卡片09: Exact TopK Hybrid<br/>卡片10: Early-Send 命中前缀<br/>卡片11: 流式传 Index-K<br/>卡片12: CP-v2 interleave"]
    P -->|"Mooncake RDMA<br/>KV + Index-K + Seed TopK"| D["Decode 节点 (DP8 + EP8 + EAGLE-5)<br/>卡片01-07: 算子融合/零拷贝/内核特化<br/>卡片08: 原生 MTP IndexShare<br/>卡片13-14: AITER VP4 + DP 调度同步<br/>卡片16-20: DeepEP 显存精算 + BLAS 选优 + HIP"]
```

### 实测收益归因（知道每张卡到底值多少钱）

| 关键指标 | 旧版基线（`v1`） | `v1 Exp 1b`（仅加 卡片 03+15+16+17） | **v2-opt 新方案（20 项全上）** | 累计提升 |
|---|---|---|---|---|
| **单 DP KV 容量** | `151,488 tok` | `222,720 tok`（+47.0%） | **`257,792 tok`**（仍余 `5.94 GB`） | **+70.2%**（100k 8→16 槽） |
| **`100k B=1/DP` 硬件步时** | `102.4 ms/step` | `93.36 ms/step`（-8.8%） | **`68.37 ms/step`**（再 -26.8%） | **-33.4%（1.50×）** |
| **`100k B=2/DP` 硬件步时** | `103.0 ms/step` | `95.20 ms/step`（-7.6%） | **`77.42 ms/step`**（再 -18.7%） | **-24.8%（1.33×）** |
| **`100k/1k B=16` 吞吐 / 输出** | `0.19` / `191.6 tok/s` | `0.43` / `442.3 tok/s` | **`0.52` / `535.2 tok/s`**（峰值 `979`） | **+174%（2.74×）** |
| **`100k/1k B=16` TPOT / TTFT P90** | `23.83 ms FAIL` / `49.9s` | `22.93 ms FAIL` / `3.46s` | **`19.08 ms PASS` / `4.19s`** | **首次全线压进 ≤20 ms，TTFT -91.6%** |
| **`40k/200` ≤20 ms 达标点** | 无（`B=1` 仅 `25.56 ms`） | `B=1` `18.24 ms` | **`B=4` `19.79 ms`（`B=8` `20.36 ms`）** | **从 0 突破至 `0.62–1.20 req/s`** |
| **`40k/200 B=32` 吞吐 / TTFT P90** | `1.90` / `10.78s` | `2.57` / `3.07s` | **`2.84`（`567 tok/s`）/ `2.91s`** | **+49.5% 吞吐，TTFT -73.1%** |
| **`200/200` ≤35 ms 达标 RPS** | `5.59`（`B=64`） | `10.12`（`B=128`） | **`10.52`（`B=128` `34.02 ms`，`B=64` `24.98 ms`）** | **+88.2% 达标吞吐** |

---

## 二、现场完整 PD 部署脚本（`v2-opt` 实测基线）

后面 20 张卡片提到的所有环境变量与启动参数，全部来自这两台 **8× 海光 BW1100（`gfx938` 96 GB）+ 8× 400G RoCEv2（`GID=3`）标准双机服务器** 上实际运行的 3 份脚本（位于 NFS 共享目录 `/workspace/glm53-pd/inf/`，运行在容器 `glm53-infer` 内）。学习卡片时可直接按变量名回到这里对照上下文。

| 角色 | 物理机 / RDMA IP | 端口 | 并行与通信架构 | 脚本路径 |
|---|---|---|---|---|
| **Prefill (P)** | `<PREFILL_MGMT_IP>` / `<PREFILL_RDMA_IP>` | 服务 `30000` / Bootstrap `8299` | `CP8 + EP8 + MegaMoE + Mooncake RDMA` | `/workspace/glm53-pd/inf/P.sh` |
| **Decode (D)** | `<DECODE_MGMT_IP>` / `<DECODE_RDMA_IP>` | 服务 `30023` / Bootstrap `8299` | `DP8 + EP8 + DeepEP low_latency + EAGLE-5 + VP4` | `/workspace/glm53-pd/inf/D.sh` |
| **Router** | `<PREFILL_MGMT_IP>` | 入口 `8000` | `sglang_router` PD 路由 + `round_robin` + 长超时抗熔断 | `/workspace/glm53-pd/inf/router.sh` |

> [!WARNING]
> **双机 8 卡 RoCEv2 环境避坑备忘**：镜像内置 `/opt/glm53/env/{prefill,decode}.sh` 是 4 卡超节点模板（`HIP_VISIBLE_DEVICES=0,1,2,3`、`shca_*`、`GID=0`、`ROCSHMEM_BACKEND=gda`、`MEGAMOE_DCU_PEER_MEMORY=fabric`、`LD_PRELOAD=/opt/hyhal/...`）。在本机 8 卡 RoCEv2 集群上**绝不能 `source` 它们**，始终使用下面适配后的 3 份脚本。

### 1. Prefill 启动脚本（`P.sh`，已补行尾卡片与辅助开关注释）

```bash
#!/usr/bin/env bash
set -euo pipefail

# GLM-5.3 W4A8 Prefill 启动脚本（适配 v2-opt 镜像 + 单机 8 卡 RoCEv2 服务器）
# 注意：不要 source /opt/glm53/env/prefill.sh（镜像内置脚本为 4 卡超节点 shca/HyHAL 模板）

host="${PREFILL_HOST:-10.0.0.1}"           # 替换为 Prefill 节点实际 RDMA IP
iface="${PREFILL_IFACE:-eth0}"             # 替换为实际 RDMA 通信网卡名
port="${PORT:-30000}"
nccl_port="${P_NCCL_PORT:-29680}"
bootstrap_port="${BOOTSTRAP_PORT:-8299}"
chunk=32768                                # [卡片 03/11] Chunked Prefill 块大小（100k 分 4 块）
mem_fraction="${MEM_FRACTION:-0.80}"       # [卡片 17] P 端静态显存配额（启动余 19.24 GB）
max_requests="${MAX_REQUESTS:-256}"
context_len="${CONTEXT_LEN:-135168}"

# === Prefix Cache (PC) 开关：按需保留其中一行 ===
# pc_args=(--disable-radix-cache)   # 关 PC（测 PC 关场景的 P 单测时用这行）
pc_args=()                          # 开 PC（测 PC 90% 场景及 D 单测时用这行）

ib_devices="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}"  # 按 ibdev2netdev 实际口填写

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY PYTHONPATH PYTHONHOME
unset SGLANG_USE_FP8_W8A8_MOE SGLANG_SIMULATE_ACC_LEN SGLANG_GLM_PREFILL_K1_INDIRECT_A

# === 设备与基础运行时 ===
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export TORCH_CPP_LOG_LEVEL=ERROR
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100        # [卡片 20] HIP 核批量发射上限
export HSA_KERNARG_POOL_SIZE=8388608       # [卡片 20] HSA 内核参数池 8 MiB
export HSA_FORCE_FINE_GRAIN_PCIE=1         # [卡片 20] 细粒度 PCIe 内存一致性
export ROC_AQL_QUEUE_SIZE=131072           # [卡片 20] AQL 硬件指令队列深度
export GPU_MAX_HW_QUEUES=5                 # [卡片 20] P 端最大硬件队列数（兼顾异步流与 RDMA）
export HIP_H2D_DISABLE_COPY_BUFFER=0       # [卡片 20] 以下 6 项：H2D/D2H 小包拷贝路径阈值
export HIP_D2H_DISABLE_COPY_BUFFER=0
export HIP_H2D_DIRECT_COPY_THRESHOLD=32768
export HIP_H2D_HSAAPI_COPY_THRESHOLD=32768
export HIP_D2H_DIRECT_COPY_THRESHOLD=512
export HIP_D2H_HSAAPI_COPY_THRESHOLD=512
export SGLANG_SET_CPU_AFFINITY=1           # [辅助] 绑定 Worker 进程 CPU 亲和性降抖动
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120

# === RCCL / ROCSHMEM / Mooncake RoCEv2 (GID=3) ===
export NCCL_SOCKET_IFNAME="$iface"
export GLOO_SOCKET_IFNAME="$iface"
export SGLANG_HOST_IP="$host"
export NCCL_IB_HCA="$ib_devices"
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export ROCSHMEM_ALLOWED_IBV_DEVICES="$ib_devices"
export ROCSHMEM_IB_GID_INDEX=3             # 单机 8 卡 RoCEv2 使用 GID=3（勿用超节点 GID=0）
export ROCSHMEM_GDR_DISABLE_XDP=0
export MC_ENABLE_DEST_DEVICE_AFFINITY=1    # [卡片 12] Mooncake 目标网卡与 HCU 亲和绑定
export MC_TE_FILTERS="$ib_devices"
export MC_ALLOWED_IBV_DEVICES="$ib_devices"
export MC_GID_INDEX=3
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1  # [卡片 12] 8 个 CP rank 全并行发 KV/Index-K（SGLang 上游）
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1  # [卡片 10] 命中前缀提前异步 RDMA 发送
export SGLANG_DISAGG_STREAM_DSA_INDEX_K=1             # [卡片 11] 随每个 KV chunk 流式发送 DSA Index-K
export ALLREDUCE_STREAM_WITH_COMPUTE=1     # [辅助] 通信库级开关：允许 AllReduce 与计算流并发

# === v2-opt Prefill CP8/EP8 MegaMoE & Exact TopK 算子优化 ===
export SGLANG_USE_LIGHTOP=1                # [卡片 01-03/07] 启用海光 LightOp 算子库总开关
export SGLANG_ROCM_USE_AITER_MOE=0         # [卡片 19] 关闭 AITER MoE，走 MegaMoE/DeepGEMM 路径
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0  # [卡片 19] 关闭旧 LightOp Marlin MoE
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1   # [卡片 19] 启用 Prefill W4A8 Contiguous HIPC 分组 GEMM
export SGLANG_USE_DEEPGEMM_MOE=1           # [卡片 19] 启用 DeepGEMM MoE 路径
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1  # [卡片 17] MoE 权重视图先连续化再 H2D 防碎片
export SGLANG_LIGHTOP_KVALLOC_KERNEL=1     # [卡片 07] 启用 LightOp GPU 页式 KV 扩展分配核
export SGLANG_KVALLOC_KERNEL=1             # [卡片 07] GPU KV 分配总开关
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1  # [卡片 04] 启用 HCU 自定义 MLA Q 拼接核
export SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK=1  # [辅助] 启用 LightOp 稀疏 Mask Top-K 后端
export SGLANG_NSA_FUSE_TOPK=1              # [辅助] 融合 Top-K 开关（新版别名为 SGLANG_DSA_FUSE_TOPK）
export SGLANG_DSA_HCU_REUSE_SORTED_TOPK=1  # [辅助] 复用已排序 Top-K 索引减少重复排序（下行为旧别名）
export SGLANG_NSA_HCU_REUSE_SORTED_TOPK=1
export SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=8  # [辅助] 限制 Prefill MQA logits 临时显存上限 8 GB（超长自动分块）
export LIGHTOP_MQA_LOGITS_BETA=1           # [辅助] 启用 LightOp MQA logits 新版 FP8 打分核
export LIGHTOP_MQA_LOGITS_BETA_FP8=1
export W8A8_SUPPORT_METHODS=3              # [辅助] W8A8 INT8 Linear 策略号（走 hipBLASLt 路径，配合卡片 18）
export SGLANG_GLM_OPT_PREFILL=1            # [辅助] 开启 GLM Prefill 阶段优化开关，关闭 Decode 优化开关
export SGLANG_GLM_OPT_DECODE=0
export SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe # [卡片 19] 指定 MegaMoE 运行时
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=32768  # [卡片 19] MegaMoE 单卡最大 token 预算（对齐 chunk）
export SGLANG_HCU_W4A8_SHARED_OVERLAP=1    # [卡片 19] Prefill Eager 下共享专家与路由专家双流重叠
export MEGAMOE_W4A8_LDS_SWIZZLE=1          # [卡片 19] W4A8 GEMM 启用无 bank-conflict 的 LDS Swizzle
export MEGAMOE_W4A8_LOCAL_SCATTER=1        # [卡片 19] MegaMoE 本地专家路由 scatter 优化
export MEGAMOE_W4A8_HOST_SYNC_ROWS=1       # [辅助] MegaMoE W4A8 路由行数宿主同步开关（默认 1）
export K3_USE_ASM_TAIL_REDUCE=0            # [辅助] 关闭 MegaMoE K3 汇编尾归约（稳态兼容）
export SGLANG_HCU_COMPACT_INDEX_BROADCAST=1  # [辅助] DSA LayerSplit 下紧致索引广播，省去物理 scratch 缓冲
export SGLANG_HCU_EXACT_TOPK_HYBRID=1      # [卡片 09] P 端开启直方图剪枝 + 精确回退 Top-2048
export SGLANG_HCU_EXACT_TOPK_VERIFY_CALLS=0  # [卡片 09] 压测时关闭额外 LightOp 对照校验
export SGLANG_ENABLE_SPEC_V2=1             # [历史兼容] 新版源码 speculative_hook.py:104 已移除该变量（保留无害）

role_args=(
  --disable-cuda-graph --disable-piecewise-cuda-graph
  --max-prefill-tokens "$chunk"
  --ep-size 8 --moe-dense-tp-size 1 --moe-a2a-backend megamoe --deepep-mode auto  # [卡片 19]
  --attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave                   # [卡片 12]
  --enable-dsa-cache-layer-split                                                  # [卡片 11]
)

# 说明：已去掉 index_share_for_mtp_iteration=false 覆写，与 D.sh 保持一致启用模型原生 True [卡片 08]
exec sglang serve \
    --model-path /models/GLM-5.3-CHANNEL-INT4-w4a8 \
    --chat-template /workspace/glm53-pd/inf/chat_template.jinja \
    --served-model-name GLM-5.3-CHANNEL-INT4-w4a8 \
    --trust-remote-code \
    --host "$host" --port "$port" \
    --dist-init-addr "$host:6000" --nccl-port "$nccl_port" \
    --nnodes 1 --node-rank 0 \
    --tp-size 8 \
    --custom-all-reduce-backend native \
    --quantization slimquant_w4a8_marlin --dtype bfloat16 \
    ${pc_args[@]+"${pc_args[@]}"} --enable-metrics \
    --context-length "$context_len" --max-running-requests "$max_requests" \
    --chunked-prefill-size "$chunk" --mem-fraction-static "$mem_fraction" \
    --page-size 64 --kv-cache-dtype fp8_e4m3 \
    --dsa-prefill-backend flashmla_sparse --dsa-decode-backend flashmla_kv \
    "${role_args[@]}" \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
    --tokenizer-worker-num 8 --enable-cache-report \
    --reasoning-parser glm45 --tool-call-parser glm47 \
    --dist-timeout 10000 --watchdog-timeout 3600 \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$bootstrap_port" \
    --disaggregation-ib-device "$ib_devices"
```

### 2. Decode 启动脚本（`D.sh`，已补行尾卡片与辅助开关注释）

```bash
#!/usr/bin/env bash
set -euo pipefail

# GLM-5.3 W4A8 Decode 启动脚本（适配 v2-opt 镜像 + 单机 8 卡 RoCEv2 服务器）
# 注意：不要 source /opt/glm53/env/decode.sh（镜像内置脚本为 4 卡超节点 shca/GDA 模板）
# 可按场景通过环境变量覆盖（如高吞吐模式）：
#   MEM_FRACTION=0.88 CG_MAX_BS=22 MAX_REQUESTS=176 DEEPEP_MAX_DISPATCH=144 ./D.sh

host="${DECODE_HOST:-10.0.0.2}"            # 替换为 Decode 节点实际 RDMA IP
iface="${DECODE_IFACE:-eth0}"              # 替换为实际 RDMA 通信网卡名
port="${PORT:-30023}"
bootstrap_port="${BOOTSTRAP_PORT:-8299}"
chunk=-1
mem_fraction="${MEM_FRACTION:-0.91}"              # [卡片 17] 静态显存配额 0.91（单 DP KV 257,792 tok，余 5.94 GB）
context_len="${CONTEXT_LEN:-135168}"
cg_max_bs="${CG_MAX_BS:-16}"                      # [卡片 16] 单 DP HIP Graph 最大批大小（16×6=96 ≤ 128）
max_requests="${MAX_REQUESTS:-128}"
deepep_max_dispatch="${DEEPEP_MAX_DISPATCH:-128}" # [卡片 16] 从 256 回调至 128，省出 4.1–4.5 GB 显存
vp_size="${VP_SIZE:-4}"                           # [卡片 13] Draft LM Head 词表并行度 4（防 VP8 卡死）

ib_devices="${IB_DEVICES:-mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7}"  # 按 ibdev2netdev 实际口填写

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY PYTHONPATH PYTHONHOME
unset NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE RCCL_DEBUG RCCL_DEBUG_SUBSYS TORCH_NCCL_DEBUG
unset HIPBLASLT_LOG_LEVEL HIPBLASLT_LOG_MASK HIPBLASLT_LOG_FILE HIPBLASLT_TUNING_FILE
unset ROCBLAS_LAYER ROCBLAS_LOG_TRACE_PATH ROCBLAS_LOG_BENCH_PATH ROCBLAS_LOG_PROFILE_PATH TENSILE_DB TENSILE_DB2
unset SGLANG_SIMULATE_ACC_LEN SGLANG_USE_FP8_W8A8_MOE

# === 设备与基础运行时 ===
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export TORCH_CPP_LOG_LEVEL=ERROR
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100        # [卡片 20] 以下为 D 端全套 HIP/HSA 运行时收口
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export GPU_FORCE_BLIT_COPY_SIZE=16
export GPU_MAX_HW_QUEUES=3                 # [卡片 20] D 端收紧至 3 个硬件队列减争抢
export HIP_BUFFER_EXTRA_SIZE=0             # [卡片 20] 取消额外分配填充省显存
export HSA_KERNARG_POOL_SIZE=8388608
export HSA_FORCE_FINE_GRAIN_PCIE=1
export HSA_USE_SVM=0                       # [卡片 20] 关闭不必要 SVM 路径
export ROC_AQL_QUEUE_SIZE=131072
export HIP_GRAPH_ACCUMULATE_DISPATCH=1     # [卡片 20] Graph 命令合并下发
export HIP_GRAPH_USE_CMD_CACHE=1           # [卡片 20] 开启 HIP Graph 命令缓存（旧版曾为 0）
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120

# === RCCL / DeepEP / Mooncake RoCEv2 (单机 8 卡 GID=3) ===
export NCCL_SOCKET_IFNAME="$iface"
export GLOO_SOCKET_IFNAME="$iface"
export SGLANG_HOST_IP="$host"
export NCCL_IB_HCA="$ib_devices"
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export ROCSHMEM_ALLOWED_IBV_DEVICES="$ib_devices"
export ROCSHMEM_IB_GID_INDEX=3             # 单机 8 卡 RoCEv2 使用 GID=3
export ROCSHMEM_GDR_DISABLE_XDP=0
export DEEPEP_ENABLE_LL_LAYERED_OPT=1      # [辅助] 单机 8 卡 RoCEv2 开启 DeepEP 低延迟分层通信优化
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="$deepep_max_dispatch"  # [卡片 16]
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MC_TE_FILTERS="$ib_devices"
export MC_ALLOWED_IBV_DEVICES="$ib_devices"
export MC_GID_INDEX=3
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1     # [卡片 12] 与 P 端配对接收全 CP rank 传输
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1  # [卡片 10] 与 P 端对齐导出（逻辑在 P 端生效）
export SGLANG_DISAGG_STREAM_DSA_INDEX_K=1                # [卡片 11] 与 P 端对齐导出（逻辑在 P 端生效）
export ALLREDUCE_STREAM_WITH_COMPUTE=1     # [辅助] 允许 AllReduce 与计算流并发

# === 镜像内置双库 BLAS 选优（已核实路径存在） ===
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1                        # [卡片 17]
export HIPBLASLT_TENSILE_LIBPATH=/opt/glm53/blas/lib/hipblaslt/library_gfx938  # [卡片 18]
export HIPBLASLT_TUNING_OVERRIDE_FILE=/opt/glm53/tuning/accepted.config # [卡片 18] 251 行 W8A8 调优表
export ROCBLAS_TENSILE_LIBPATH=/opt/glm53/tuning/rocblas/library_gpu6   # [卡片 18] ISA938 BF16 定制库

# === v2-opt W4A8 Decode 全套融合算子 & AITER VP Gather ===
export SGLANG_USE_LIGHTOP=1                # [卡片 01-03/07] LightOp 算子库总开关
export SGLANG_ROCM_USE_AITER_MOE=0         # [卡片 19] 关闭 AITER MoE
export SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0  # [卡片 19] 关闭旧 LightOp Marlin MoE
export SGLANG_USE_W4A8_MASKED_HIPC=1       # [卡片 19] 启用 Decode W4A8 Masked HIPC 分组 GEMM
export W8A8_SUPPORT_METHODS=3              # [辅助] W8A8 Linear 策略号（走 hipBLASLt 配合卡片 18）
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1  # [卡片 04] HCU MLA Q 拼接兜底核
export SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK=1  # [辅助] LightOp 稀疏 Mask Top-K 路径开关
export LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3 # [卡片 06] LightOp MQA group-6 每 CTA 行数（回退生效）
export SGLANG_GLM_OPT_PREFILL=0
export SGLANG_GLM_OPT_DECODE=1             # [卡片 04] 开启 GLM Decode 侧融合总门控
export SGLANG_GLM_HCU_GEMM=1               # [辅助] HCU 线性层权重布局预准备（_prepare_hcu_linear_layouts）
export SGLANG_LIGHTOP_FUSION_PHASES=verify,draft_decode  # [卡片 03] MLA 融合扩展到 draft_decode
export SGLANG_HCU_OPT_MQA_TOPK=1           # [卡片 05] hcu_ops Decode Indexer MQA + Top-K（覆盖卡片 06 热路径）
export SGLANG_HCU_ROPE_MAX_THREADS=2048    # [卡片 06] RoPE 包装层按 head 分片发射阈值（8 次→1 次 launch）
export SGLANG_HCU_MLA_QCAT=1               # [卡片 04] MLA Query 预分配原地直写（与卡片 03 互斥）
export SGLANG_HCU_DRAFT_CONCAT=1           # [卡片 04] 草稿端 Triton Q 拼接核
export SGLANG_HCU_DRAFT_VP_AITER_GATHER=1  # [卡片 13] Draft LM Head 隐状态走 AITER IPC Gather
export SGLANG_HCU_FUSED_GATE=1             # [卡片 05] hcu_ops 无分组 Top-8 MoE 路由门控融合
export SGLANG_HCU_FUSED_SILU_QUANT=1       # [卡片 02] SiLU×Mul + Per-Token INT8 量化融合
export SGLANG_HCU_FUSED_INT8_NORM_QUANT=1  # [卡片 01] RMSNorm + Per-Token INT8 量化融合（单层 3 处）
export SGLANG_LIGHTOP_KVALLOC_KERNEL=1     # [卡片 07] LightOp GPU 页式 KV 扩展分配核
export SGLANG_KVALLOC_KERNEL=1             # [卡片 07] GPU KV 分配总开关
export SGLANG_HCU_EXACT_TOPK_HYBRID=0      # [卡片 09] D 端关闭（仅 P 端 Prefill ragged 使用）
export SGLANG_HCU_EXACT_TOPK_VERIFY_CALLS=0

# === DP 调度同步优化 ===
export SGLANG_ROCM_USE_MULTI_STREAM=0      # [卡片 20] D 端关闭多流减同步开销
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1  # [卡片 14] 主调度路径跳过每步元数据 all-gather
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1  # [卡片 14] 其余同步点从 CPU Gloo 搬上 GPU
export SGLANG_ENABLE_SPEC_V2=1             # [历史兼容] 新版源码已移除该变量（保留无害）

role_args=(
  --cuda-graph-max-bs "$cg_max_bs"
  --dp-size 8 --ep-size 8 --moe-dense-tp-size 1
  --enable-dp-attention --enable-dp-lm-head
  --moe-a2a-backend deepep --deepep-mode low_latency
  --speculative-draft-lm-head-vp-size "$vp_size"  # [卡片 13]
  --load-balance-method round_robin               # [卡片 15]
)

# 说明：已去掉 index_share_for_mtp_iteration=false 覆写，与 P.sh 同步启用模型原生 True [卡片 08]
exec sglang serve \
    --model-path /models/GLM-5.3-CHANNEL-INT4-w4a8 \
    --chat-template /workspace/glm53-pd/inf/chat_template.jinja \
    --served-model-name GLM-5.3-CHANNEL-INT4-w4a8 \
    --trust-remote-code \
    --host "$host" --port "$port" \
    --dist-init-addr "$host:6000" \
    --nnodes 1 --node-rank 0 \
    --tp-size 8 \
    --custom-all-reduce-backend native \
    --quantization slimquant_w4a8_marlin --dtype bfloat16 \
    --disable-radix-cache --enable-metrics \
    --context-length "$context_len" --max-running-requests "$max_requests" \
    --chunked-prefill-size "$chunk" --mem-fraction-static "$mem_fraction" \
    --page-size 64 --kv-cache-dtype fp8_e4m3 \
    --dsa-prefill-backend flashmla_auto --dsa-decode-backend flashmla_kv \
    "${role_args[@]}" \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
    --tokenizer-worker-num 8 --enable-cache-report \
    --reasoning-parser glm45 --tool-call-parser glm47 \
    --dist-timeout 10000 --watchdog-timeout 3600 \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$bootstrap_port" \
    --disaggregation-ib-device "$ib_devices"
```

### 3. Router 启动脚本（`router.sh`，已补卡片注释）

```bash
#!/usr/bin/env bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONDONTWRITEBYTECODE=1

# [卡片 15] 关键抗熔断与均衡参数说明（注：下方 exec 命令带续行符 \，故注释集中写在此处以保证可直接复制运行）：
#   --prefill-policy / --decode-policy round_robin ：P/D 入口严格轮询，避免瞬时并发偏斜
#   --request-timeout-secs 3600 / --queue-timeout-secs 1800 ：防 100k 长请求超时断开
#   --health-failure-threshold 1000 / --cb-failure-threshold 1000 ：防偶发抖动摘除 worker 或误触发 503 熔断
exec python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill http://${PREFILL_HOST:-10.0.0.1}:30000 8299 \
    --decode http://${DECODE_HOST:-10.0.0.2}:30023 \
    --host 0.0.0.0 --port "${PORT:-8000}" \
    --prefill-policy round_robin \
    --decode-policy round_robin \
    --worker-startup-timeout-secs 3600 \
    --request-timeout-secs 3600 \
    --queue-timeout-secs 1800 \
    --health-check-timeout-secs 120 \
    --health-check-interval-secs 30 \
    --health-check-endpoint /health \
    --health-failure-threshold 1000 \
    --cb-failure-threshold 1000 \
    --health-success-threshold 1
```

---

## 三、20 个优化点学习打卡总表（含来源归属，推荐由易到难逐个啃）

> **通用性标记**：`Tier 1` = 所有大模型通用；`Tier 2` = 特定架构族（MoE / MLA / DSA / MTP / PD）通用；`Tier 3` = 绑定特定卡型或 Shape（思路可学，参数不能照搬）。
>
> **来源归属标记**（已对照 `sgl-project/sglang` 上游主线与本机 `sglang 0.5.18 (HCU DAS 分支)` 容器核验）：
> - **`SGLang 上游社区`**：`sgl-project/sglang`（含 `sglang_router`）上游主线已有特性，跨厂商 GPU 通用；
> - **`海光 DAS/HCU 定制`**：海光 `sglang-das` 分支或海光算子/调优生态（`lightop` / `hcu_ops` / `deepgemm-das` / `megamoe` / `aiter-das` / `/opt/glm53/tuning`）专属扩展；
> - **`上游 + 海光适配`** / **`上游 + 本机实测调优`**：基础机制或参数来自上游社区（或模型原生），结合海光防卡死适配或本机双机 8 卡实测排查定型。

| 进度 | 编号 | 优化点名称 | 主线 | 所在层 | 来源归属 | 通用性 | 难度 |
|---|---|---|---|---|---|---|---|
| [ ] | **01** | `FUSED_INT8_NORM_QUANT`（Norm+量化融合） | A 少搬显存 | `lightop` + SGLang | **海光 DAS/HCU 定制** | Tier 1 | ★ |
| [ ] | **02** | `FUSED_SILU_QUANT`（激活+量化融合） | A 少搬显存 | `lightop` + SGLang | **海光 DAS/HCU 定制** | Tier 1 | ★ |
| [ ] | **03** | `LIGHTOP_FUSION_PHASES=verify,draft_decode` | A 少搬显存 | `lightop` + SGLang | **海光 DAS/HCU 定制** | Tier 2 (MLA+MTP) | ★ |
| [ ] | **04** | `MLA_QCAT` / `DRAFT_CONCAT`（原地写消 concat） | A 少搬显存 | `hcu_ops` + SGLang | **海光 DAS/HCU 定制** | Tier 2 (MLA) | ★ |
| [ ] | **05** | `FUSED_GATE` & `OPT_MQA_TOPK`（MoE路由/Indexer融合） | A 少搬显存 | `hcu_ops` + SGLang | **海光 DAS/HCU 定制** | Tier 2 (MoE/DSA) | ★★ |
| [ ] | **06** | `ROPE_MAX_THREADS` & `MQA_GROUP6_ROWS_PER_CTA` | A 少搬显存 | SGLang / `lightop` | **海光 DAS/HCU 定制** | Tier 1 / Tier 3 | ★★ |
| [ ] | **07** | `LIGHTOP_KVALLOC` & `PERSISTENT_EP_ACT`（候选） | A 少搬显存 | `lightop` / 内置 Triton | **上游框架 + 海光定制** | Tier 1 / Tier 2 | ★★ |
| [ ] | **08** | 原生 `index_share_for_mtp_iteration=true` | B 少干重复活 | 纯 SGLang 框架 | **模型原生 + SGLang 上游社区** | Tier 2 (DSA+MTP) | ★★ |
| [ ] | **09** | `EXACT_TOPK_HYBRID`（直方图剪枝+精确回退） | B 少干重复活 | SGLang 内置 HIP JIT | **海光 DAS/HCU 定制** | Tier 2 (DSA Prefill) | ★★★ |
| [ ] | **10** | `DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX` | C 少空等 | 纯 SGLang 框架 | **SGLang 上游社区** | Tier 2 (PD+PC) | ★★ |
| [ ] | **11** | `DISAGG_STREAM_DSA_INDEX_K`（流式传 Index-K） | C 少空等 | 纯 SGLang 框架 | **上游 PD 框架 + 海光 DAS 扩展** | Tier 2 (PD+DSA) | ★★ |
| [ ] | **12** | `--enable-prefill-cp --cp-strategy interleave` | C 少空等 | 纯 SGLang 框架 | **SGLang 上游社区** | Tier 2 (CP Prefill) | ★★ |
| [ ] | **13** | `DRAFT_VP_AITER_GATHER` + `vp-size 4`（小包 IPC） | C 少空等 | `aiter` + SGLang | **海光 DAS + AMD/海光 AITER** | Tier 1 / Tier 2 | ★★ |
| [ ] | **14** | `SKIP_ALL_GATHER` & `OVERLAP_SCHEDULER_SYNC_BATCH` | C 少空等 | 纯 SGLang 框架 | **SGLang 上游社区 + 海光适配** | Tier 2 (DP Attn) | ★★ |
| [ ] | **15** | `--load-balance-method round_robin` + Router 抗熔断 | C 别偏科 | 纯 SGLang 框架 | **SGLang 上游社区 + 本机实测调优** | Tier 1 (DP/PD) | ★ |
| [ ] | **16** | `DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128` | D 算准显存 | DeepEP + 框架缓冲 | **DeepSeek/SGLang 上游 + 本机精算** | Tier 2/3 (EP) | ★ |
| [ ] | **17** | `mem_fraction=0.91` + `COPY_WEIGHT_VIEWS_BEFORE_H2D` | D 算准显存 | 纯 SGLang 框架 | **SGLang 上游社区 + 本机精算** | Tier 1 | ★ |
| [ ] | **18** | 双库 BLAS 离线选优（`accepted.config` + `rocblas`） | D 算准矩阵块 | `/opt/glm53/tuning/` | **ROCm 体系 + 海光 BW1100 搜优** | Tier 1 方法 / Tier 3 数据 | ★★ |
| [ ] | **19** | W4A8 `MASKED_HIPC` & `MegaMoE`（底层分组 GEMM） | D 算准矩阵块 | `deepgemm` / `megamoe` | **海光 DAS/HCU 定制（DeepGEMM 衍生）** | Tier 2/3 (W4A8 MoE) | ★★★ |
| [ ] | **20** | HIP 运行时开关 & 硬件温控/频率基线锁死 | D 硬件底座 | HIP Runtime / BMC | **ROCm/HIP 运行时 + 本机硬件运维** | Tier 1 | ★ |

---

## 四、20 张优化点精讲卡片（逐个学透：做了什么、为什么快、在哪改）

---

### GLM-5.3 整体模型架构与 W4A8 混合精度总览

```mermaid
flowchart TB
    TOKENS["输入 token"] --> EMB["Token Embedding"]

    subgraph STACK["Transformer Block × 78 · 各层依次串联"]
        direction TB
        IN["本层输入 x"]
        N1["RMSNorm"]
        ATTN["注意力 · DSA Indexer + MLA"]
        ADD1(("＋"))
        N2["RMSNorm"]
        FFN["FFN · 第 1–3 层 Dense MLP<br/>第 4–78 层 MoE"]
        ADD2(("＋"))
        OUT["本层输出 y"]

        IN --> N1 --> ATTN --> ADD1
        IN -->|"残差"| ADD1
        ADD1 --> N2 --> FFN --> ADD2
        ADD1 -->|"残差"| ADD2
        ADD2 --> OUT
    end

    EMB -->|"第 1 层输入"| IN
    OUT -->|"第 78 层输出"| NORM["最终 RMSNorm"]
    NORM --> HEAD["LM Head"] --> LOGITS["主模型 logits"]
    OUT -.-> MTP["MTP / NextN × 1<br/>投机解码草稿分支"]
```

框中的结构沿主干重复 78 次。**第 `i` 层的 `y` 直接作为第 `i+1` 层的 `x`**，两者的形状都是 `[T, 6144]`。第 3 层接第 4 层时，框里的 FFN 从 Dense MLP 切到 MoE。图中的 `＋` 表示层内残差相加。

> **层号编号约定**：本文正文按人类习惯称主干为**第 1–78 层**（第 1–3 层 Dense，第 4–78 层 MoE），对应代码、日志和 `config.json` 里的 0-based 编号 **`layers.0`–`layers.77`**；1 层 MTP/NextN 对应 **`layers.78`**。

Dense MLP 内部依次执行 `gate_up_proj → SiLU×Mul → down_proj`。MoE 合并共享专家输出和路由专家的加权输出，每个 token 从 256 个路由专家中选 8 个。画法参考 DeepSeek-V3 技术报告图 2 的重复层框和残差连线，层数与组件按 GLM-5.3 的配置标注。[DeepSeek-V3 技术报告图 2](https://arxiv.org/pdf/2412.19437#page=7) · [GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

#### 现场 `GLM-5.3-CHANNEL-INT4-w4a8` 四档混合精度分布（已核对模型 `config.json` 与 `int4_conversion_summary.json`）

虽然这套方案叫“W4A8”，但并不是整模型都用 INT4，而是按参数量与精度敏感度分成 4 档：

| 精度档位 | 覆盖范围（实测精确数量） | 权重格式 & Scale | 激活格式 |
|---|---|---|---|
| **① 真 W4A8**（INT4 权 × INT8 激活） | **仅限主干第 4–78 层 MoE 与 MTP 层（`layers.3`–`78`，共 76 层）的 256 个路由专家**：`mlp.experts.E.{gate,up,down}_proj`（共 **58,368 个矩阵**，占全模型 95%+ 参数） | 对称 Per-Channel INT4（磁盘 8 个 INT4 打包成 1 个 `I32`，`weight_scale` 为 `BF16`；加载后重排为 2 个 INT4 拼 1 个 `I8`） | 运行时动态 **Per-Token 对称 INT8**（`FP32 scale`） |
| **② W8A8**（INT8 权 × INT8 激活） | **除敏感层外的全部非路由专家 Linear**（共 **597 个矩阵**）：<br>• 全部 79 层 Attention：`q_a_proj`、`kv_a_proj_with_mqa`、`q_b_proj`、`o_proj`（各 79 个）<br>• 22 个 full DSA Indexer 层（21 主干 + 1 MTP）：`indexer.wk`、`indexer.wq_b`（各 22 个）<br>• 前 3 层 Dense MLP：`gate/up/down_proj`（各 3 个）<br>• 76 层 Shared Expert：`shared_experts.{gate,up,down}_proj`（各 76 个） | 对称 Per-Channel `I8`，配 `weight_scale`（`FP32`） | 运行时动态 **Per-Token 对称 INT8**（`FP32 scale`） |
| **③ BF16 / FP32**（不量化） | `embed_tokens`、`lm_head`、所有 `RMSNorm`/`k_norm` 权重、全部 79 层 MLA 的 `kv_b_proj`、76 层 MoE 路由 `mlp.gate`（路由打分与偏置用 `FP32`）、22 层 `indexer.weights_proj`、MTP `eh_proj`、以及**全程残差流** | 原生 `BF16` / `FP32` | `BF16` |
| **④ FP8** | **KV Cache**（现场 `P.sh / D.sh` 启动参数 `--kv-cache-dtype fp8_e4m3`） | — | `FP8 E4M3` 存储 |

---

### 模块 A：少搬显存与内核融合（Decode 提速主战场）

#### 【卡片 01】 RMSNorm + Per-Token INT8 量化融合

**相关配置** `SGLANG_HCU_FUSED_INT8_NORM_QUANT=1`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 路由 + `lightop` 定制 INT8 内核；上游 SGLang 主线已有同类 FlashInfer/AITER FP8 Norm+Quant 融合，此项为海光 INT8 适配实现）

**1. 模型位置与优化目的**

上面混合精度表里可以看到：无论是 W8A8 还是 W4A8 线性层，输入激活在进矩阵乘前都要从 BF16 动态量化成 INT8；而每个主干模块入口前正好站着一个 `RMSNorm`。打开 `SGLANG_HCU_FUSED_INT8_NORM_QUANT=1` 后，单层内共有 **3 处 RMSNorm** 可命中融合（实现涉及 `lightop` 的 `op.so` / `lightop/rmsnorm.py` 与 SGLang 路由层）：

1. **Attention 入口 `input_layernorm`（`D = 6144`）**：同时产出 `(INT8, scale)` 直接喂给 W8A8 的 `fused_qkv_a_proj_with_mqa`，并保留 `BF16` 归一化输出给 **DSA Indexer**（其中 `weights_proj` 为 BF16）。
2. **MLA 内部 `q_a_layernorm`（`D = 2048`）**：产出 `(INT8, scale)` 直接喂给 W8A8 的 `q_b_proj`，同时保留 `BF16 q_lora` 给 Indexer（在未命中卡片 03 的 LightOp MLA 融合计划时，还可进一步调用 `mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang`，单核同时原地归一化 `q_lora` 与 `kv_lora` 并量化 `q_lora`）。
3. **FFN 入口 `post_attention_layernorm`（`D = 6144`）**：
   - 前 3 层 Dense MLP：产出 `(INT8, scale)` 直接喂给 W8A8 的 `mlp.gate_up_proj`；
   - 第 4–78 层 MoE（及 MTP 层）：产出 `(INT8, scale)` 直接喂给 W8A8 的 `shared_experts.gate_up_proj`，同时保留 `BF16` 归一化输出给 **MoE 路由 `mlp.gate`**（BF16/FP32）和 **DeepEP** 分发。

目的是把原本拆开的“RMSNorm + 独立量化”合成一个 kernel，让下游 W8A8 Linear 跳过内部 `per_token_quant_int8`，同时为双路分叉的 BF16 消费者保留无损 BF16 输出。

**2. 基础操作**

- **Residual Add + RMSNorm**：对每个 token 的一行激活 $x \in \mathbb{R}^D$，若带残差 $r$，先在 **FP32** 下做残差相加 $h = x + r$（不经中间 BF16 截断），再按均方根归一化并乘逐通道权重 $\gamma$：

$$
h = x + r, \qquad y_i = \gamma_i \cdot \frac{h_i}{\sqrt{\frac{1}{D}\sum_{j=1}^{D} h_j^2 + \varepsilon}}
$$

- **动态 Per-Token INT8 量化**：在归一化后的这一行 $y$ 上求最大绝对值 `absmax`，算出该 token 专属的 FP32 `scale`，把各元素除以 `scale` 并舍入到 `[-127, 127]`：

$$
s = \frac{\max\left(\max_{i}|y_i|,\; 10^{-10}\right)}{127}, \qquad q_i = \operatorname{clip}\left(\operatorname{round}\left(\frac{y_i}{s}\right),\; -127,\; 127\right)
$$

  例如，若某行 `absmax = 2.54`，则 `scale = 0.02`，行里的 `0.60` 对应整数 `30`。
- **源码级数值对齐细节（`lightop/rmsnorm.py:250–258`）**：算子库专门区分出 `rms_norm_dynamic_per_token_quant_sglang`，在寄存器里算完 FP32 归一化值后，**先强制按激活 dtype（BF16）舍入，再用舍入后的值求 `absmax` 与量化**。这样融合核看到的截断值与未融合基线（先写回 BF16 再读出量化）严格一致，零额外访存即可避免 78 层误差累积。

**3. 新旧路径**

```text
旧路径（2 个独立 kernel）
  x (+ residual) → RMSNorm → 写出 BF16 y (+ residual_out) ─────────→ BF16 支路（Indexer / MoE gate）
                                  └→ 独立 Quant 重读 BF16 y → INT8 q + scale → W8A8 Linear

新路径（1 个融合 kernel）
  x (+ residual) → Fused Add + RMSNorm + Quant ┬→ 写出 BF16 y (+ residual_out) → BF16 支路
                                               └→ 写出 INT8 q + scale          → W8A8 Linear（直接跳过量化）
```

具体到 GLM-5.3 单层内的 3 处命中点：

```mermaid
flowchart TD
    IN["上一层输出 x + residual (BF16)"] --> N1["① input_layernorm (D=6144)<br/>Fused Add + RMSNorm + INT8 Quant"]
    N1 -->|"(q_int8, scale)"| QKVA["fused_qkv_a_proj_with_mqa (W8A8)"]
    N1 -->|"顺手写出的 BF16"| IDX["DSA Indexer (BF16)"]

    QKVA --> N2["② q_a_layernorm (D=2048)<br/>Fused RMSNorm + INT8 Quant"]
    N2 -->|"(q_int8, scale)"| QB["q_b_proj (W8A8)"]
    N2 -->|"BF16 q_lora"| IDX2["Indexer wq_b 支路"]

    QB --> ATTN["FlashMLA + o_proj (W8A8)"]
    ATTN --> N3["③ post_attention_layernorm (D=6144)<br/>Fused Add + RMSNorm + INT8 Quant"]
    N3 -->|"Dense层 / Shared Expert: (q_int8, scale)"| MLP["gate_up_proj (W8A8)"]
    N3 -->|"MoE层: 顺手写出的 BF16"| GATE["MoE gate (BF16) + DeepEP"]
```

下游 W8A8 线性层（`SlimQuantW4A8Int8LinearMethod.apply`，`slimquant_w4a8.py:318`）通过识别 `(x_q, x_scale, dtype)` 三元组直接复用预量化输入，跳过 `per_token_quant_int8(x)`。

**4. 为什么快**

求平方和、求最大绝对值这两次片上归约都保留。融合省下的是**一次独立量化 kernel 启动**，以及它对 BF16 `y` 的**一整遍重读**：

- **访存账**：以 `D = 6144` 为例，每个 token、每个命中调用点至少少重读 `6144 × 2 B = 12 KiB` 逻辑数据（带双路 BF16 输出时从 `11 B/元素` 降到 `9 B/元素`；若换到没有 BF16 分叉消费者的纯 Dense W8A8 模型并传 `norm_output=None`，还可再省一遍 `12 KiB` 写出，降到 `7 B/元素`）。实际 HBM 流量取决于 L2 缓存命中情况。
- **启动延迟账**：小 batch Decode 下（例如 `B=1`、`T=6` 时整张隐藏状态表仅 `6 × 6144 × 2 B = 73.7 KiB`，远打不满带宽），每层最多 3 处、78 层累计砍掉上百次独立小 kernel 的发射与核间栅栏开销，收益往往更明显。单项延迟收益仍待 trace 或单变量 A/B 核验。

**5. 通用性与适用条件**

**`Tier 1` 通用融合思路**。任何带动态激活量化（INT8 / FP8）的大模型中，只要 `RMSNorm` 紧接量化线性层即可复用，具体要看下游 Linear 是否支持透传预量化三元组，以及是否存在仍需 BF16 的旁路。

现场容器实现还受以下约束（不满足时自动回退到未融合路径）：
- `layernorm.py:833–841`：`0 < D <= 8192`、`D % 16 == 0`、`x.stride(-1) == 1`、`x.stride(0) >= D`、`x.stride(0) % 8 == 0`；
- `deepseek_v2.py:2881–2895`：仅用于 `AttnForwardMethod.MLA_ROCM`，且在 **Prefill CP**（`dsa_use_prefill_cp` / `mla_use_prefill_cp`）下关闭；
- `forward_mla_rocm.py:705–755`：MLA 内部 `q_a_layernorm` 分支要求 `not _use_aiter`、`0 < q_lora_rank <= 8192`、`q_lora_rank % 16 == 0` 且 `q_b_proj` 支持 LightOp INT8 预量化输入。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `sglang/srt/layers/layernorm.py:184–201`、`:829–859` | 环境变量开关、兼容条件检查及 `forward_with_lightop_int8_per_token_quant()` |
| `sglang/srt/models/deepseek_v2.py:2881–2895`、`:2938–3003` | `input_layernorm` 与 `post_attention_layernorm` 如何判断并触发双路融合输出 |
| `sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:705–761` | MLA 内部 `q_a_layernorm` 及 `mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang` 接入 |
| `sglang/srt/layers/quantization/slimquant_w4a8.py:318–329` | 下游 W8A8 Linear 如何识别 `(x_q, x_scale, dtype)` 并跳过 `per_token_quant_int8()` |
| `lightop/rmsnorm.py:234–323` | Python 包装、BF16 舍入对齐说明及 `op.so` 调用签名 |

以上路径与触发条件均已对照容器源码核验。练手首选：用 Triton 写一个单 kernel（约 60–80 行，两次行内归约 `tl.sum` + `tl.max`）复现该融合逻辑，与 `lightop.rmsnorm.rms_norm_dynamic_per_token_quant_sglang` 逐项核对 INT8、scale 和 BF16 输出，再对比带宽利用率。[HYGON-AI/lightop](https://github.com/HYGON-AI/lightop)

#### 【卡片 02】 SiLU×Mul + Per-Token INT8 量化融合

**相关配置** `SGLANG_HCU_FUSED_SILU_QUANT=1`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 接入 + `lightop` `fuse_silu_mul_quant`）

**1. 模型位置与优化目的**

位于 GLM-5.3 的 FFN 内部，前 3 层 Dense MLP 和独立执行的共享专家 MLP 都有这段结构。下图以中间维度未切分的 Dense MLP 为例。`M` 是本次送进 FFN 的 token 行数，`H = 6144` 是主干隐藏维度，`D = 12288` 是 Dense MLP 的中间维度。

```text
BF16 隐藏状态 [M, H]
  → RMSNorm
  → 量化①：BF16 x → INT8 x + scale
  → GEMM①：gate_up_proj，用 INT8 激活和 INT8 权重
           输出 BF16 gate 和 up，各为 [M, D]
  → SiLU(gate) × up，得到 y [M, D]
  → 量化②：乘积 y → INT8 y + scale
  → GEMM②：down_proj，用 INT8 激活和 INT8 权重
           输出 BF16 [M, H]
  → 残差相加
```

上图是 **W8A8 Dense MLP** 的路径，卡片 01 对应量化①，卡片 02 对应量化②。这版 GLM-5.3 的 **INT4 权重严格仅限主干第 4–78 层 MoE 与 MTP 层（代码 `layers.78`）的 256 个路由专家**（`mlp.experts.E.{gate,up,down}_proj`，共 `58,368` 个矩阵）；MTP 层的 Attention、Indexer 与 Shared Expert 同样是 W8A8 INT8，具体 W4A8 路由专家计算留到卡片 19 再讲。

卡片 02 融合图中的 **SiLU、逐元素乘和 Quant**。目的是让 GEMM ② 直接拿到 INT8 激活和 scale，省掉中间 BF16 `y` 的写出、重读和独立量化 kernel。新版 `D.sh` 显式开启此优化。

**2. 基础操作**

**GEMM ① 如何算出 `gate` 和 `up`**

设 `x` 是归一化后的输入，形状为 `[M, H]`。`W_gate` 和 `W_up` 是训练得到的两组独立权重，形状都是 `[D, H]`。两个投影读取同一份 `x`，各自用自己的权重做点积。

```text
gate = x @ W_gateᵀ    [M, H] × [H, D] → [M, D]
up   = x @ W_upᵀ      [M, H] × [H, D] → [M, D]
```

例如把输入缩成一行 `x = [2, 1]`，只看中间的一个点积位置。若该位置的 `gate` 权重是 `[1, 0]`，输出就是 `2×1 + 1×0 = 2`。若 `up` 权重是 `[1, 1]`，输出就是 `2×1 + 1×1 = 3`。实际模型每个投影都有 `D` 行权重，每一行产生一个中间特征。SGLang 的 `gate_up_proj` 把两组权重沿输出维合在一起，一次 GEMM 产生 `[M, 2D]`，再取前后两半。上面的式子表示线性层的数学关系，W8A8 执行时用量化输入、量化权重和各自的 scale 来近似它。

**为什么中间要做 SiLU×Mul**

`up` 给出中间特征的值，`SiLU(gate)` 按位置调节它。公式展开如下。

$$
\sigma(g) = \frac{1}{1+e^{-g}}
$$

$$
\operatorname{SiLU}(g) = g\,\sigma(g) = \frac{g}{1+e^{-g}}
$$

$$
y_i = \operatorname{SiLU}(\mathrm{gate}_i)\,\mathrm{up}_i
    = \frac{\mathrm{gate}_i\,\mathrm{up}_i}{1+e^{-\mathrm{gate}_i}}
$$

上例得到 `y ≈ 1.76 × 3 = 5.28`。换一个 token 时，两条投影会产生新的 `gate` 和 `up`，所以同一个中间特征可以被压低或放大。这里是逐特征门控，MoE Gate 则按 token 选择专家。

**为什么相乘后还要 Quant，`down_proj` 又做什么**

第一次量化描述的是 GEMM ① 的输入 `x`。GEMM ① 输出 BF16，经过 SiLU 和相乘才得到新的激活 `y`。GEMM ② 的动态 INT8 量化要按 `y` 每行的最大绝对值重新计算 FP32 scale，然后把该行映射成 INT8。GEMM ② 使用另一组训练权重 `W_down [H, D]`，计算 `y @ W_downᵀ`，把 `D` 个中间特征混合回 `H = 6144` 维，供残差相加。

**这段 FFN 有两次运行时激活量化**。以两次线性投影都走动态 W8A8 的 Dense MLP 为例，每次量化都对自己的输入逐 token 算 scale。

| 次数 | 在哪里 | 量化哪份激活 | 交给谁 |
|---|---|---|---|
| ① | RMSNorm 之后 | 归一化后的 `x [M, H]`，Dense 示例中 `H = 6144` | GEMM ① `gate_up_proj`，卡片 01 可将这次量化融入 RMSNorm |
| ② | SiLU×Mul 之后 | 相乘后的 `y [M, D]`，Dense 示例中 `D = 12288` | GEMM ② `down_proj`，卡片 02 将这次量化融入 SiLU×Mul |

GEMM ① 的 `gate` 和 `up` 以 BF16 输出，SiLU 和逐元素乘用这两份值形成 `y`。量化②只对相乘后的 `y` 执行一次。两次融合改变的是 kernel 的执行边界，每个 GEMM 所需的激活 scale 仍由各自的输入计算。

`W_gate`、`W_up` 和 `W_down` 的权重在模型转换时已经量化并随 checkpoint 保存，推理时读取量化权重及其 scale。上表统计的是这段 FFN 每次前向时执行的激活量化。

**3. 新旧路径**

```text
旧路径  gate_up_proj → BF16 [M, 2D] → SiLU×Mul → BF16 [M, D]
                    → 独立 Quant 重读 → INT8 [M, D] + scale [M, 1] → down_proj
新路径  gate_up_proj → BF16 [M, 2D] → 融合 SiLU×Mul + Quant
                    → INT8 [M, D] + scale [M, 1] → down_proj
```

SGLang 通过 `_get_lightop_int8_silu_mul_quant()` 接入 LightOp。融合算子只输出 `q_act` 和 `scale_act`。传给 `down_proj` 的第三项 `gate_up.dtype` 用于指定 GEMM 输出类型。线性层因此能跳过内部的 `per_token_quant_int8()`。

**4. 为什么快**

每次命中少一次独立 kernel，并省掉中间 BF16 `[M, D]` 的一写一读。按中间维度未切分计算，Dense MLP 的 `D = 12288`，每 token 少交接 48 KiB，单个共享专家的 `D = 2048`，每 token 少交接 8 KiB。这些是逻辑读写量，实际 HBM 流量取决于缓存命中情况。两次 GEMM 和 `gate_up_proj` 的 BF16 输出仍在原路径上执行。

**5. 通用性与适用条件**

**`Tier 1` 通用融合思路**。SwiGLU 等门控激活后接动态量化时可以复用这个思路。当前 INT8 实现要求普通 `SiluAndMul`、符合条件的 BF16 布局和可直接接收预量化激活的 `down_proj`。带 `swiglu_limit` 的激活走相应分支。已经并入其他 MoE 执行路径的共享专家，是否享受同类融合要看对应实现。

**6. 源码与实操**

SGLang 接入在 `sglang/srt/models/deepseek_v2.py:512-555`，LightOp 包装在 `lightop/fuse_silu_mul_quant.py:44-62`。练习时可用 Triton 对比分离和融合实现，逐项核对 INT8 输出与 scale。已对照新旧容器源码和启动脚本，实际命中次数与单项延迟收益待 trace 或单开关 A/B 核验。[HYGON-AI/lightop](https://github.com/HYGON-AI/lightop)

#### 【卡片 03】 LightOp MLA 融合扩展到 Draft 阶段

**相关配置** `SGLANG_LIGHTOP_FUSION_PHASES=verify,draft_decode`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 阶段门控 + `lightop` `fused_rms_norm_rope_contiguous_q_cat`）

**1. 模型位置与优化目的**

在主干结构图里找到 **层入口 RMSNorm → 注意力 → 残差相加**。卡片 03 位于注意力内部，具体在 **Q/KV 投影之后、FlashMLA 计算注意力之前**。这里要拼好当前 token 的 Query，并把它的 KV 写入缓存。

主模型验证候选（Verify）和 MTP 草稿层生成候选（Draft Decode）都要做这段准备工作。旧镜像只允许 Verify 使用已有的 LightOp 融合算子。新版把覆盖扩展到 Draft Decode，减少草稿前向中反复出现的小 kernel 和中间张量读写。

**2. 基础操作**

**普通注意力：Q、K、V 怎么算，多个 head 怎么合并？**

把本层输入的 token 隐藏状态叠成矩阵 `X`。同一份输入乘三组训练得到的权重，分别生成 Q、K、V，再按 head 拆开。这和卡片 02 里同一份输入经过不同投影得到 gate、up 是同一个道理。

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

以单个 head 为例，位置 `t` 的 Q 和可见位置 `j` 的 K 做点积。对分数做 softmax，得到每个位置的权重，再加权汇总 V。因果掩码允许看之前的位置和当前位置。

$$
s_{t,j}=\frac{q_t\cdot k_j}{\sqrt{d_k}},\qquad
a_{t,j}=\operatorname{softmax}(s_t)_j,\qquad
o_t=\sum_{j\le t}a_{t,j}v_j
$$

**为什么除以键向量维度的平方根？** 点积把 `d_k` 项乘积相加。在分量近似独立、均值为 0、方差为 1 的简化估算下，点积的标准差约为 `√d_k`。例如 `d_k = 64` 时，除以 8 能把典型波动从约 8 拉回约 1，避免维度变大就把 softmax 推得过尖。[Transformer 原论文，第 3.2.1 节](https://arxiv.org/pdf/1706.03762)

各 head 可以并行，而且同一个 token 在不同 head 上可以得到不同的注意力权重。比如 C 在某个 head 对 A、B、C 的权重是 0.1、0.7、0.2，这个 head 的输出就是 `0.1 × V_A + 0.7 × V_B + 0.2 × V_C`。GLM-5.3 **每层有 64 个主注意力 head**，每头输出逻辑上是 256 维，拼成 16,384 维后经 `o_proj` 混合回 6144 维，再接残差相加。head 是模型内部的并行支路，P 端 CP8 则是 8 张卡沿输入序列分工。[GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**Prefill、Decode 和 KV Cache：什么一起算，什么留到下一步？**

```text
Prefill：输入 A B C → 保存 A B C 的 KV → 预测 D
Decode ：输入 D     → 读已有 KV、追加 D 的 KV → 预测 E
Decode ：输入 E     → 读已有 KV、追加 E 的 KV → 继续生成
```

这描述的是普通逐 token 解码。现场 EAGLE 还会先提出多个候选，再由主模型一次验证。Prefill 可以批量做 QKV 投影，同时遵守因果掩码。如果先处理块 `[A, B, C]`，再处理块 `[D, E, F]`，E 可以读前一块缓存里的 A、B、C，也能用这一块刚算出的 D 和 E。F 在 E 之后，会被掩码挡住。**块是调度单位，注意力依然按 token 位置决定可见范围。**

现场 P 端的 chunk 配置是 **32,768**。以 100,000 token 的冷请求为例，每块按上限排满时可以分为 32,768、32,768、32,768、1,696 四块。每个请求有自己的 token 到 KV 槽位映射，物理显存池由同一 rank 上的请求共用。启用前缀缓存时，相同前缀可以复用 KV，分叉后的槽位分别分配。现场 D 端关闭了 Radix Cache，请求结束后可回收不再使用的槽位。[SGLang RadixAttention 论文](https://openreview.net/attachment?id=VqkAKQibpq&name=pdf#page=15)

GLM-5.3 官方配置有 **1,048,576** 个位置，现场脚本的上下文长度默认是 **135,168**，可以被环境变量覆盖。输入和输出共用长度预算，并发请求还共用各自 rank 的 KV 池。比如 100k 输入再生成 1k，KV 占用量级会从 100k 增长到约 101k。达到长度限制时由服务限制请求长度，MLA 的压缩在每个 token 写入时就已发生。[GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**MLA：为什么把 K、V 存成 512 维 latent？**

MLA 先从每个 token 的隐藏状态投影出一份 **512 维的共享 KV latent**。每个 head 再用不同的权重，从这同一份 latent 派生 **192 维内容 K** 和 **256 维 V**。单看内容打分，Q 和 K 要等宽才能点积，所以内容 Q、K 都是 192 维。V 的每个元素只需乘该位置的权重，例如 0.7，因此 V 的宽度可以独立设计。K 还另有一份 **64 维位置分量**，各 head 共享。

对同一个模型，按每 token、每层的逻辑维度比较：

| 缓存内容 | 假设展开后再存 | MLA 实际保留的表示 |
|---|---:|---:|
| 内容 K | 64 × 192 = 12,288 维 | 与 V 共用 512 维 KV latent |
| V | 64 × 256 = 16,384 维 | 同一份 latent |
| 位置 K | 共享 64 维 | 共享 64 维 |
| **合计** | **28,736 维** | **576 维** |

MLA KV 的逻辑元素数约为展开存储的 **1/50**。这是同一模型形状下的对照。现场显存还要计入 FP8 缓存的 scale、对齐以及 DSA 单独使用的 Index-K。[DeepSeek-V3 技术报告，MLA 章节](https://arxiv.org/pdf/2412.19437) · [GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**RoPE：那 64 维位置分量做什么？**

RoPE 把位置分量两两配对，按 token 的位置旋转每一对。不同分量对使用不同的旋转频率。举例说，某一对每移一格多转 10°，位置 5 的 Q 转 50°，位置 3 的 K 转 30°，相对旋转差 20°。把它们一起移到位置 6 和 4，相对旋转仍差 20°。这样 **Q、K 的点积就能带上相对位置信息**。在图里的 MLA 路径上，需要旋转的是 Q 和 K 的 64 维位置分量。旋转后的 Q 接到内容 Q 后面，旋转后的 K 随 KV latent 写入缓存。[DeepSeek-V3 技术报告，MLA 章节](https://arxiv.org/pdf/2412.19437)

**MLA absorb：为什么图中 Query 也是 512 + 64？**

如果直接按展开的形式算，历史 token 的 512 维 latent 会先乘 K 的投影权重，得到某个 head 的 192 维内容 K，再跟当前的 192 维内容 Q 做点积。Decode 的 absorb 路径利用下面的等价关系，把 K 投影挪到当前 Q 一侧：

$$
q_{192}^{\top}(W_K c_{512})
=
(W_K^{\top}q_{192})^{\top}c_{512}
$$

于是每个 head 的当前内容 Q 先从 **192 维变换到 512 维**，就能直接和历史 latent 点积，无需逐位置展开 192 维内容 K。再加上各自的 64 维位置分量，两边正好对应：

```text
当前 Query  [512 维变换后的内容 Q | 64 维位置 Q]   每个 head 各一份
历史 KV     [512 维共享 KV latent | 64 维位置 K]   每个位置各 head 共享
                       ↓
             内容点积 + 位置点积
```

256 维 V 在打分之后才用到。由于 V 投影是线性的，可以先用注意力权重加权汇总各位置的 512 维 latent，再做本 head 的 V 投影，得到 256 维输出。所以 **576 维是 absorb 路径里参与打分的 Query 宽度，256 维是每个 head 的逻辑输出宽度**。[DeepSeek-V3 技术报告，MLA 章节](https://arxiv.org/pdf/2412.19437)

**DSA：先决定看哪些位置，再决定各位置贡献多少。**

- **Indexer 打分选位置。** 需要重算索引的层使用自己的 Indexer Query 和历史 **Index-K**，在因果可见位置中选最多 **2048 个位置编号**。有 100k 个可见位置时，这一步仍可能扫描这 100k 个 Index-K。
- **MLA 正式注意力。** 本层用自己的 Query 读取选中位置的 **MLA KV**，重新打分、做 softmax、加权汇总。因此 Index-K 是为选位置准备的，MLA KV 是正式注意力使用的。未被本轮挑中的 KV 会继续保留，以便后续 token 选择。

GLM-5.3 的 78 层主干中，按官方配置有 **21 层重算索引、57 层复用**。最前面的第 1、2、3 层各选一次，第 4–6 层用第 3 层的位置编号，第 7 层重新选。复用的是编号，每层仍使用自己的 Query 和 MLA KV。卡片 08 讲的是另一处复用，也就是同一轮 MTP 草稿迭代之间共享位置编号。[DeepSeek-V3.2 技术报告，DSA 章节](https://arxiv.org/abs/2512.02556) · [GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**单层注意力流程图。蓝框标出卡片 03 的范围。**

```mermaid
flowchart TB
    X["层入口 RMSNorm 后的隐藏状态"]
    X --> Q["Q 投影与 MLA 吸收<br/>内容 Q 192 → 512 维 · 位置 Q 64 维"]
    X --> K["KV 投影<br/>共享 KV latent 512 维 · 位置 K 64 维"]
    X --> I["DSA Indexer<br/>用 Index-K 选位置，或复用位置编号"]
    Q --> F["卡片 03 · LightOp 融合<br/>Q：旋转位置分量、拼 Query<br/>KV：归一化 latent、旋转位置 K、写缓存"]
    K --> F
    F --> QC["当前 BF16 Query<br/>每头 512 + 64 维"]
    F --> KC["MLA KV Cache<br/>每个位置共享 512 + 64 维<br/>当前 token 按 FP8 缓存布局写入"]
    QC --> A["FlashMLA · 读取选中位置的 KV<br/>计算正式注意力"]
    KC --> A
    I -->|"最多 2048 个位置"| A
    A --> O["合并各 head 的结果 → o_proj → 残差相加"]
    classDef fusion fill:#e7f1ff,stroke:#3868a5,color:#162f4d
    class F fusion
```

**3. 新旧路径**

投机解码一轮可以记成 **MTP 提候选 → 主模型 Verify → 提交通过的 token → Draft Extend 更新下一轮的草稿状态**。三种阶段各有自己的前向模式，环境变量用来指定哪些阶段可以走 LightOp MLA 融合。

| 阶段 | 在做什么 | 旧镜像内置 `decode.sh` | 新版现场 `inf/D.sh` |
|---|---|---|---|
| `verify` | 78 层主模型验证候选 | 允许融合 | 允许融合 |
| `draft_decode` | 1 层 MTP / NextN 生成草稿 | 分离准备路径 | **允许融合** |
| `draft_extend` | 验证后更新草稿状态 | 原有路径 | 原有路径 |

旧版设置是 `verify`，新版改为 `verify,draft_decode`。新版命中时，`fused_rms_norm_rope_contiguous_q_cat` 一次完成图中蓝框的工作，返回拼好的 Q，并写入 KV 槽位。随后 FlashMLA 传入 `save_kv_cache=False`，因为缓存已经写好。对照的新旧镜像中，LightOp 的 Python 包装和 `op.so` 哈希分别相同，实质变化在于**框架允许调用这套算子的阶段**。

**4. 为什么快**

把分离的 KV RMSNorm、RoPE、缓存写入、Query 拼接合起来，可以减少小 kernel 的执行和中间张量交接。投机解码会重复跑草稿前向，这段开销就会反复发生。FlashMLA 的正式注意力仍按选中的历史位置执行。

现场配置是 **5 / 1 / 6**，分别表示 5 个草稿位置、每步 1 条分支、6 个 Verify 位置的预算。在已查看的新版 `eagle_worker_v2.py` 路径中，首个候选已有，选完最后一个候选就退出，因此草稿循环里有 **4 次 `draft_runner.forward()`**。实际命中融合的次数还要看运行时 trace。

手册汇总表的 **102.4 → 93.36 ms/step** 是 **03、15、16、17** 的组合实验结果。卡片 03 的单项收益仍待同负载的单开关 A/B 核验。

**5. 通用性与适用条件**

**`Tier 2`（MLA + 投机解码）**。迁移到类似模型时，可以逐阶段审计主模型和草稿模型是否覆盖相同的融合。现场分支还要求 `flashmla_kv` 后端、兼容的 FP8 缓存布局及满足约束的形状、步幅和对齐。阶段开关只是允许尝试，不满足条件时会回退。源码支持 `draft_extend`，现场设置为 `verify,draft_decode`。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `/workspace/glm53-pd/inf/D.sh:90` | 现场阶段配置 |
| `sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:451` | `_lightop_fusion_phase_enabled()` 怎样区分 Verify 和 NextN 阶段 |
| 同文件 `:481`、`:596` | 怎样检查后端和布局，怎样传入 Q/KV 并写缓存 |
| `lightop/rmsnorm.py:493` | Python 包装怎样调用预编译的 LightOp 扩展 `op.so` |
| `sglang/srt/speculative/eagle_worker_v2.py:799` | 草稿循环怎样消费已有候选、在哪次退出 |

LightOp 的公开对应实现是 **HIP C++ GPU kernel**，可以跟着 `fused_rms_norm_rope_contiguous_q_cat` 读。容器里的 `op.so` 是已编译产物，要逐行对齐镜像仍需核对具体构建提交。若要验证单项收益，固定负载，仅切换 `verify` 和 `verify,draft_decode`，对比草稿前向里的融合命中、分离 kernel 数、每轮延迟和接受长度。[LightOp MLA 融合源码](https://github.com/HYGON-AI/lightop/blob/master/csrc/kernels/rmsnorm/fuse_rmsnorm_rope_contiguous.cu) · [LightOp 构建脚本](https://github.com/HYGON-AI/lightop/blob/master/setup.py)

#### 【卡片 04】 MLA Query 预分配原地直写

**相关配置** `SGLANG_HCU_MLA_QCAT=1` & `SGLANG_HCU_DRAFT_CONCAT=1`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 零拷贝改造 + `hcu_ops.rope_qout / adjacent_q_all` + `concat_mla_hcu.py` Triton）

**1. 模型位置与优化目的**

在卡片 03 的注意力图里，沿 **Q 支路**走到 FlashMLA 入口。FlashMLA 需要完整的 **576 维 Query**，前 512 维是经过 MLA absorb 的内容 Q，后 64 维是经过 RoPE 的位置 Q。

`MLA_QCAT` 先分配完整 Query，让两个算子把各自的结果直接写到最终位置，从而省掉单独的拼接复制。`DRAFT_CONCAT` 则针对草稿端仍要拼接的情况，使用专门的 Triton kernel 来完成复制。两者解决的是不同情况下的 Q 拼接开销。

**2. 基础操作**

**BMM 是什么？** BMM 是 *Batched Matrix Multiplication*，即批量矩阵乘。这里批量维是 **attention head**。每个 head 都有自己的 absorb 权重，所以可以把各 head 的矩阵乘放进同一次调用。

```text
内容 Q   [H, T, 192]    每个 head 有 T 行 token，每行为 192 维
权重     [H, 192, 512]  每个 head 用自己的变换矩阵
BMM 输出 [H, T, 512]    也就是 H 组 [T, 192] × [192, 512]
```

`H` 是当前 rank 上的 head 数，`T` 是本次前向的 token 行数。例如 `H=64、T=1` 时，这次 BMM 做的是 64 组各自的 `[1, 192] × [192, 512]`。这里的「批量」指一次处理多个 head 的矩阵乘。把结果换回 `[T, H, 512]` 后，再与位置 Q 对上。

| 最终 Query 的切片 | 谁负责产生 |
|---|---|
| `Q[..., :512]` | Absorb BMM，将 192 维内容 Q 变换为可与 KV latent 直接点积的 512 维内容 Q |
| `Q[..., 512:]` | RoPE，将 64 维位置 Q 按 token 位置旋转 |

**3. 新旧路径**

```text
分离路径
  Absorb BMM → 独立的内容 Q [T, H, 512] ─┐
  RoPE       → 独立的位置 Q [T, H,  64] ─┴→ 拼接写出 Q [T, H, 576] → FlashMLA

MLA_QCAT 命中时
  先分配完整的 Q [T, H, 576]
  Absorb BMM ── out= ──→ Q[..., :512]
  RoPE ── rope_qout ───→ Q[..., 512:]
  两段已在同一块存储 → 取完整 Q 的视图 → FlashMLA
```

可以把它想成拼一个 5 格的向量。分离路径先写出 3 格和 2 格，再把五个值抄到一块新空间。直写路径先留出 5 格，第一个算子填前 3 格，第二个填后 2 格。现场代码里，`transpose(0, 1)` 将输出切片呈现为 BMM 需要的 `[H, T, 512]` 视图，数据仍写进同一块缓冲区。`adjacent_q_all()` 到后端再核对两段的步幅、地址和存储，确认每行相邻后返回完整视图；条件不符则走实际拼接。

**卡片 03 和卡片 04 会同时生效吗？** 对**同一次 MLA 前向、同一份 Q**，卡片 03 的 LightOp 融合路径和卡片 04 的 `MLA_QCAT` 直写路径是互斥的。对整次请求，两种优化可以在不同的调用里各自命中。

| 这次 MLA 前向选中的路径 | Query 怎么得到 |
|---|---|
| 卡片 03 的 LightOp 融合成功 | LightOp 已生成完整 Q 并写好 KV，FlashMLA 直接接收完整 Q |
| 未选 LightOp 计划，且卡片 04 直写条件满足 | BMM 和 RoPE 写进同一个 Q 缓冲区，后端直接取视图 |
| 两边条件都没满足 | 仍可能需要实际拼接，符合草稿专用布局时可用 `DRAFT_CONCAT`，否则走通用拼接 |

所以，**一份 Q 的拼接收益算一次**。同一套服务同时开启两个开关，表示两条路径都可以候选，单看脚本无法判断哪条在某个阶段、某个层或某个 batch 实际命中。若 LightOp 计划已选中但后续布局检查失败，这次调用也可能走回退。

**4. 为什么快**

- **`MLA_QCAT` 省掉一整次 Q 的复制。** 以一个 rank 有 64 个 head、一次算一个 token 为例，完整 BF16 Query 大小是 `64 × 576 × 2 B = 72 KiB`。分离拼接要读 72 KiB、再写 72 KiB。直写命中时可省掉这 **144 KiB 逻辑读写**和一次拼接 kernel。最终 Q 缓冲仍需分配，BMM 和 RoPE 也仍需计算。实际 HBM 流量受缓存命中影响。
- **`DRAFT_CONCAT` 优化必须发生的复制。** 它为符合特定布局的 GLM-5.3 草稿端输入提供 Triton 拼接 kernel，会读两段输入并写完整 Q。现场新旧容器里这份 Triton 实现一致，旧版也有通过 `SGLANG_GLM_OPT_DECODE=1` 启用它的入口。通用拼接还可能使用已有的自定义算子，`torch.cat` 是回退之一。

已对照容器源码和启动配置，实际命中层数、节省的 HBM 流量和单项延迟收益待运行时 trace 核验。

**5. 通用性与适用条件**

**`Tier 1` 通用思路**是先明确下游需要的最终布局，再判断各生产者能否直接写入目的切片。**`Tier 2` 的具体应用**是 MLA 的 512 + 64 维 Query 直写。现场路径受 BF16、并行布局、注意力后端和 LightOp 路径选择等条件约束。草稿专用 Triton 拼接还限定了 `gfx938`、特定 shape 和 stride，以及 batch 1–5 的 Draft Decode 或 `DRAFT_EXTEND_V2` 路径。

**6. 源码与实操**

| 容器内入口 | 看什么 |
|---|---|
| `sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:212`、`:940`、`:1035` | BMM 的 `out=`，卡片 03 计划未选时怎样分配最终 Q，以及 RoPE 怎样写入最后 64 维 |
| `hcu_ops/__init__.py:144` | `adjacent_q_all()` 怎样确认两段共享存储，再返回完整视图 |
| `sglang/srt/layers/attention/dsa_backend.py:2424` | 草稿 Triton 拼接、零复制视图和通用拼接的选择顺序 |
| `sglang/kernels/ops/attention/concat_mla_hcu.py:10` | Triton kernel 如何读取两段并写出完整 Q |

实际读 trace 时，先区分这次调用属于 **LightOp 完整 Q、MLA_QCAT 直写、实际拼接**中的哪一种，再比较 kernel 次数和延迟。

#### 【卡片 05】 定制 MoE 门控与 Decode Indexer 融合

**相关配置** `SGLANG_HCU_FUSED_GATE=1` & `SGLANG_HCU_OPT_MQA_TOPK=1`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 接入 + `hcu_ops/_C.so` 专有闭源扩展）

**1. 模型位置与优化目的**

这张卡有两个独立的优化，都涉及 Top-K，但选的对象不同。

| 在总图的位置 | 选什么 | 结果交给谁 |
|---|---|---|
| **FFN 的 MoE 路由入口**，在 Router 打分投影之后、EP Dispatch 之前 | 每个 token 从 256 个路由专家中选 **8 个专家** | 专家 ID 给 Dispatch，路由权重给专家结果合并 |
| **Attention 的 DSA Indexer 支路**，在 FlashMLA 正式注意力之前 | 从当前 query 可见的位置中选最多 **2048 个历史 token** | 把选中的位置转换为 KV 槽位，供 FlashMLA 读取 |

目的分别是**减少小 batch 下的专家路由后处理**，以及**缩短长上下文下的 Indexer 打分和 Top-K 处理**。两条路径使用已编译的 `hcu_ops` 扩展，现场新版 `D.sh` 显式开启了两个开关。

**2. 基础操作**

**先看整体：MoE 在 FFN 里怎么走？**

GLM-5.3 的前 3 层用 Dense MLP，后 75 层在同一个 FFN 位置用 MoE。每个专家都可以先理解成一个较窄的 MLP，内部还是卡片 02 学过的 `gate_up_proj → SiLU×Mul → down_proj`。MoE 多出来的是 **Router 选专家、Dispatch 送 token、Combine 合并结果**。

```mermaid
flowchart TB
    X["Attention 残差相加 → FFN 入口 RMSNorm"]
    X --> R["Router + Gate · 给 256 个路由专家打分<br/>每个 token 选 8 个，得到专家 ID 与合并权重"]
    X --> S["共享专家 MLP × 1<br/>每个 token 都执行"]
    R --> D["EP Dispatch<br/>按专家 ID 把 token 送到对应专家"]
    X -->|"用于专家计算的隐藏状态"| D
    D --> E["选中的 8 个路由专家 MLP<br/>各自计算输出"]
    E --> C["Combine<br/>按路由权重汇总 8 份专家输出"]
    R -.->|"合并权重"| C
    C --> A["路由专家输出 + 共享专家输出"]
    S --> A
    A --> O["FFN 输出 → 残差相加 → 下一层"]
    classDef gate fill:#e7f1ff,stroke:#3868a5,color:#162f4d
    class R gate
```

读图时可以只跟一个 token。它同时进入两条支路。**共享专家**直接处理这个 token，**路由支路**先选 8 个专家，然后把这个 token 的隐藏状态送给它们。8 个专家用各自的权重计算，输出按 Gate 给出的系数加权相加，再和共享专家的输出相加。无论走哪条路线，最终交回的都是一个 **6144 维**的 FFN 输出，和原来的 Dense FFN 一样接残差。

图里的 **Router Gate** 决定 token 去哪些专家。专家 MLP 自己的 **`gate_proj`** 则参与 SiLU×Mul，调节专家内部的特征。卡片 05 优化的是图中蓝色节点里**打分投影之后的专家选择和权重处理**。[GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**A. MoE Gate：先给 256 个专家打分，再选 8 个**

对主干 MoE 层里的一个 token，Router 先用自己的权重把 6144 维隐藏状态投影成 256 个 logits，每个 logit 对应一个路由专家。然后 Gate 处理这些值：

1. 对各 logit 做 **sigmoid**，得到专家原始分数。
2. 给原始分数加上每个专家的 **correction bias**，用校正后的分数选 Top-8。
3. 按选出的 ID 取回**原始 sigmoid 分数**，在选中的 8 个专家之间归一化，得到合并权重。GLM-5.3 配置里的路由缩放系数是 2.5，实现可以根据参数在 Top-K 输出时应用，或在后续合并时应用。

例如用 **3 选 2** 做一个缩小版。原始分数为 `[0.80, 0.60, 0.55]`，校正偏置为 `[0, 0, 0.10]`，选专家时比较 `[0.80, 0.60, 0.65]`，于是选中第 1、3 个专家。合并权重从原始分数 `0.80、0.55` 计算，归一化后约为 `0.59、0.41`（应用缩放之前）。校正偏置改变入选名单，专家输出的加权使用选中专家的原始分数。独立的共享专家也执行自己的 MLP，并参与最终输出合并。[GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

```text
隐藏状态 → Router 投影 → sigmoid → 加偏置后选 Top-8 → 专家 ID → EP Dispatch
                                      └→ 取原分数、归一化 → 合并权重
```

**Router 的分数已经能排序，为什么还要加偏置？** 原始分数衡量的是「这个 token 和这个专家有多匹配」。校正偏置处理的是「许多 token 合在一起，哪些专家被选得过多或过少」。例如很多 token 都给专家 A `0.81`、专家 B `0.80`，单看每个 token 都会选 A，最后可能是 A 积压、B 空闲。训练时，如果这种偏斜长期持续，被频繁选中的专家还会得到更多训练机会。

DeepSeek-V3 技术报告描述的办法是，训练时下调过忙专家的偏置，上调偏冷专家的偏置。例如 A 加 `-0.02`，B 加 `0.01`，选专家时就比较 `0.79` 和 `0.81`，这个 token 可以改选 B。入选后，合并权重仍用原始分数计算。现场推理路径读取 checkpoint 中的偏置值，请求到来时不会按当前卡上的排队情况重算这份偏置。卡片 05 优化的是执行这套规则的 kernel。[DeepSeek-V3 技术报告，第 2.1.2 节](https://arxiv.org/pdf/2412.19437#page=9)

**B. DSA Indexer：先对可见位置打分，再选 Top-2048**

接上卡片 03 的 Attention 图。**Indexer 和 FlashMLA 是现场同一个注意力层里的两段计算**。需要重算索引时，这一层先用 Indexer 选位置，再用 FlashMLA 算注意力输出。复用索引的层拿已有的位置列表，继续执行自己的 FlashMLA。

| 组件 | 现场用的 head | 每个 head 在做什么 | 交给下一步什么 |
|---|---|---|---|
| **DSA Indexer，选位置** | **32 个查询 head，每头 128 维** | 针对同一个历史位置，32 个查询 head 都和该位置的一份 Index-K 比较。各头分数聚合成这个位置的一个筛选分数 | 一份 Top-2048 位置列表 |
| **FlashMLA，算注意力输出** | **64 个主注意力 head** | 各 head 用自己的 MLA Query，按同一份位置列表读取 MLA KV，分别打分、做 softmax 和加权汇总 | 每个 head 的注意力结果，随后合并并经 `o_proj` 返回模型主干 |

所以这里的 32 和 64 分别数的是两套查询头。**32 个 Indexer head 的输出先汇成一份位置列表，64 个主注意力 head 共同使用这份列表。** 卡片 03 讲的 576 维 Query 属于 FlashMLA 的 absorb 路径。[DeepSeek-V3.2 技术报告，DSA 章节](https://arxiv.org/abs/2512.02556) · [GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

**先用 5 个位置选 2 个看懂这一步。** 假设当前 token 可以看位置 1 到 5，把真实的 Top-2048 缩成 Top-2。每个历史位置都有供 Indexer 打分的一份 **Index-K**，以及供正式注意力读取的一份 **MLA KV**。

| 步骤 | 小例子 |
|---|---|
| Indexer 给候选位置打分 | 当前 token 的 Indexer Query 与 5 份 Index-K 比较，得到分数 `[0.1, 0.8, 0.2, 0.6, 0.3]` |
| Top-K 选位置 | 按这组分数选出位置 `[2, 4]`，把位置交给 FlashMLA |
| 正式注意力算贡献 | FlashMLA 用本层的 MLA Query 只读位置 2 和 4 的 MLA KV，重新打分、做 softmax 并加权汇总。假设最后权重是 `[0.4, 0.6]`，位置 4 就贡献更多 |

这个例子里，Indexer 更看好位置 2，正式注意力仍可以给位置 4 更高权重，因为两者使用的 Query、Key 和计算目的不同。**筛选阶段传给下一步的是位置，正式注意力的权重由 FlashMLA 自己算。** 位置 1、3、5 的 KV 仍保留，之后的 query 可能会选中它们。

**Paged MQA** 可以拆开理解。**Paged** 是按页表找到本请求的历史 Index-K，现场这条分支用 64 token 一页的布局。**MQA** 在这里指多头 Indexer Query 共享每个历史位置的一份 Index-K。得到分数后，**下游 Top-K** 才选出位置，并转换成后端读取缓存用的槽位。

**按页找数据，按 token 打分。** 页是缓存的存储和索引单位。一个请求的逻辑位置连续，实际分配的物理页可以分散在显存里。kernel 先用页表找到物理页，再按页内偏移取出每个可见 token 的 Index-K。假设一页只有 4 个位置，页 A 放位置 1–4，页 B 放位置 5–8。如果位置 2 和 7 的分数最高，Top-2 返回的是 **位置 2 和 7**；如果两名都在页 A，也可以都选页 A 内的 token。现场一页 64 个 token，同样是逐 token 打分和选位。后续的槽位转换再按位置编号找到对应的 MLA KV。

```text
Indexer Query + 分页的历史 Index-K
  → Paged MQA 打分 → logits + sparse_mask
  → Top-K / 槽位转换 → 最多 2048 个位置
  → FlashMLA 读取这些位置的 MLA KV，重新计算正式注意力
```

这里的 `sparse_mask` 是给 Top-K 消费者用的位图，标明分数缓冲中哪些位置已写入、可以读取。**它不是最终的 Top-2048 名单。** 如果有 100k 个可见位置，重算索引时仍要对可见历史打分。GLM-5.3 的 21 个重算索引层和 57 个复用层按配置交替安排，复用层直接沿用前面选出的编号。

**3. 新旧路径**

| 位置 | 旧镜像路径 | 新版开关命中后 |
|---|---|---|
| MoE 路由 | 调用通用的 `moe_fused_gate_hcu`，再由框架按需要处理 DeepEP 的 ID 布局和 padding | `hcu_ops.moe_gate_topk` 针对不分组的 Top-8，融合打分、选择、归一化及 padding ID 处理 |
| DSA Indexer | LightOp Paged MQA 产生分数和位图，配对的 LightOp Top-K 继续处理 | `hcu_ops.mqa_logits` 产生分数和位图，再由 `hcu_ops.sparse_mask_topk_transform` 选位置并转换槽位。满足条件时，打分阶段还可提前生成下游要用的直方图 |

**MoE 侧的变化**发生在 Router 投影之后，原来的投影、EP Dispatch、专家 GEMM 和 Combine 都还会执行。专用 Gate 能给无效 padding 行填上 `-1` 的专家 ID，并用 `_hcu_gate_padded` 标记告诉框架已完成这一步，避免再处理一次。旧版用的也是融合 Gate，新版的差别在于**针对 GLM-5.3 的无分组路由，并把 ID 后处理合进去**。

**Indexer 侧的变化**是把打分和配对的 Top-K 都切到可选的 `hcu_ops` 路径。`mqa_logits()` 返回的还是 logits 和位图。部分小行数的 split Top-K 路径可以在生成 logits 时提前统计分数分桶，下游再消费这份直方图，省掉它自己的第一遍统计；但需要注意，按 `hcu_ops/__init__.py:40–47` 的默认配置，**直方图复用仅在 `group_size=1`（`_MQA_HIST_MAX_ROWS=8`）时启用，而现场 EAGLE-5 Verify 的 `group_size=6` 默认关闭（`_MQA_HIST_MAX_ROWS_G6=0`）**，因为源码注释标明 `G=6` 在 occupancy=1 下 LDS atomics 反而多花 15–100 μs、得不偿失。源码会核对分数张量与长度元数据是否匹配，否则由下游自行完成。打分和最终选位仍是两个调用。

**4. 为什么快**

- **MoE Gate**。固定「不分组、Top-8」可以把通用分组路由和 DeepEP 所需的 ID 处理收进一条专用路径。优化影响的是很多层反复发生的小 batch 路由开销；每个 token 仍按原规则选 8 个路由专家。
- **DSA Indexer**。按长历史从分页 Index-K 取数、打分，并把分数交给 Top-K，是这里的主要工作。新路径针对现场形状分配并行任务，并在 `group_size=1` 小行数场景复用打分时的直方图。**卡片 05 优化重算索引的这一遍，卡片 08 则让可复用的草稿步骤少重算几遍。**

我对照的新旧容器中，`hcu_ops/_C.so` 的 SHA-256 一致，且两版包装层都有上述 API。可确认的新版差别是 **SGLang 新增了生产者和消费者的接入，以及现场打开了对应开关**。单独的延迟收益、运行时覆盖与输出一致性仍需在目标负载下核验。

**5. 通用性与适用条件**

**`Tier 2`（MoE 路由和 DSA）**。可以迁移的是把规则稳定的高频路径做成专用分支，并检查上游和下游能否共享结果。更换模型、硬件或并行布局时，路由规则和算子覆盖需要重新确认。

- **Gate 命中条件**包括 HCU 的 LightOp 分支、专家不分组、Top-8、启用归一化、共享专家未合入此 Gate、无需 EPLB 专家重映射、输入布局符合要求。否则回退到通用 Gate 等原路径。
- **Indexer 命中条件**包括 gfx938 的稀疏 Page-MQA 路径、FP8 Indexer Query 与打包 Index-K、64 token 页、配对的 Top-2048 消费者等。`hcu_ops` 的包装层覆盖 `group_size=1` 或符合配置的 `group_size=6`。这里的 group 是同一请求内一起处理的 query 行，与 MoE 的专家分组无关。条件不满足时回退到 LightOp 或其他原路径。

**6. 源码与实操**

| 容器内位置 | 核对什么 |
|---|---|
| `/workspace/glm53-pd/inf/D.sh:91`、`:96` | 现场开启的两个开关 |
| `sglang/srt/layers/moe/topk.py:1987`、`:2375` | 专用 Gate 的分支条件，padding 标记如何避免重复后处理 |
| `sglang/srt/layers/attention/dsa/dsa_indexer.py:1341`、`:1484` | Indexer 如何生成 logits 和 mask，再交给 Top-K |
| `sglang/srt/layers/attention/dsa/dsa_indexer_metadata.py:231` | Top-K 消费者怎样切到 `hcu_ops` |
| `hcu_ops/__init__.py:15`、`:40–47`、`:82`、`:173` | 直方图复用开关（`G=1` 开、`G=6` 关）、MQA 打分和 Gate 包装接口 |

`hcu_ops` 的底层计算由容器中的预编译扩展执行。本次核对覆盖调用、回退与输入输出边界。做单项 A/B 时可以分别切换两个开关。Gate 对照专家 ID、权重和 padding 行的 `-1`，Indexer 对照同一输入下选出的有效位置和 KV 槽位，再用 trace 比较对应阶段耗时。

#### 【卡片 06】 硬件发射上限与 CTA 切分调优

**相关配置** `SGLANG_HCU_ROPE_MAX_THREADS=2048` & `LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3`  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` HCU RoPE 分片阈值 + `lightop` / `hcu_ops` `HCU_MQA_RPC`）

**1. 模型位置与优化目的**

这张卡在同一层 Attention 里调两个算子的工作切分。**RoPE** 位于 Q/K 的位置分量旋转处，对应卡片 03 的注意力准备。**Paged MQA** 位于 DSA Indexer 的历史位置打分处，对应卡片 05。

RoPE 这一项减少 SGLang 在宿主侧把一次旋转拆成多次 kernel 调用的机会。Paged MQA 这一项调整每个 GPU 线程块处理多少行 query，以便在某些小 batch 场景提供更多可调度的工作块。两项都保留原有的数学计算。

**2. 基础操作**

**先分清线程、CTA 和 CU。** 线程做一小份工作。多个线程组成一个 **CTA**，也叫线程块。GPU 把 CTA 调度到 **CU**（计算单元）上执行。一次 kernel 调用通常发出一组 CTA。**一次调用有多少 CTA**和**每个 CTA 有多少线程**是两个独立的量；某个 CU 可同时驻留多少工作，还受寄存器、LDS 等资源限制。[AMD GPU 编程指南](https://rocm-handbook.amd.com/_/downloads/amd-rocm-programming-guide/en/latest/pdf/#page=38) · [HIP Occupancy 接口](https://rocmdocs.amd.com/projects/HIP/en/develop/doxygen/html/group___occupancy.html)

**A. RoPE 的工作怎么数？**

一个 64 维位置向量有 32 对分量要旋转。举例来说，同一次调用若有 64 个 Q head，SGLang 包装层用 `64 × 64 / 2 = 2048` 作为每个 token 的旋转工作量，用它判断要不要先按 head 拆开。这个数是**包装层的分片判断量**，下层 kernel 可以让同一个线程循环处理多个分量对。

**B. Paged MQA 的「一行」是什么？**

一行表示 **一个 query 位置对一段可见历史 Index-K 的打分任务**。它最后对应一行历史位置分数。比如投机验证时，一个请求可有 6 个 query 位置一起进入此路径，此时可以形成 `group_size=6` 的组。组里的行属于同一请求，可以使用同一份历史页表，但每行的 Query 和因果可见长度仍各自计算。这里的 6 行是投机验证或 Draft Extend 可处理的 query 行，和一页 64 个历史 token、32 个 Indexer head 是三个不同的维度。

**3. 新旧路径**

**A. RoPE：从按 head 分片调用，到允许一次把完整 Q 交给底层。**

在旧容器的 `base.py` 中，包装层阈值写死为 `256`。新版把它做成环境变量，默认仍是 256，现场 `inf/D.sh` 设为 `2048`。以走这条 fallback RoPE 的 **64 head、64 维**调用为例：

```text
阈值 256   → 每片最多 8 个 Q head → 64 个 Q head 分 8 次调用
阈值 2048  → 64 × 64 / 2 正好不超过阈值 → 一次调用传入全部 Q head
```

在 MLA 的共享 K 情况下，分片代码只在第一个调用旋转 K，后续分片只旋转自己的 Q。这里的 **2048 是 SGLang 包装层的分片阈值**。实际 `blockDim` 由底层 host launch 决定，两版镜像的 `sgl_kernel/common_ops.so` 哈希一致。卡片 03 命中 LightOp 的融合 RoPE、或卡片 04 命中 `hcu_ops.rope_qout` 时，会走各自的算子入口。

**B. Paged MQA：把同一组 6 行按 3 行一块划分。**

现场用 `LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3` 指定 **LightOp 的 group-6 路径**每个 CTA 分到 3 行。把历史维度上的其他分块先放一边，可以这样看 query 行方向的区别：

```text
若每 CTA 处理 6 行：[行 0  行 1  行 2  行 3  行 4  行 5]
每 CTA 处理 3 行： [行 0  行 1  行 2] [行 3  行 4  行 5]
```

因此，同一请求的 query 行方向从 1 个工作块变成 2 个。整次 kernel 实际发出多少 CTA，还取决于历史上下文如何切块和具体调度。现场旧镜像的 LightOp 二进制里也有这个开关，我没有确认旧负载实际用了几行，图中的 6 行是对照用的切分方式。

还要先看**卡片 05 选中了哪套 MQA 内核**：

| 当前走的内核 | group-6 每个 CTA 处理几行由谁决定 |
|---|---|
| LightOp 的 grouped Paged MQA | `LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA`，现场显式设为 3 |
| `SGLANG_HCU_OPT_MQA_TOPK=1` 且 `hcu_ops.mqa_logits` 命中 | `HCU_MQA_RPC`，该包装层默认值也是 3 |

**调参优先级提醒**：由于现场 `inf/D.sh` 同时开启了 `SGLANG_HCU_OPT_MQA_TOPK=1`，只要 `hcu_ops.mqa_logits_supported()` 命中，**热路径实际受 `HCU_MQA_RPC`（默认 3）控制**，`LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3` 仅在回退到 LightOp 时才生效。以后调这个参数时要先确认当前走的后端，避免改了不生效的环境变量。

**4. 为什么快**

- **RoPE** 主要有机会省掉包装层拆分带来的多次 kernel 调用。小 batch Decode 里，每次旋转的计算量小，减少 launch 往往比单纯加大线程数更值得关注。上面 8 次到 1 次的对比是针对示例形状推导的调用次数。
- **Paged MQA** 在小 batch 下可能没有足够工作块让更多 CU 同时有活可做。按 query 行切得更细，可以增加可并行调度的块，但也可能降低同一个 CTA 内复用 Index-K 的机会，或者增加启动和调度开销。`3` 是这组形状的切分参数，实际延迟和 occupancy 要从 trace 或微基准核验。

**5. 通用性与适用条件**

**`Tier 1`** 是「遇到小算子时，先检查是否在包装层被拆成许多次 launch，以及 GPU 网格是否提供了足够多的工作块」这个诊断方法。**`Tier 3`** 是现场的 `2048` 阈值和 `3 rows/CTA` 参数。更换硬件、实际每 rank 的 head 数、RoPE 维度、验证行数、batch 或 MQA 后端时，都应按对应路径重新验证。

**6. 源码与实操**

| 位置 | 看什么 |
|---|---|
| `/workspace/glm53-pd/inf/D.sh:86`、`:92` | 两个现场值 |
| `sglang/srt/layers/rotary_embedding/base.py:38`、`:84–149` | 如何用 Q head 数和 RoPE 维度判断是否分片，以及为何共享 K 只旋转一次 |
| `sglang/srt/layers/attention/dsa/hcu_sparse_mqa.py:157–174` | Verify 或 Draft Extend 的 query 行如何组成 group |
| `hcu_ops/__init__.py:45`、`:82–105` | hcu_ops 的 `HCU_MQA_RPC` 与 group-6 行划分 |
| 容器内 `lightop/op*.so` | 已核对其中包含 LightOp 的 `LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA` 参数，两版二进制哈希一致 |

验证时先确认实际命中的算子，再分开测两项。RoPE 对比相同输入下的 launch 次数与 kernel 时延。MQA 固定 group、上下文、batch 和后端，切换每个 CTA 的行数，观察工作块数量、MQA 时延和最终选出的索引。

#### 【卡片 07】 GPU 页式 KV 分配 & 稀疏专家常驻激活核

**相关配置** `SGLANG_LIGHTOP_KVALLOC_KERNEL=1` & 候选 `SGLANG_HCU_PERSISTENT_EP_ACT=1`  
**来源归属** `上游框架 + 海光定制`（基于上游 `paged.py` 页式分配器扩展的海光 LightOp 内核 + `sglang-das` 内置 HCU Triton 候选核）

**1. 模型位置与优化目的**

这张卡包含两个独立的优化。**A 在请求调度侧**，准备本次 forward 的 KV 写入位置。**B 在 Decode 的 MoE 路由专家内部**，位于 DeepEP Dispatch 后、两次专家 GEMM 之间。

| 优化 | 放到前几张卡的流程里 | 要解决的问题 | 现场状态 |
|---|---|---|---|
| **A. LightOp 页式 KV 分配** | 扩展请求 → 分配 KV 槽位 → Attention 写 KV。卡片 03 的缓存写入会使用提前准备好的槽位 | 降低批量续写时生成槽位索引的开销 | 当前 P、D 启动脚本均显式开启 |
| **B. 稀疏专家常驻激活核** | Dispatch → 专家 GEMM① → **SiLU×Mul + INT8 Quant** → 专家 GEMM② → Combine | 低并发时，让激活算子把工作集中在真正分到 token 的专家行上 | 新版源码里的候选，当前启动脚本未开启 |

**2. 基础操作**

**A. KV 页分配是在算「新 token 写到哪里」。**

卡片 05 里的页表用来**找到已有的缓存**。页分配器解决的是续写时**下一批 token 要写哪些槽位**。现场一页有 64 个 token 槽位。为了看清机制，先用一页 4 格的例子：

```text
请求 A 已占物理页 7 的前 3 格，这次需要续写 3 个 token。

新 token ①     → 页 7 的最后一格
新 token ②、③ → 从空闲页列表拿一页，例如页 12，使用它的前两格

分配器输出这 3 个物理槽位编号。后续模型 forward 才把各层的 KV 写进去。
```

扩展分配器根据已有前缀长度、扩展后的序列长度、上一个物理槽位和空闲页列表，优先用旧页尾巴，跨页后分配新页。一次可为 batch 里的多个请求生成槽位，输出的是 `out_indices`，后续会作为 KV 写入位置使用。按页组织还允许同一请求的物理页在显存中分散存放。[SGLang 页式分配器源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/allocator/paged.py)

**B. DeepEP 的专家缓冲按容量留形状，实际有效行数每轮都可能变。**

Decode 的 DeepEP `low_latency` 会把分给本卡专家的 token 按专家放进缓冲。以 GLM-5.3 的 256 个路由专家在 EP8 上均分为例，一卡有 32 个本地专家。第一段专家 GEMM 算出 BF16 的 `gate_up`，在候选分支里形状是 `[32, T_cap, 4096]`。`T_cap` 是每个专家的缓冲行数上限，4096 是 gate 和 up 各 2048 维拼在一起。**有效行数**由 `tokens_per_expert`（此处也叫 `masked_m`）提供。

用 3 个专家、每个预留 4 行做例子。若有效行数为 `[2, 0, 1]`，物理缓冲有 12 行，但有效工作只有 3 行：

```text
专家 0：[有效  有效  填充  填充]
专家 1：[填充  填充  填充  填充]
专家 2：[有效  填充  填充  填充]

逻辑工作行 0 → 专家 0 第 0 行
逻辑工作行 1 → 专家 0 第 1 行
逻辑工作行 2 → 专家 2 第 0 行
```

常驻激活核按这个逻辑次序找有效行，做卡片 02 学过的 `SiLU(gate) × up` 和按行 INT8 量化。算完仍写回该专家原来的物理位置，给第二段专家 GEMM 使用。这里「常驻」指一个 CTA 在**本次 kernel 调用内**可以处理多行，不是整个解码服务始终有 288 个 CTA 留在卡上。

**3. 新旧路径**

| 分支 | 原有路径 | 这项优化改了什么 |
|---|---|---|
| KV 扩展分配 `alloc_extend()` | 开启 `SGLANG_KVALLOC_KERNEL` 时使用原有 `sgl_kernel` 扩展分配核，关闭时走 Triton 分支 | 同时开启 `SGLANG_LIGHTOP_KVALLOC_KERNEL` 且接口可用时，切到 LightOp `hcu_alloc_extend_kernel` |
| 普通单 token 分配 `alloc_decode()` | 走 `sgl_kernel` 的 Decode 分配核或其 Triton 回退 | 这条分支仍由 `SGLANG_KVALLOC_KERNEL` 控制 |
| 专家间激活 | `fuse_silu_mul_quant_ep` 调用 LightOp，原路径已接收专家有效行数 | 候选开关命中时改走 SGLang 内置 Triton 核，固定发射 288 个 CTA，按有效行编号处理 |

常驻激活核的分配方式可以理解为 **步长为 288 的循环**。第 0 个 CTA 尝试处理逻辑行 0、288、576，直到超过有效行总数；第 1 个处理 1、289、577。核内用各专家的有效行数把逻辑编号映射回原缓冲的「专家号 + 行号」，然后做激活和量化。这个实现用固定步长分工，没有单独的动态任务队列。有效行不到 288 时，一些 CTA 仍会发射并很快退出。

**4. 为什么快**

- **KV 分配**。用专用 GPU kernel 一次为 batch 计算扩展槽位，是在同一套预分配 KV 池上替换槽位生成实现。旧版已有 `sgl_kernel` GPU 路径，两版 LightOp `op.so` 的哈希也一致。这里的变化是默认用哪条扩展分配路径，收益要测分配步骤本身的延迟；KV 池容量由其他配置和显存开销决定。
- **常驻激活核**。专家有效行很稀疏时，按有效行编号分工可以减少按容量维度遍历空行的开销。与此同时，固定 288 个 CTA、自身的行号映射以及每个 CTA 读取计数也要花时间。与已有的 masked LightOp 路径相比是否更快、数值舍入是否一致，都需要按实际 `masked_m` 分布验证。现场脚本未启用此候选，不能把它计入新版实测收益。

**5. 通用性与适用条件**

**`Tier 1`** 是页式 KV 分配与页表的管理思路。现场 LightOp 开关只切换 `alloc_extend()`，并依赖总开关 `SGLANG_KVALLOC_KERNEL` 和可用的 LightOp 接口。P、D 两端都设置了开关，某次调用是否命中取决于它走的是哪种分配入口。

**`Tier 2`** 是按有效专家行组织工作的思路，适用于 MoE 的 Expert Parallel（EP）。**`Tier 3`** 是此候选的特化条件和参数，包括 HIP、连续 BF16 输入、32 个本地专家、4096 维 gate/up 合并输出，以及 288 个 CTA。该分支还检查 `tokens_per_expert` 的 dtype 和布局。切换 EP 度数、专家宽度或运行后端时要重新判断覆盖和收益。

**6. 源码与实操**

| 容器内或现场路径 | 看什么 |
|---|---|
| `inf/P.sh:75`、`inf/D.sh:99` | 现场的 LightOp KV 分配配置 |
| `sglang/srt/mem_cache/allocator/paged.py:155–158`、`:205–327` | 两级开关，`alloc_extend` 与 `alloc_decode` 的选择，以及分配后如何消费空闲页 |
| `lightop/kvcacheio.py:7` | LightOp 扩展分配的 Python 包装和预编译扩展调用 |
| `sglang/srt/layers/moe/ep_moe/layer.py:477–558`、`:1981–2029` | 候选 Triton 核怎样找到有效行，及它夹在两次 W4A8 专家 GEMM 之间的位置 |

验证 KV 分配时用「旧页还有空间」和「需要跨页」两种请求对照物理槽位，再测实际 `alloc_extend` 调用。验证候选激活核时，固定相同的 BF16 输入和专家有效行数，核对 INT8 和 scale 的有效行，分别测低并发、负载不均和较满专家三种场景。

---

### 模块 B：少干重复活与算法协同（长上下文 `40k / 100k` 降延迟杀手锏）

#### 【卡片 08】 原生启用 MTP 稀疏索引共享

**相关配置** P、D 两端移除 `index_share_for_mtp_iteration: false` 覆写，使用模型原生的 `true`。现场 EAGLE 分支数为 `--speculative-eagle-topk 1`。  
**来源归属** `模型原生 + SGLang 上游社区`（GLM-5.3 模型原生 `config.json` 特性 + 上游 `eagle_worker_v2.py` 与 PD 索引共享支持）

**1. 模型位置与优化目的**

回到卡片 03 的投机解码链路。这项发生在 **MTP / NextN 草稿层的 DSA Indexer**。同一轮里，草稿层可能连着执行多次前向。开启 IndexShare 后，后续草稿前向可以复用已有的 **Top-2048 位置编号**，省去各自从长历史重新扫描 Index-K、打分和选位置的开销。

**2. 基础操作**

卡片 05 把 DSA 讲成两段。第一段是 Indexer 选历史位置，第二段是 FlashMLA 按位置读取 MLA KV 并算注意力。这张卡复用的是**第一段的结果**。例如把 Top-2048 缩成 Top-2，假设种子是 `[17, 42]`，各次草稿前向可以直接用这两个编号找缓存。它们仍然用当前自己的 Query 算注意力权重，所以不同草稿位置对 17、42 的权重可以不同。

| 共享的位置 | 在什么范围共享 | 复用的是什么 |
|---|---|---|
| **GLM-5.3 主干跨层共享**（卡片 03、05） | 同一次主干前向中的不同层 | 前一个计算索引的层选出的历史位置 |
| **MTP 迭代共享**（卡片 08） | 同一轮投机解码的多个草稿前向 | 草稿阶段已有的历史位置列表 |

`--speculative-eagle-topk 1` 是**每步草稿只有一条候选分支**。DSA 的 Top-2048 则是**这个 query 看哪些历史位置**。worker 要求单分支是为了让各次前向的请求行与要复用的索引行保持对应。[GLM-5.3 官方配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [SGLang GLM-5.3 部署说明](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/GLM/GLM-5.3.mdx)

**3. 新旧路径**

旧部署记录中的 P、D 启动命令都将模型原生的 `true` 覆写为 `false`，草稿前向各自做索引选择。现版 P、D 脚本移除了覆写，现场 W4A8 模型配置核对为 `index_share_for_mtp_iteration=true`、`index_topk=2048`。

开启后，要区分**第一轮**和**后续轮**：

```text
第一轮
  P 端 Prefill 收尾，MTP 侧处理前缀最后位置
    → 把该位置的 Top-2048 种子放进 PD 元数据
    → D 端接收并在需要时映射到自己的 KV 槽位
    → 本轮 Draft Decode 复用这份索引

后续轮
  D 端主模型 Verify
    → Draft Extend 从每条请求最后接受的位置抓取 Top-2048
    → 存进下一轮的 draft input
    → 下一轮 Draft Decode 复用
```

这里的「种子」是一行**位置编号**，和前缀的 MLA KV、Index-K 缓存是分开的数据。P/D 是不同的缓存池，跨机时传请求相对位置，达到映射条件时 D 端按本地请求到槽位的映射表转换。种子缺失时，同轮内可以由第一次草稿前向重新选出索引，给后续前向复用。源码会在轮次结束时清掉本轮携带状态，下一轮用对应的新种子。

**4. 为什么快**

对 100k 上下文，重新选位置意味着读取大量历史 **Index-K**，给候选位置打分，再选 Top-2048。草稿步拿到可用索引后，可以跳过这条昂贵的 Indexer 路径，并继续执行自己的 MLA 注意力、KV 写入和后面的 MoE。**卡片 05 优化一次索引重算，卡片 08 减少草稿端重算的次数。**

现场 `5 / 1 / 6` 的 EAGLE 配置在已核对的新版 worker 中，对应草稿循环内 4 次 `draft_runner.forward()`。有有效种子的前向可以使用已有列表，同时还要考虑 Draft Extend 更新种子的开销。不能仅用「5 步省 4 步」推整轮或端到端收益。手册中的新旧整套步时差包含多项改动，卡片 08 的单项收益需要 trace 或单变量 A/B 核验。

**5. 通用性与适用条件**

**`Tier 2`（支持索引复用的稀疏注意力 + MTP/EAGLE）**。现场需要模型配置启用、EAGLE 单分支，以及 P/D 对种子宽度和索引表示一致。移植时还要核对请求行的顺序、本地 KV 槽映射和缺种子后的回退。

同轮草稿共用候选位置，可能与每个草稿 Query 独立重新排名得到的集合不同。这是模型提供的草稿复用机制，部署验收时可同时对比接受长度、输出质量和时延。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| 现场 `inf/P.sh`、`inf/D.sh` 与模型 `config.json` | 确认两端覆写、EAGLE 分支数、Top-K 宽度 |
| `sglang/srt/speculative/eagle_worker_v2.py:316`、`:1013`、`:1193` | 怎样开启共享，怎样准备首轮与后续轮的种子 |
| `sglang/srt/disaggregation/utils.py:77`、`speculative/eagle_disaggregation.py:59` | PD 元数据宽度以及跨机位置如何映射到本地槽 |
| `sglang/srt/layers/attention/index_topk_share.py:66`、`models/deepseek_nextn.py:275` | 草稿循环如何携带、消费和清理索引 |

验证时固定上下文、batch 和草稿步数，观察 Draft Decode 中 Paged MQA/Top-K 调用是否减少，同时记录 Draft Extend、整轮耗时和接受长度。

#### 【卡片 09】 Prefill 混合精确 Top-2048

**相关配置** 现场 P 端 `SGLANG_HCU_EXACT_TOPK_HYBRID=1`，D 端为 `0`。  
**来源归属** `海光 DAS/HCU 定制`（`sglang-das` 内置 HIP C++ JIT `topk_v2_hybrid.cuh` + LightOp 精确回退）

**1. 模型位置与优化目的**

这张卡在 **P 端 Prefill 的 DSA Indexer** 内，位于**分数已经算出之后、位置交给稀疏注意力之前**。Indexer 的每一行是「一个 query 对所有可见位置的分数」。Top-K 要从这行里找出分数最高的一批位置。长输入时，很多 query 行都要做这一步。卡片 09 用直方图先定位选择边界，把精确比较集中到边界附近，减轻长行 Top-2048 选择的开销。

**2. 基础操作**

**直方图先数每个分数区间有多少候选。** 用 6 个分数选 Top-3 举例。位置 1 到 6 的分数是 `[0.93, 0.86, 0.81, 0.73, 0.42, 0.11]`。从高到低数桶：

| 分数区间 | 有哪些位置 | 怎么处理 |
|---|---|---|
| 0.90 及以上 | 位置 1 | 已经确定入选 |
| 0.80 到 0.90（不含 0.90） | 位置 2、3 | 这是填满 Top-3 的边界桶，两条都拿 |
| 低于 0.80 | 位置 4、5、6 | 排除 |

如果只选 **Top-2**，边界桶里就只剩一个名额，必须拿原始分数 `0.86` 和 `0.81` 精确比较，选位置 2。**粗桶决定把精确比较集中在哪里，最后的排名还看原始分数。** 实现里按 FP16 粗粒度划桶，再用原始 FP32 分数处理边界候选。例子里的小数区间用于展示选桶过程。

Prefill 的 `RAGGED` 表示每行有各自的有效区间。比如同一段 prompt 里越靠后的 query 越能看到更长的历史，多请求拼批时各行的起点和长度也会不同。内核按 `row_starts` 和 `lengths` 处理有效分数，再用 `offsets` 把选中位置换算成后端使用的扁平 KV 索引。这和卡片 05 按页表转换位置的 Decode 路径是不同的接口。

**3. 新旧路径**

| 路径 | 一行分数怎么处理 |
|---|---|
| 已有 LightOp 精确路径 | 直接调用 `fast_topk_transform_ragged_fused`，选择位置并转换索引 |
| 新版 Hybrid 快路径 | 按粗粒度直方图找阈值桶，保留高于边界的分数，用原始 FP32 分数分类并精确选出边界桶中剩下的位置 |
| 某一行超出快路径条件 | 比如边界候选太多、收集结果不足以填满 Top-K，就给该行写 `-2`，交给 LightOp 精确路径处理 |

```text
Indexer 给出的 FP32 分数
  → 粗直方图定位 Top-K 边界桶
  → 高分位置直接保留，边界内用原始分数精确选
  → 成功行给出结果，需回退的行标记为 -2
  → GPU 上把成功行的回退长度设成 0
  → 调用 LightOp，再按行合并两边结果
```

现场包装代码会**发起回退调用**，只把标记行的原始长度给 LightOp 做实质的长行选择。默认快速路径在 GPU 上生成标记、计算回退长度并合并结果，宿主无需读回标记再决定哪些行要重算。开启额外验证时会再跑参考路径并对结果做检查。内核也有短行分支，当一行可见位置少于等于 2048 时，直接返回所有有效位置，剩余槽位填充。

**4. 为什么快**

粗直方图可以快速确定哪些高分位置肯定入选、哪些低分位置可以丢掉，把**需要精确选择的候选集**压到阈值桶附近。源码里较短行可以把向量留在寄存器中复用，长行的 streaming 路径会读取两遍分数：一遍统计，一遍收集。因此收益来自减少后续精细比较的范围，以及让回退的重型工作集中在少数需要它的行。实际回退比例、内核时延和 TTFT 改善要用现场 trace 或单开关 A/B 核验。

**精确**指选出的值满足对原始分数的 Top-K 条件。遇到完全相同的边界分数，具体选中哪个位置还取决于并列规则。若验收要求与 LightOp 的索引集合完全一致，需要用真实分数覆盖并列与回退场景做对照。卡片 09 保留每行选择的精确性，卡片 08 则在草稿阶段复用一份已有结果，两者是不同的加速方式。

**5. 通用性与适用条件**

**`Tier 2`（DSA Prefill 的精确 Top-K）**。它依赖 ragged 输入表示、Top-2048、HCU 上的 SGL Kernel 后端和融合 Top-K 开关，具体包装还检查 FP32 分数、连续性、步幅和元数据 dtype 等条件。不满足时沿用已有精确路径。

**`Tier 1`** 是「可证明边界的快路径 + GPU 行级标记 + 精确回退」的设计思路。现场将它用于 P 端，Decode 的 PAGED 索引路径见卡片 05。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| 现场 `inf/P.sh:96`、`inf/D.sh:101` | P 端开、D 端关 |
| `sglang/srt/layers/attention/dsa/dsa_topk_backend.py:103–115` | SGLang 在什么情况下选择 ragged Hybrid |
| `sglang/srt/layers/attention/dsa/hcu_exact_topk_hybrid.py:20–81` | HIP C++ JIT 编译、按行识别 `-2`、回退合并和可选参考校验 |
| `sglang/srt/layers/attention/dsa/_hcu_topk/topk_v2_hybrid.cuh:211–257` 与同目录 `topk_impl_hybrid.cuh` | 短行直接选、寄存器与 streaming 分支、直方图及边界精确选择 |

现场 `SGLANG_HCU_EXACT_TOPK_VERIFY_CALLS` 为 0，脚本未开启附加的 LightOp 对照。单项验证可以先对齐索引集合，再统计快速路径命中、回退比例、Top-K 时延和 P 端 TTFT。

---

### 模块 C：少空等、别偏科（PD 流水线、多卡通信与调度均衡）

#### 【卡片 10】 命中前缀提前 RDMA 发送

**相关配置** `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1`  
**来源归属** `SGLang 上游社区`（上游 PD Prefill 调度器 `prefill.py` 原生特性，新版默认已开启）

**1. 模型位置与优化目的**

位于 **PD 分离链路中 P 端 Prefill 调度器与 Mooncake RDMA 发送器之间**，在请求刚匹配完 Prefix Cache（Radix Cache）、**当前步未命中尾部的 Prefill 前向尚未提交 GPU 之前**触发。

目的是在开启 Prefix Cache（例如 `40k/200 PC90%`、`100k/1k PC90%`）时，把已经算好并驻留在显存里的命中前缀 KV 提前通过 RDMA 发往 D 端，让这段巨量数据传输与未命中尾部的计算**重叠（Overlap）**，直接压缩首字延迟（TTFT）。

**2. 基础操作**

在 PD 分离部署里，一条命中的长请求会被拆成两部分：
- **命中前缀（Device-resident prefix）**：例如 `100k` 输入中前 `90k` token 的 MLA KV（以及对应的 DSA Index-K）已在 P 端 Radix Cache 显存里，**不需要重算**，但 D 端没有这份缓存，必须经 Mooncake RDMA 拷贝过去。
- **未命中尾部（Uncached tail）**：后 `10k` token 需要在 P 端做一次正常 Prefill 前向，算出新的 KV 后再发给 D 端。

发数据前要处理两个边界问题：
1. **页对齐（Page alignment）**：现场页大小是 `64` token，提前发送的终点 `cached_end` 必须按 `64` 整数倍对齐，保证后续 `start_send_idx` 精确衔接不丢页、不重复。
2. **并发读写防竞态（Event 同步）**：在 overlap 调度下，前一个 step 的 Prefill GPU 核可能还在往某些刚插入的前缀页写数据；如果 RDMA 网卡不等 GPU 写完就直接读显存，D 端会收到半截脏数据。

**3. 新旧路径**

```text
旧路径（串行暴露传输延迟）
  P 端查 Radix Cache 命中 90k
    → 计算未命中尾部 10k（此时 RDMA 网卡基本空闲）
    → 尾部算完后，一次性通过 RDMA 发送全部 100k KV → D 端开始首步 Decode

新路径（Early-Send，计算与传输重叠）
  P 端查 Radix Cache 命中 90k（页对齐到 cached_end）
    → 若开 overlap：在 forward_stream 记录 CUDA/HIP Event 交给发送器
    → 立刻异步发起前 90k KV 的 RDMA 发送（last_chunk=False）
    → 与此同时，GPU 并行计算后 10k 尾部 Prefill
    → 尾部算完，仅补发最后 10k KV + aux 元数据（last_chunk=True）→ D 端立刻开跑
```

对照 `prefill.py:2040–2080`：`maybe_send_cached_prefix_chunk()` 先计算驻留显存的前缀长度 `len(req.prefix_indices) - req.host_hit_length`；若同时启用了卡片 11 的 `stream_dsa_index_k` 且开启 Radix Cache，还会经 `_dsa_protected_page_end()` 截断到受保护的页边界（防止后续 radix insert 释放替换掉正在传输的尾部私有页）；随后在 `self.forward_stream` 上记录事件 `ev` 并传给 `req.disagg_kv_sender.set_source_event(ev)`，最后调用 `send_kv_chunk(req, last_chunk=False, end_idx=cached_end)`。

**4. 为什么快**

把原本串行加在 TTFT 上的两段耗时 $T_{\text{tail\_compute}} + T_{\text{prefix\_rdma}}$，压成了近似 $\max(T_{\text{tail\_compute}},\; T_{\text{prefix\_rdma}})$。以 `100k` 上下文 `PC90%` 为例，90% 命中前缀的传输时间原本完全暴露在尾部算完之后，现在与后 10% 的计算并行隐藏。需注意：`P.sh:63` 与 `D.sh:67` 都导出了该变量，但实际执行逻辑位于 P 端调度器；且若 P 端关闭 Radix Cache（`--disable-radix-cache`）或前缀未命中，该函数会直接返回，零额外开销。单项 TTFT 收益待 `PC90%` 场景单开关 A/B 核验。

**5. 通用性与适用条件**

**`Tier 2`（PD 分离 + Prefix Cache 场景通用）**。源码级限制（`prefill.py:2040–2070`）：
- 需要开启 Radix Cache 且有设备端命中前缀（排除仍在 Host 内存中的 `host_hit_length`）；
- `req.pending_bootstrap` 必须已完成握手；
- `cached_end` 必须整除物理 `page_size`（现场为 `64`），否则直接跳过提前发送，退回常规末尾全量发送。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/P.sh:63` | 现场显式开启（新版 SGLang 默认已为 `True`） |
| `sglang/srt/disaggregation/prefill.py:2030–2081` | `_dsa_protected_page_end()` 与 `maybe_send_cached_prefix_chunk()` 的边界、事件记录与提前发块逻辑 |
| `sglang/srt/disaggregation/prefill.py:2082–2120` | `send_kv_chunk()` 如何推进 `req.start_send_idx` 衔接后续尾部 |

已对照容器源码核验。单项验证可在 `40k/200 PC90%` 或 `100k/1k PC90%` 场景对比开关 `0/1` 时的 P 端 TTFT，并抓发送线程时间线确认 `last_chunk=False` 的 RDMA 是否与尾部前向并行。

#### 【卡片 11】 流式发送 DSA Index-K

**相关配置** `SGLANG_DISAGG_STREAM_DSA_INDEX_K=1`（配合 P 端 `--enable-dsa-cache-layer-split`）  
**来源归属** `上游 PD 框架 + 海光 DAS 扩展`（基于上游 Mooncake PD 传输与 LayerSplit 机制，在 `sglang-das` `mooncake/conn.py` 扩展了随 chunk 流式发送 DSA Index-K）

**1. 模型位置与优化目的**

位于 **P 端 Mooncake PD 发送器（`mooncake/conn.py`）的 chunk 发送循环内**，专门处理 **DSA Index-K** 的跨机传输时机。

GLM-5.3 除了 78 层 MLA KV Cache，还有 **21 个主干 full Indexer 层（加 1 层 MTP）** 各自的 **DSA Index-K** 缓存需要传给 D 端。旧路径把所有 Index-K 憋到请求的**最后一块（`is_last_chunk`）**才一次性发送；打开本开关后，P 端每发完一块 MLA KV（无论是卡片 10 的提前命中前缀块，还是 Chunked Prefill 切出的 `32,768` token 中间块），顺手把这一块对应的 DSA Index-K 一起流式发给 D 端，进一步隐藏传输延迟、削平尾段 RDMA 突发拥塞。

**2. 基础操作**

在现场 P 端（`CP8` + `--enable-dsa-cache-layer-split`）下：
- **MLA KV** 和 **LayerSplit 归属的 DSA Index-K** 共用同一套物理页编号（`prefill_kv_indices`），因此当一个 `100k` 请求按 `chunk=32,768` 分成 `32,768 + 32,768 + 32,768 + 1,696` 四块执行 Prefill，或先命中 `90k` 前缀再算 `10k` 尾部时，每一块算完/命中时，该块对应的 MLA KV 与 DSA Index-K **物理页均已就绪**。
- 在 Mooncake 发送线程（`transfer_worker`）里，普通 KV 走 `send_kvcache`，而 DSA Index-K 作为附加状态（`StateType.DSA`）由 `maybe_send_extra()` 负责传输。

**3. 新旧路径**

```text
旧路径（stream_dsa_index_k = False，末尾一次性发送）
  Chunk 1 (32k) 算完 → 发 Chunk 1 MLA KV   （Index-K 暂不发）
  Chunk 2 (32k) 算完 → 发 Chunk 2 MLA KV   （Index-K 暂不发）
  Chunk 3 (32k) 算完 → 发 Chunk 3 MLA KV   （Index-K 暂不发）
  Chunk 4 (尾部) 算完 → 发 Chunk 4 MLA KV + 一次性补发全部 100k Index-K → 发 aux 通知 D 端

新路径（stream_dsa_index_k = True，随每个 KV 块流式发送）
  Chunk 1 (或提前命中前缀) → 发本块 MLA KV + 立即流式发本块 Index-K
  Chunk 2 (32k) 算完       → 发本块 MLA KV + 立即流式发本块 Index-K
  Chunk 3 (32k) 算完       → 发本块 MLA KV + 立即流式发本块 Index-K
  Chunk 4 (尾部) 算完      → 发本块 MLA KV + 仅发最后一块 Index-K + aux → D 端立刻开跑
```

核对 `mooncake/conn.py:2758–2772`：关闭时 `final_state_indices` 仅在 `kv_chunk.is_last_chunk` 为真时非空；开启后只要 `len(kv_chunk.prefill_kv_indices) > 0`，每块都会以 `dsa_chunk=kv_chunk` 调 `maybe_send_extra()`，提前把本块涉及的 DSA Index-K 页送出。

**4. 为什么快**

1. **减少尾段暴露传输量**：对于 `100k` 请求，原本最后一块算完后还要补发整段 `100k` 的全部 Index-K；开启流式后，前几块（或提前命中的前缀块）的 Index-K 已在计算间隙传完，最后一块只需发最后几千个 token 的 Index-K。
2. **平滑 RDMA 带宽峰值**：避免多请求同时在尾段集中爆发大包挤压网卡队列。
与卡片 10 配合时，需通过 `prefill.py:2030–2038` 的 `_dsa_protected_page_end` 限制提前发送范围，避免 Radix 树中途回收替换未保护的尾部页。单项 TTFT 收益待长上下文多 chunk / `PC90%` 单开关 A/B 核验。

**5. 通用性与适用条件**

**`Tier 2`（PD 分离 + DSA/NSA LayerSplit 通用）**。`mooncake/conn.py:260–272` 与 `:1702–1711` 明确列出了全部准入条件（任一不满足自动回退到末尾一次性发送）：
- P 端开启 `SGLANG_DISAGG_STREAM_DSA_INDEX_K=1`、`--enable-dsa-cache-layer-split` 且 `attn_cp_size > 1`；
- `StateType.DSA` 在传输状态中，且不含 `StateType.PD_HIDDEN`；
- 关闭 staging buffer（`not self.enable_staging`）、P/D 两端均无 DCP（`dcp_size == 1` 且 `peer.dst_dcp_size == 1`）、未开 HiCache / 统一内存 / HiSparse；
- 目标请求无 D 端前缀复用（`not req.decode_prefix_len`）。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/P.sh:64`、`:105` | 开关与 `--enable-dsa-cache-layer-split` 配对 |
| `sglang/srt/disaggregation/mooncake/conn.py:256–272`、`:1702–1711` | `self.stream_dsa_index_k` 与 `_can_stream_dsa_for_req()` 全部准入条件 |
| `sglang/srt/disaggregation/mooncake/conn.py:2758–2772` | `transfer_worker` 如何把每块 `kv_chunk` 传给 `maybe_send_extra(..., dsa_chunk=kv_chunk)` |
| `sglang/srt/disaggregation/prefill.py:2030–2038` | 与卡片 10 联动的受保护页边界 `_dsa_protected_page_end()` |

底层 RDMA 传输引擎开源仓：[HYGON-AI/mooncake-das](https://github.com/HYGON-AI/mooncake-das)。已对照容器源码核验。验证时可在 `100k` 冷启（4 块 chunk）或 `PC90%` 下分别开关 `0/1`，观察最后一块算完到 D 端收到 `KVPoll.Success` 的尾段传输耗时。

#### 【卡片 12】 Prefill CP-v2 交错切分

**相关配置** `--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave`（配合 `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1`）  
**来源归属** `SGLang 上游社区`（上游统一 CP-v2 接口与全 CP rank 并行发送特性，替代旧版 `--enable-nsa-prefill-context-parallel`）

**1. 模型位置与优化目的**

位于 **P 端 Prefill 节点的 8 卡序列并行（Context Parallel, CP8）切分与聚合层**，作用于整个长上下文 Prefill 过程。

超长输入（`40k / 100k`）单卡放不下且算得慢，需要把 token 序列切给 8 张卡并行算 Attention 和 Indexer。由于自回归大模型有**因果掩码（Causal Mask）**——靠后的 token 要看的历史远比靠前的多——如果按连续段落切分，8 张卡会严重忙闲不均。`interleave`（交错切分）让 8 张卡分摊到的平均历史长度几乎完全一致，同时把启动参数从已弃用的旧 NSA 专用参数迁到统一的 **CP-v2** 接口。

**2. 基础操作**

**为什么因果掩码会导致连续切分严重偏科？**
用一条 `100k` 序列分给 8 张卡举例：
- **连续切分**：`cp0` 拿第 `0 ~ 12.5k` 个 token，平均每个 token 只需要看前面 `6.25k` 个历史 token；而 `cp7` 拿第 `87.5k ~ 100k` 个 token，平均每个 token 要看前面 **`93.75k`** 个历史 token！`cp7` 的 Attention 与 Indexer 计算量是 `cp0` 的 **15 倍**，前 7 张卡算完只能干等 `cp7`。
- **交错切分（`interleave`，见 `interleave.py:16–26`）**：以 4 卡简化举例，每张卡每隔 4 个 token 拿 1 个：

```text
原始序列：token0, token1, token2, token3, token4, token5, token6, token7, ...

cp0 分到：token0, token4, token8,  token12, ...
cp1 分到：token1, token5, token9,  token13, ...
cp2 分到：token2, token6, token10, token14, ...
cp3 分到：token3, token7, token11, token15, ...

Attention 前通过 all-gather 汇齐完整 K/V（或 Index-K）并还原原始顺序：
          token0, token1, token2, token3, token4, token5, token6, token7, ...
```

8 张卡时，每张卡每隔 8 个 token 取 1 个，各卡拿到的 token 均匀覆盖从头到尾，平均可见历史长度几乎都是 `~50k`，天然负载平衡。

**3. 新旧路径**

| 维度 | 旧版启动参数（已弃用） | 新版 CP-v2 参数（现场 `inf/P.sh:104`） |
|---|---|---|
| 启动标志 | `--enable-nsa-prefill-context-parallel --nsa-prefill-cp-mode round-robin-split` | `--attn-cp-size 8 --enable-prefill-cp --cp-strategy interleave` |
| 架构接口 | NSA 专用旧分支，逐步停止维护 | 统一 `ContextParallelStrategy`（`InterleaveCPStrategy`），原生衔接卡片 11 的流式 Index-K 与 `ALL_CP_RANKS_TRANSFER=1` |

同时配合 `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1`（`P.sh:62`），让 8 个 CP rank 各自并行把本卡负责的 KV / LayerSplit Index-K 经对应网卡直接发往 D 端，避免单 rank 汇聚转发瓶颈。

**4. 为什么快**

1. **消除因果长尾木桶效应**：把 8 卡间 15× 的理论 Attention/Indexer 计算偏斜压平到近似 1:1，极大缩短单次长 Prefill 的关键路径耗时（TTFT）。
2. **8 张 400G RoCEv2 网卡全并发传输**：配合 `ALL_CP_RANKS_TRANSFER=1` 与 `MC_ENABLE_DEST_DEVICE_AFFINITY=1`，每张 HCU 走自己亲和的网卡并行发 KV，充分吃满整机 RDMA 带宽。

注：旧版 `round-robin-split` 在数学分工思路上与 `interleave` 一致，新版的核心工程收益在于切换至持续维护的统一 CP-v2 框架，从而解锁卡片 11 流式 Index-K 等新特性。

**5. 通用性与适用条件**

**`Tier 2`（所有超长上下文自回归 Prefill CP 通用）**。除 `interleave` 外，框架同目录还提供 `zigzag.py`（首尾配对切分，同样为平衡因果掩码负载）。适用前提是序列长度足够长（足以覆盖 all-gather K/V 的通信开销），短 prompt 下 CP 通信占比偏高。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/P.sh:62`、`:104–105` | CP8、交错策略、LayerSplit 与全 CP rank 并行发送开关 |
| `sglang/srt/layers/cp/interleave.py:15–65` | `InterleaveCPStrategy` 切分示意、`can_apply()` 与 all-gather 顺序恢复 |
| `sglang/srt/layers/attention/dsa/dsa_indexer.py:703–822` | DSA Indexer 如何通过 `get_cp_strategy().materialize_full_indexer_k_cache()` 聚合全序列 Index-K |
| `sglang/srt/server_args.py:5938`、`:7171`、`:9769` | 新旧 CP 参数解析与弃用兼容映射 |

已对照容器源码核验。排查 CP 负载均衡时，可在 P 端 trace 中对比 8 个 rank 同一步 `FlashMLA` 和 `Indexer` 的执行时长方差；若明显不均，优先查切分策略与 `pad_local_rows` 行为。

#### 【卡片 13】 Draft LM Head 词表并行 IPC 加速

**相关配置** `SGLANG_HCU_DRAFT_VP_AITER_GATHER=1` + `--speculative-draft-lm-head-vp-size 4`  
**来源归属** `海光 DAS 定制 + AMD/海光 AITER 生态`（`draft_lm_head_vp.py` 词表并行与 `aiter-das` `CustomAllreduce` IPC 加速，VP4 为海光官方适配防卡死适配）

**1. 模型位置与优化目的**

位于 **D 端 EAGLE-5 投机解码的 MTP/NextN 草稿层末尾的 `lm_head` 投影与 Top-1 选词阶段**（每轮循环内 4 次 `draft_decode` 前向都要执行一次）。

GLM-5.3 的词表高达 **`154,880`**，且 `lm_head.weight` 保留原生 **BF16**（`154,880 × 6144 × 2 B ≈ 1.90 GB`）。在 DP8 下，每张卡的草稿 batch 只有区区几个 token，却要读完一整块 1.90 GB 的权重，是极度严重的显存带宽浪费。通过 **词表并行（Vocab Parallel, `VP=4`）** 把词表切成 4 份分摊权重读取，再用 **AITER IPC `CustomAllreduce`** 替代 RCCL 加速跨卡小包汇聚，同时规避旧版 `VP=8` 的偶发卡死风险。

**2. 基础操作**

**为什么 `VP=4` 能让每张卡少读 3/4 的权重？**
以 8 卡节点拆成 2 组 `VP=4`（每组 4 张卡，例如 rank 0–3 一组、4–7 一组）为例，每张卡只需持有 `154,880 / 4 = 38,720` 行词表权重（仅 **475 MB**），计算分 3 步（`draft_lm_head_vp.py:270–360`）：

```text
每张卡有 <= 16 个本地草稿 token（local_hidden: [<=16, 6144] BF16，最多仅 192 KiB）

第 1 步（汇聚隐藏状态，4 卡协作）：
  4 张卡把各自的 local_hidden 拼成 gathered_hidden（最多 4 × 16 = 64 行，768 KiB）
  ── ★ 本卡片优化点：用 AITER IPC all_gather_unreg 替代 RCCL ★

第 2 步（本地 1/4 词表 GEMM）：
  每张卡只拿自己的 1/4 词表权重 [6144, 38720]（475 MB）算 local_logits [64, 38720]
  （优先走 skinny_mm，否则走 torch.mm）

第 3 步（本地取最大 + 极小候选汇聚）：
  每张卡在自己的 38,720 个词里先求本地最大 (local_score, local_token_id) -> 仅 2 个 FP32
  4 张卡汇聚极小的 local_candidates（仅 64 × 2 × 4B = 512 B！）-> 选出全局 Top-1
```

**为什么第 1 步小包通信换 IPC 这么关键？**
`local_hidden` 最大才 `192 KiB`（小 batch 时甚至只有 `12–48 KiB`）。走通用 RCCL 集合通信，软件协议栈与环形同步的固定启动开销远高于实际 PCIe/xGMI 拷贝时间；而 AITER 的 `CustomAllreduce` 在初始化时通过 CPU Gloo 交换好 **预分配显存的 IPC 句柄**，运行时 GPU kernel 直接通过 P2P/IPC 指针拷贝完成 all-gather，且原生兼容 HIP Graph 回放。

**3. 新旧路径**

| 维度 | 旧版方案 | 新版方案（现场 `inf/D.sh:19, 95, 115`） |
|---|---|---|
| 词表并行度 | `--speculative-draft-lm-head-vp-size 8` | **`vp_size = 4`**（官方实测防多卡高并发卡死） |
| 第 1 步 `local_hidden` 汇聚 | `torch.distributed.all_gather_into_tensor`（RCCL） | `CustomAllreduce.all_gather_unreg`（**AITER IPC**） |
| 第 3 步 `local_candidates` 汇聚 | `torch.distributed.all_gather_into_tensor`（RCCL） | 仍走 `torch.distributed`（`draft_lm_head_vp.py:346`，张量极小仅几百字节） |

**4. 为什么快**

1. **权重访存直降 4×**：4 张卡并行读 1.90 GB `lm_head`，单卡每步只读 475 MB，在每轮 4 次 `draft_decode` 里反复生效，直接把草稿末尾大矩阵的 Memory-bound 耗时砍掉一大截。
2. **小包通信延迟压缩 + 稳定性提升**：AITER IPC 绕过 RCCL 协议栈，压低了第 1 步小张量 all-gather 的微秒级延迟；同时 `VP=4` 把通信域缩到 4 卡，消除了旧版 `VP=8` 在高并发压测中的偶发卡死。

（注：因为 `VP=4` 相比 `VP=8` 单卡读权重从 1/8 变为 1/4，这是用极小的单卡带宽代价换取高并发零卡死 + 更快的小域 IPC 延迟，实际端到端单项差异需同版本固定负载 A/B 确认。）

**5. 通用性与适用条件**

- **`Tier 1` 通用铁律**：机内多卡（xGMI/NVLink/PCIe P2P）几十 KB 级小张量通信，优先用预分配 IPC CustomAllreduce / CustomAllGather 替代通用 NCCL/RCCL。
- **`Tier 2`（大词表 + 投机解码）**：仅适用于节点内 `vp_size` 整除本地卡数且草稿用 Greedy Top-1 的场景（`project_top1`）；同时依赖 AITER `should_custom_ag()` 在所有组内 rank 通过检查（`draft_lm_head_vp.py:240–249`，否则启动直接报错）。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/D.sh:19`、`:95`、`:115` | `VP_SIZE=4` 与 `SGLANG_HCU_DRAFT_VP_AITER_GATHER=1` |
| `sglang/srt/speculative/draft_lm_head_vp.py:198–267` | 预分配通信缓冲、Gloo 交换 IPC 句柄初始化 `CustomAllreduce` 及 Graph 预热 |
| `sglang/srt/speculative/draft_lm_head_vp.py:270–360` | `project_top1()` 完整的 3 步执行：AITER 聚 hidden → 1/4 词表 GEMM → 聚 candidates 选全局 Top-1 |

开源参考仓：[HYGON-AI/aiter-das](https://github.com/HYGON-AI/aiter-das)。已对照容器源码核验。验证时可在启动日志确认 `hidden_gather=aiter` 已打印，再抓 Decode trace 对比 `all_gather_unreg` 与 `rcclAllGather` 在 4 次 `draft_decode` 中的总耗时。

#### 【卡片 14】 DP 调度同步免冗余 & 搬上 GPU

**相关配置** `SGLANG_SCHEDULER_SKIP_ALL_GATHER=1` & `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1`  
**来源归属** `SGLang 上游社区 + 海光适配`（两个开关均来自 SGLang 上游调度器；海光分支在 `dp_attn.py:279` 补充了针对 DCU CPU Gloo 空转卡死的自动跳过逻辑）

**1. 模型位置与优化目的**

位于 **D 端 DP8 + EP8 调度器每一步前向之前的批次协调阶段（`prepare_mlp_sync_batch_raw`）**，属于纯框架调度通信层。

在 DP Attention + EP MoE 架构下，8 张卡各自跑独立的 Attention 请求（DP8），但到了 MoE 层必须 8 张卡步调一致地一起做 DeepEP All2All 通信（EP8）。因此调度器默认每一步都要在 8 个 DP rank 之间做一次元数据 `all_gather`，互相通报“我这一步有多少 token、能不能跑 CUDA Graph、是不是空批次”。这两个开关用来**跳过不必要的调度元数据 all-gather**，并在必须同步的路径上把通信从 **CPU Gloo 搬到 GPU RCCL/NCCL**，消除步间 CPU 气泡与 DCU CPU 通信组偶发卡死风险。

**2. 基础操作**

每跑 1 个 Decode step，调度器在真正发射 GPU 计算前，要决定两件事：
1. **有没有其他 DP rank 在干活？** 如果 DP0 有请求、DP1 当前没请求，DP1 不能原地睡觉——因为 MoE 层是 EP8 全体参与 All2All 的，DP1 必须构造一个 **`idle_batch`（空批次）** 陪跑同步，否则整机在第一个 MoE 层直接死锁。
2. **元数据放哪同步？**
   - 默认在开启 **Overlap 调度器**（CPU 提前准备下一步、GPU 正在算当前步）时，为了不抢 GPU 流，SGLang 会走 **`tp_group.cpu_group`（CPU Gloo）** 做 `mlp_sync_info.all_gather()`；
   - 但在 DCU/HCU 上，CPU Gloo 组在高频空转循环里不仅有明显的 CPU 抖动和跨线程同步气泡，源码注释（`dp_attn.py:279–280`）还明确指出其**存在在空转循环中卡死的风险**。

**3. 新旧路径（以及两个开关的真实联动关系！）**

核对 `dp_attn.py:282–388` 与 `prefill_delayer.py:119`，这两个开关形成“**主路径直接跳过 + 其余同步路径强制走 GPU**”的双保险：

```text
默认旧路径（两开关均为 0，开 Overlap 调度）
  每步 Decode 调度
    → 走 CPU Gloo (tp_group.cpu_group) 做 mlp_sync_info.all_gather()
    → CPU 等待 8 rank 齐步汇总 global_num_tokens -> 决定空 rank 是否发 idle_batch

新路径（现场 inf/D.sh:106–107 两开关均为 1）
  ① 在 prepare_mlp_sync_batch_raw (dp_attn.py:282, 369)：
     skip_all_gather = True → 直接跳过 mlp_sync_info.all_gather()！
     对于 dp_size > 1 (DP8)，空 rank 直接按 need_idle_batch = True 发射 idle_batch，
     省掉每一步的调度元数据通信等待。
  ② 当 skip_all_gather 未启用，或在其他同步点（如 prefill_delayer.py:119）需要做 sync_batch 时：
     NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1 把通信组从
     tp_group.cpu_group (CPU Gloo) 切到 tp_group.device_group (GPU RCCL/NCCL)。
```

**一个容易忽略的联动点**：现场 `D.sh` 同时开了两者。在 `dp_attn.py:369` 这条主路径上，`SGLANG_SCHEDULER_SKIP_ALL_GATHER=1` 生效后根本不会进入 `mlp_sync_info.all_gather()`；而 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1` 既作用于 `prefill_delayer.py:119` 等独立同步点，也作为关闭 `SKIP_ALL_GATHER` 时的 GPU 通信兜底。

**4. 为什么快**

1. **砍掉每步调度气泡**：小 batch Decode 单步只有十几到几十毫秒（短上下文更是个位数毫秒），每步省掉一次跨 8 进程的 CPU Gloo 元数据同步，直接压低 CPU 调度延迟与步间抖动。
2. **规避稳定性雷区**：把残留的 overlap 同步迁离 CPU Gloo，降低长稳并发压测时的挂死概率。
3. **代价权衡**：当整个 D 节点完全空闲（0 请求）时，`skip_all_gather=True` 会让 DP8 的空 rank 持续发射 `idle_batch` 维持同步（而非全员静默跳过），对有业务负载的压测无负面影响，但在纯空载监控下会看到轻量 GPU 活动。

**5. 通用性与适用条件**

**`Tier 2`（DP Attention + EP MoE 框架通用）**。需注意约束：
- `flashinfer.py:247` 等少数后端显式不支持 `SKIP_ALL_GATHER=1`（会在运行时报错）；
- `dp_attn.py:337` 要求 `len(offload_tags) == 0` 才会切到 `tp_group.device_group`；
- 跳过 `all_gather` 时，依赖全局收集的 `tbo_split_seq_index` / `recv_skipper_forward_mode` 等高级分支不会运行（`dp_attn.py:369, 404`），更换调度模式（如开 TBO）时需重新验证兼容性。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/D.sh:106–107` | 现场两个同步开关 |
| `sglang/srt/managers/scheduler_components/dp_attn.py:277–285` | `skip_all_gather` 判定及关于 DCU CPU group 卡死的源码说明 |
| `sglang/srt/managers/scheduler_components/dp_attn.py:337–345`、`:369–410` | `device_group` vs `cpu_group` 选择、跳过 `all_gather` 后的 `need_idle_batch` 决策 |
| `sglang/srt/managers/prefill_delayer.py:119` | 另一处读取 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` 的同步点 |

已对照容器源码核验。验证时可在 `200/200` 高频短上下文场景下对比开关前后的步间 CPU gap（在 Profiler trace 的 Python/CPU 轨道上最直观）。

#### 【卡片 15】 根治 DP 路由偏斜与 Router 抗熔断

**相关配置** D 端 `--load-balance-method round_robin` + `router.sh` 长超时与高熔断阈值  
**来源归属** `SGLang 上游社区 + 本机实测调优`（上游 `DataParallelController` 与 `sglang_router` 原生参数，通过本机 `100k/1k B=16` 压测定位偏斜后选定）

**1. 模型位置与优化目的**

位于 **整条推理链路的最前端入口**：外层 `sglang_router`（决定把请求发给哪个 P/D 实例）以及 D 端内部的 **Data Parallel Controller**（决定把进入 D 节点的请求派给 DP0–DP7 中的哪一张卡）。

目的是**彻底根治瞬时并发请求下的 DP 分配偏斜（木桶效应）**，并防止超长上下文推理或单节点重启时 Router 误触发超时和熔断（503）。这是本次实战中亲手从压测异常日志里抓出来的代表性优化。

**2. 基础操作**

在 D 节点（`DP8`）内部，所有来自 Router 的请求先经过 `DataParallelController`，再分发给 8 个 DP Worker 进程。常见调度策略有两类：
- **`total_tokens`（旧默认）**：查询每个 DP Worker 上报的“当前活跃 token 总数”，把新请求派给估算负载最低的 DP。听起来很聪明，但在 **瞬时齐发（`request_rate=inf`）** 场景下有致命缺陷——负载快照存在异步刷新延迟，短时间内连续涌入 16 条请求时，控制器看到的还是旧快照，极易把多条请求扎堆派给同一两张卡！
- **`round_robin`（轮询）**：维护一个极简计数器 `self.round_robin_counter`，按 `0 → 1 → 2 → ... → 7 → 0` 严格轮流派给健康的 DP Worker（`data_parallel_controller.py:767–786`），完全不依赖异步负载快照。

外层 `sglang_router` 则负责 HTTP 接入、PD 握手配对、健康检查与熔断器（Circuit Breaker）：如果单条超长请求耗时超过默认超时，或 D 端重启期间健康检查连续失败触发熔断，Router 会直接返回 `503` 拒绝后续流量。

**3. 新旧路径（实测踩坑还原）**

```text
旧路径（D 端 total_tokens + 默认短超时 Router）
  16 条等长 100k 请求瞬时齐发
    → total_tokens 快照滞后 → 8 个 DP 实际分到：3, 3, 2, 2, 2, 1, 1, 1 条！
    → 但单 DP 最多同时放 2 条 100k → DP0 / DP2 的第 3 条被迫干等 ~20 秒！
    → 512/8k 高并发同样出现 TTFT P99 = 87s / 223s 极端尖刺

新路径（D 端 round_robin + router.sh 长超时抗熔断）
  16 条等长 100k 请求瞬时齐发
    → round_robin 严格轮询 → 8 个 DP 精确分到：2, 2, 2, 2, 2, 2, 2, 2 条！
    → 零排队、8 张卡满载齐跑
    → Router 放宽 request-timeout=3600s、queue-timeout=1800s、cb/health-failure-threshold=1000
```

**4. 为什么快（已实测单变量归因！）**

在旧版 `v1` 镜像的受控实验中，把 `total_tokens` 换成 `round_robin` 消除 `3,3,2,2,2,1,1,1` 偏斜后，实测 **`100k/1k B=16`**（满 16 槽）：
- 系统吞吐从 **`0.30 → 0.43 req/s`（+43%）**；
- **`TTFT P90` 从 `20.9 s → 3.46 s`（-83%）**！
这证明在长上下文或并发打满槽位时，**路由不均造成的排队等待往往比底层算子差 10% 致命得多**。

**5. 通用性与适用条件**

**`Tier 1` 全模型通用**（任何多 DP / 多实例部署做压测前必查各 rank 请求分布方差！）。
- **适用边界**：当业务请求长度高度齐一或存在突发齐发（如压测、批量离线任务）时，`round_robin` 明显优于快照延迟的 `total_tokens`；若线上真实流量长度极度异构（如同时混跑 100 token 短问和 100k 长文，且长文到达率稀疏），可结合队列长度再评估 `shortest_queue` 或 `total_tokens`。
- **Router 运维坑点**：实测确认重启 D 节点后，`sglang_router` 熔断器可能保持打开导致短暂 503，且新启 Router 注册 P/D worker 需约 ~11 s（`--health-check-interval-secs 30`）；因此**重启 D 端后同步重启 Router，并检查 `/workers` 确认 `prefill_count=1, decode_count=1` 再发压测**。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/D.sh:116`、`inf/router.sh:12–22` | `--load-balance-method round_robin` 与 Router 全部超时/熔断参数 |
| `sglang/srt/managers/data_parallel_controller.py:767–813` | `round_robin_scheduler()` 与 `total_tokens_scheduler()` 的实现差异 |

已对照容器源码并通过实测 A/B 核验。实操习惯：每次压测完顺手查 D 端日志里 DP0–DP7 的 `#running-req` 与 `#queue-req`，只要看到某张卡在排队而另一张卡空着，第一怀疑对象永远是负载均衡策略。

---

### 模块 D：算准显存、矩阵块与硬件底座（显存翻倍与算力榨干）

#### 【卡片 16】 精算 DeepEP 静态缓冲省出 4.1 GB 显存

**相关配置** `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128`  
**来源归属** `DeepSeek/SGLang 上游参数 + 本机 OOM 精算调优`（上游 DeepEP 原生环境变量，默认 128；旧脚本误写 256，本机经 OOM 反推回调至 128）

**1. 模型位置与优化目的**

位于 **D 端 EP8 MoE 的 DeepEP `low_latency` 通信分发缓冲与 W4A8 Masked Grouped GEMM 静态工作区**，直接决定 3 组 Decode HIP Graph（`target_verify`、`draft_decode`、`draft_extend`）的固定显存占用。

旧脚本把该参数写死为 `256`，导致 3 组 Graph 静态吃掉 **`~9.2 GB`** 显存，把 `--mem-fraction-static` 提到 `0.91` 时直接在捕获 `draft_extend` 图期间 OOM。将其按实际最大 token 数精算下调到 **`128`** 后，净省出 **`4.1–4.5 GB` 显存**（直接解锁卡片 17 的 KV 池翻倍），同时缩小了 Masked GEMM 的矩阵步长，顺带改善了 L2 缓存局部性与短上下文尾延迟。

**2. 基础操作**

在 DeepEP `low_latency` 模式下，为了能被 CUDA/HIP Graph 静态捕获，EP8 必须按**最坏情况**提前把每张卡 32 个本地专家的接收/计算缓冲一次开够：
- 设 `D_max = SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK`，EP 度数为 `8`。极端情况下 8 张卡的所有 token 都路由到同一个本地专家，因此每个专家的静态行数上限是：

$$
m = D_{\max} \times \text{EP\_size} = D_{\max} \times 8
$$

- 在 `ep_moe/layer.py:1947–2036`（`forward_groupgemm_w4a8_marlin_masked`）中，本卡 `num_groups = 32` 个本地专家的核心中间张量大小都线性正比于 `m`：

| 张量 | 形状 `[32, m, col]` & dtype | `D_max = 256` (`m = 2048`) | `D_max = 128` (`m = 1024`) |
|---|---|---:|---:|
| `hidden_states`（Dispatch 接收） | `[32, m, 6144]` INT8（1 B） | `384 MiB` | `192 MiB` |
| `gateup_output`（GEMM ① 输出） | `[32, m, 4096]` BF16（2 B） | `512 MiB` | `256 MiB` |
| `q_a2_all`（激活量化输出） | `[32, m, 2048]` INT8（1 B） | `128 MiB` | `64 MiB` |
| `down_output`（GEMM ② 输出） | `[32, m, 6144]` BF16（2 B） | `768 MiB` | `384 MiB` |
| **单图核心 MoE 缓冲量级** | — | **`~1.75 GiB` + 通信区** | **`~0.88 GiB` + 通信区** |

**3. 新旧路径（从 OOM 报错反推的经典案）**

```text
实际单卡单步最大 token 需求：
  cg_max_bs = 16，EAGLE draft_tokens = 6  ⇒  16 × 6 = 96 tokens / rank

旧配置（D_max = 256）
  按 256 静态预留（比实际需求 96 虚高 2.67×！）
  → 3 组 HIP Graph 私有池 + 通信缓冲合计吃掉 ~9.2 GB
  → mem_fraction=0.91 时，捕获第 3 组图 (draft_extend) 申请 512 MiB (gateup_output) 直接 OOM！

新配置（D_max = 128，恰好覆盖 96 ≤ 128）
  所有 DeepEP 静态缓冲与 Masked GEMM 行上限减半
  → 3 组 HIP Graph 总显存降至 4.70 GB（净省 4.1–4.5 GB！）
  → mem_fraction=0.91 稳定启动，单卡仍余 5.94 GB 安全余量
```

**4. 为什么快（显存与速度双丰收）**

1. **显存账（已实测）**：直接释放 `4.1–4.5 GB` 显存给 KV Cache，单 DP KV 容量借此跨过 2 条 `100k` 的门槛，让 `100k/1k` 整机并发槽从 8 翻到 16。
2. **速度账（已实测）**：在 `m = 1024` 下，每个专家行块之间的内存跨度（stride）比 `m = 2048` 缩小一半，有效提升 L2 Cache 局部性与地址翻译效率；在旧版 `v1` 控制实验中，单下调这一项配合 `mf=0.91` 就让 `200/200 B=128` 的 **`TPOT P90` 从 `38.70 ms`（FAIL）压进 `34.41 ms`（PASS）**。

**5. 通用性与适用条件**

- **`Tier 2` 通用精算公式（所有 DeepEP `low_latency` MoE 通用）**：

$$
D_{\max} \ge \text{CG\_MAX\_BS} \times \text{speculative\_num\_draft\_tokens}
$$

  （取稍大于右侧乘积的对齐值即可，**绝不能在显存吃紧时盲目拍脑袋写 256**）。
- **`Tier 3` 具体参数**：`128` 绑定现场 `CG_MAX_BS=16, draft_tokens=6`（`16×6=96 ≤ 128`）。如 `D.sh:7` 注释所示，若后续切到高吞吐模式 `CG_MAX_BS=22`，则 `22×6=132 > 128`，必须同步上调为 `DEEPEP_MAX_DISPATCH=144`（或 `160`），否则超过上限会触发 DeepEP 断言错误。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/D.sh:7`、`:18`、`:60` | 默认 `128` 与高吞吐模式 `144` 配比示例 |
| `sglang/srt/environ.py:1165`、`layers/moe/token_dispatcher/deepep.py:472` | 环境变量默认值（`128`）及 DeepEP buffer 初始化读取处 |
| `sglang/srt/layers/moe/ep_moe/layer.py:1947–2036` | `forward_groupgemm_w4a8_marlin_masked()` 中 `gateup_output` / `down_output` 的 `[32, m, N]` 分配与 `del gateup_output` 释放逻辑 |

DeepEP 开源仓：[HYGON-AI/DeepEP-das](https://github.com/HYGON-AI/DeepEP-das)。已对照容器源码并经本机 OOM 修复 + A/B 实测核验。

#### 【卡片 17】 显存账本拉满 KV 槽位

**相关配置** `--mem-fraction-static 0.91` + `SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1`  
**来源归属** `SGLang 上游社区 + 本机显存精算调优`（两项参数均来自上游主线，其中 `COPY_WEIGHT_VIEWS_BEFORE_H2D` 源于上游 ROCm MoE 加载优化；`0.91` 为本机配合卡片 16 实测精算值）

**1. 模型位置与优化目的**

位于 **模型权重加载（CPU→GPU H2D）与引擎启动时的静态 KV Cache 显存配额划分阶段**，直接决定一台 8×96 GB 机器能同时承接多少条 `40k / 100k` 长上下文请求。

旧基线 D 端 `--mem-fraction-static 0.87` 每张卡只分到 `151,488 tokens`（`7.61 GB` KV），导致 `100k/1k` 单卡只能塞 1 条（整机仅 8 槽，`B=16` 时一半请求干等排队）。借助卡片 16 省出的 4+ GB 显存，配合加载期连续视图防碎片开关，将 `mem_fraction` 推到 `0.91`，把单卡 KV 容量拉到 **`257,792 tokens`（+70.2%）**，实现 `100k` 并发槽翻倍且保有充裕安全余量。

**2. 基础操作**

**部署任何大模型前的第一本硬账：单卡显存账本（BW1100 总显存 `95.98 GB`）**

$$
\text{总显存 (95.98 GB)} = \text{模型权重} + \text{通信/运行时底座} + \text{静态 KV 池} + \text{HIP Graph 池} + \text{激活/安全余量}
$$

SGLang 的 `--mem-fraction-static` 定义的是 **`(模型权重 + 静态 KV 池)` 占总显存的比例上限**。剩下的 `(1 - mem_fraction)` 要塞下全部 HIP Graph 缓冲、通信工作区和运行时激活峰值：
- **为什么 `0.87 → 0.91` 只涨了 4 个百分点，KV 池却暴涨了 +70.2%？**
  因为模型权重是大块固定支出（每卡约 `~74 GB`）！总预算每多给 1 GB，**100% 全是纯增量的 KV Cache**：
  - `0.87` 时：KV 仅剩 `7.61 GB`（`151,488 tok`）
  - `0.91` 时：KV 增至 **`12.95 GB`**（`257,792 tok`），净增 `5.34 GB`（含新版框架内存收口）！
- **`SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1` 做什么（`fused_moe_triton/layer.py:115–126`）？**
  加载 58,368 个 MoE 专家切片时，从 safetensors 切出来的 CPU 张量往往是非连续视图（strided view）。开启后，`_maybe_copy_weight_view_before_h2d()` 先在 CPU 侧克隆成 `contiguous` 连续块再做 H2D 拷贝，避免非连续拷贝引起额外暂存开销和显存分配器碎片。

**3. 新旧路径**

| 显存关键项（D 端单卡 / 单 DP） | 旧版基线（`mf=0.87, D_max=256`） | **v2-opt 新方案（`mf=0.91, D_max=128`）** | 变化 |
|---|---|---|---|
| 单 DP KV 容量（tokens / GB） | `151,488 tok` / `7.61 GB` | **`257,792 tok` / `12.95 GB`** | **+70.2%（+5.34 GB）** |
| 3 组 HIP Graph 池占用 | `~9.2 GB` | **`4.70 GB`** | **-4.5 GB** |
| 启动完成后剩余安全显存 | `5.42 GB` | **`5.94 GB`** | **更安全（+0.52 GB）** |
| `100k/1k` 整机最大并发槽 | `8` 槽（每卡 1 条） | **`16` 槽（每卡 2 条）** | **并发槽翻倍** |
| `40k/200` 整机最大并发槽 | `24` 槽（每卡 3 条） | **`48` 槽（每卡 6 条）** | **并发槽翻倍** |

（注：P 端在 `mem_fraction=0.80` 下也同步从 `544k` 提升至 `598,464 tok`、`+9.9%`，启动后余 `19.24 GB`。）

**4. 为什么快**

KV 容量不直接改变单条请求的硬件 `ms/step`，但它决定了**有效并发上限与是否发生排队**：
- `100k/1k B=16` 下，旧配置因只有 8 槽导致后 8 条请求必须等前 8 条生成完 1000 个 token 才能进场（TTFT P90 高达 `49.9 s`）；扩容到 16 槽后全部 16 条同时驻留，配合卡片 15 的 `round_robin`，TTFT P90 断崖跌至 `3.46–4.19 s`，系统总输出吞吐翻倍增长。

**5. 通用性与适用条件**

**`Tier 1` 全模型通用**。任何高权重占比模型（单卡权重占总显存 >70%）都要精算 `mem_fraction`，因为权重不变时每抠出 1% 显存都会带来成倍的 KV 槽位杠杆效应。调整原则：**必须先查实测 Graph 池大小和余量（卡片 16），确保启动后每卡保留至少 `4–6 GB` 安全余量**，切忌盲目调到 `0.95` 导致高并发激活峰值 OOM。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/P.sh:13, 74`、`inf/D.sh:14, 72` | P/D 两端 `MEM_FRACTION` 与 `SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1` |
| `sglang/srt/layers/moe/fused_moe_triton/layer.py:115–126` | `_copy_weight_view_before_h2d()` 连续视图克隆逻辑 |

已对照容器源码并经本机双卡节点启动日志与全场景压测实测核验。每次改动 `CG_MAX_BS` 或 `DEEPEP_MAX_DISPATCH` 后，务必看一眼启动日志里的 `KV Cache is allocated. #tokens` 和 `Memory usage` 余量两行数字。

#### 【卡片 18】 双库 BLAS 离线 Shape 搜优

**相关配置** `HIPBLASLT_TENSILE_LIBPATH` + `HIPBLASLT_TUNING_OVERRIDE_FILE=/opt/glm53/tuning/accepted.config` + `ROCBLAS_TENSILE_LIBPATH=/opt/glm53/tuning/rocblas/library_gpu6`  
**来源归属** `ROCm 体系 + 海光 BW1100 离线搜优`（基于 AMD ROCm `hipBLASLt` / `rocBLAS Tensile` 调优体系，具体配置与 `ISA938` 定制核由海光官方适配针对 GLM-5.3 + BW1100 离线筛选产出）

**1. 模型位置与优化目的**

位于 **D 端所有非路由专家的稠密矩阵乘（GEMM）与批量矩阵乘（BMM）底层**——包括 W8A8 的 `fused_qkv_a_proj_with_mqa`、`q_b_proj`、`o_proj`、Dense MLP、Shared Expert，以及 BF16 的 `kv_b_proj` / Absorb BMM / `lm_head`。

通用 BLAS 库的启发式选核策略无法为 BW1100 `gfx938`（64 CU）上的每一个奇特小 `M` 形状（例如 EAGLE-5 的 `M = 6, 12, 18, 24, 60`）选出理论最快算法。新版同时挂载了离线实测筛选出的 **`hipBLASLt` 覆写表** 与 **`rocBLAS` 定制库**，在不改一行模型代码的前提下，把每个高频 `(M, N, K)` 直接绑定到实测最快的硬件微架构内核。

**2. 基础操作**

**为什么同一个 `(M, N, K)` 矩阵乘换个分块方案能差出 20%–50% 耗时？**
矩阵乘在 GPU 上要把输出矩阵切成一个个 `MacroTile`（如 `MT256×128×32` 或 `MT128×32×32`）分给 64 个 CU 并行算，还可沿 `K` 维切分（`Split-K / GSU`）来给小 `M` 凑够并行块：
- 如果 `M = 6`（Decode `B=1` Verify）却选了 `MT128×128` 的大块，大量线程在做无效零填充，而且总块数喂不饱 64 个 CU；
- 离线搜优就是把模型真实运行时的所有高频 `(M, N, K, dtype, transA/B)` 抓出来，在真卡上遍历候选 `solution_index` / Tensile 内核实测微秒耗时，**只保留比默认更快且无退化的配置**。

直接看容器内 `/opt/glm53/tuning/accepted.config`（共 **251 行**）和 `rocblas-retained.json` 里的**真实调优记录**：

| 库 & 配置文件 | 实测真实条目（直接解码对应 GLM-5.3 层） | 实测速度 / 选中内核 |
|---|---|---|
| **`hipBLASLt`**<br>`accepted.config`<br>（W8A8 INT8→BF16） | `m=2624, n=6, k=6144`（`i8 × i8 → bf16`，`2624 = 2048+576` 即 **`fused_qkv_a_proj_with_mqa`**）<br>`m=6144, n=6/12/18/24, k=16384`（即 **`o_proj`**）<br>`m=16384, n=24/60, k=2048`（即 **`q_b_proj`**） | `18.49 μs` (`solution 26875`)<br>`93–105 μs` (`solution 26936/26924`)<br>`35–36 μs` (`solution 26859`，`111.7 TFLOPS` @ `n=60`) |
| **`rocBLAS`**<br>`library_gpu6`<br>（BF16 GEMM / BMM） | `Cijk_Alik_Bljk_BBH_MT256x128x32_SE_ISA938_GEMVMTn1_...`<br>`Cijk_Alik_Bljk_BBH_MT256x160x32_SE_ISA938_GEMVMT576_...`（`BBH` = BF16 输入输出，面向 `kv_b_proj` / Absorb BMM / `lm_head`） | `43.3–54.5 TFLOPS`（`search_gflops: 43281.9 ~ 54494.4`） |

（注：BLAS 底层按列主序记，所以 `accepted.config` 里 `m` 是输出通道数、`n` 是 token batch 数 `6/12/18/24/60`。）

**3. 新旧路径**

| 维度 | 旧版镜像 | 新版方案（现场 `inf/D.sh:73–75`） |
|---|---|---|
| `hipBLASLt` 覆写表 | 38 KB `hipblaslt.config` | **58 KB `accepted.config`（251 行，经回归过滤保留）** + `/opt/glm53/blas/lib/hipblaslt/library_gfx938` |
| `rocBLAS` 定制内核库 | 系统默认 Tensile 库 | **`/opt/glm53/tuning/rocblas/library_gpu6`**（含 `ISA938` 定制 GEMV/GEMM 汇编核） |

**4. 为什么快**

Decode 阶段除了路由专家 MoE 和 FlashMLA，其余所有线性投影（Attention 的 4 个投影 + Shared Expert + Dense MLP + LM Head）全压在 `hipBLASLt` 和 `rocBLAS` 上。针对 `gfx938` 64 CU 离线锁定最优 `MacroTile / Split-K / Wavegroup` 排布后，小 batch（`M = 6, 12, 18, 24`）下的算力与带宽利用率显著抬升，且对数值精度零侵入（同一数学乘加，仅切分策略不同）。单项端到端收益待关闭两个环境变量做单变量 A/B 核验。

**5. 通用性与适用条件**

- **方法论 `Tier 1` 100% 通用**：几乎所有主流 GPU（NVIDIA `cuBLASLt` tuning、AMD/Hygon `hipBLASLt` + `rocBLAS` Tensile tuning）上，离线 Shape 搜优都是投入产出比极高的无痛提速手段。
- **具体数据 `Tier 3` 强绑定**：`accepted.config` 和 `library_gpu6` 强绑定 **GLM-5.3 的维度、EAGLE-5 的 batch 倍数（6 的倍数）以及 BW1100 `gfx938` 64 CU**。换模型、换 TP 切分或换卡型时，旧表大概率漏命中甚至选出次优核，必须重新抓 Shape 跑搜优并做“只留更快、剔除退化（retained）”过滤。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/D.sh:73–75` | 三个 BLAS 库与调优表环境变量 |
| `/opt/glm53/tuning/accepted.config` | 251 行纯文本 `hipBLASLt` 调优表（可直接肉眼读出所有目标 `(m, n, k)` 与 `us`） |
| `/opt/glm53/tuning/hipblaslt-retained.json` & `rocblas-retained.json` | 经回归过滤保留下来的 `solution_index` 与 `ISA938` 内核名、实测 GFLOPS |

已对照容器内实际文件核验。Agent 极佳实战课题：写一套自动化流水线——① 用 `HIPBLASLT_LOG_LEVEL` 抓新模型全量 GEMM Shape；② 自动跑 `hipblaslt-bench` 搜优；③ 自动过滤掉提速不显著或退化的条目，生成专属 `accepted.config`。

#### 【卡片 19】 W4A8 分组矩阵乘底层内核

**相关配置** Decode：`SGLANG_USE_W4A8_MASKED_HIPC=1` + `SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0`；Prefill：`--moe-a2a-backend megamoe` + `SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1` + `MEGAMOE_W4A8_LDS_SWIZZLE=1` + `MEGAMOE_W4A8_LOCAL_SCATTER=1` + `SGLANG_HCU_W4A8_SHARED_OVERLAP=1`  
**来源归属** `海光 DAS/HCU 定制（衍生自 DeepSeek DeepGEMM 体系）`（`deepgemm-das` W4A8 HIPC 核 + 海光 `megamoe` 融合路由与分组 GEMM 源码）

**1. 模型位置与优化目的**

位于 **76 层 MoE（主干第 4–78 层 + MTP 层）的 256 个路由专家的两次核心矩阵乘（`w13` `gate_up_proj` 与 `w2` `down_proj`）**——这是整个 GLM-5.3 W4A8 模型参数量最大（58,368 个 INT4 矩阵）、也是 Decode 显存带宽与 Prefill 算力消耗最重的绝对心脏。

目的有三个：
1. **单核分组算完 32 个本地专家（Grouped GEMM）**，消灭 32 次独立 launch 开销；
2. **片上寄存器实时解包 INT4 → INT8 并喂给矩阵指令（HIPC）**，把权重访存砍到 BF16 的 **1/4**、FP8 的 **1/2**，且把反量化开销隐藏在计算流水里；
3. **P/D 按负载形态分治**：Decode 低并发走 `DeepEP low_latency` + **Masked** HIPC，Prefill 高吞吐走 **MegaMoE** + **Contiguous** HIPC（带 LDS Swizzle、本地 Scatter 与共享专家双流重叠）。

**2. 基础操作**

**W4A8 权重是怎么打包、解包、缩放的（核对 `slimquant_w4a8_marlin.py:795–835`）？**
- 磁盘上 8 个有符号 INT4 打包成 1 个 `INT32`，加载到显存后变为每 2 个 INT4 拼 1 个 `INT8`（尺寸砍半，例如 `w13` 为 `[32, 4096, 3072]` `int8`，`w2` 为 `[32, 6144, 1024]` `int8`）。
- 加载完毕进入 `process_weights_after_loading()` 时，调用 `deepgemm.pack_w4a8_moe_hipc_weight()` 把权重**离线重排（repack/shuffle）**成与 `gfx938` 矩阵核心（MFMA/MMAC）线程访存顺序严丝合缝的布局，避免推理时临时倒腾字节。
- **源码里的 `×16` 缩放约定（`slimquant_w4a8_marlin.py:815–826`）**：checkpoint 中保存的其实是 `weight_scale / 16`，HIPC 内核内部会自动把这 `×16` 补回来，因此加载层保持 `scale_mul = 1.0`（注释特意警告：若误乘 16 会让专家输出放大 16 倍直接崩掉）。

**Masked Grouped GEMM（Decode） vs Contiguous Grouped GEMM（Prefill）有什么区别？**
- **Decode（Masked）**：来自 DeepEP `low_latency` 的输入是固定形状 `[32, m, K]`（如 `[32, 1024, 6144]`），每个专家前 `masked_m[e]` 行有效、后面全是空洞（见卡片 07/16）。`m_grouped_w4a8_gemm_nt_masked_hipc` 直接吃这个 3D 带洞张量和 `masked_m`，按有效行跳过空洞做分组矩阵乘，兼容 HIP Graph 静态形状。
- **Prefill（Contiguous + MegaMoE）**：Prefill 一次有上万 token，先经过 `w4a8_route.cu` 按专家把有效 token 紧致重排成无空洞的 2D 连续表，再交给 `m_grouped_w4a8_gemm_nt_contiguous_hipc`（`megamoe` 的 `w4a8_gemm.cu` 源自同源 DeepGEMM 实现）满载跑高算力大矩阵乘！

**3. 新旧路径**

```text
Decode 端（D.sh:80–81，ep_moe/layer.py:1947–2036）
  旧默认：torch.ops.sglang.m_grouped_w4a8_gemm_nt_masked（或 LightOp Marlin MoE）
  新路径：SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0 + SGLANG_USE_W4A8_MASKED_HIPC=1
    → 权重经 deepgemm.pack_w4a8_moe_hipc_weight 预重排
    → 两次专家 GEMM 走 m_grouped_w4a8_gemm_nt_masked_hipc（中间夹 SiLU×Mul+INT8 量化）

Prefill 端（P.sh:71–73, 88–94，mega_moe.py:360–420）
  --moe-a2a-backend megamoe + SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
    ├─ 主流：执行 Shared Expert（W8A8）
    └─ 独立 overlap_stream（SGLANG_HCU_W4A8_SHARED_OVERLAP=1，Prefill Eager 生效）：
         并行跑 MegaMoE 路由专家（MEGAMOE_W4A8_LOCAL_SCATTER=1 本地路由优化
         + MEGAMOE_W4A8_LDS_SWIZZLE=1 无 bank-conflict LDS 分块 + Direct-to-LDS 向量加载）
    → 汇合相加输出
```

**4. 为什么快**

1. **Decode 极致省带宽**：小 batch Decode 下路由专家完全受 HBM 权重读取带宽限制，INT4 权重让读权流量降至 BF16 的 1/4、FP8 的 1/2；预重排布局 + 寄存器内位操作解包消除了反量化中间写回，Masked Grouped GEMM 消除 32 次 launch。
2. **Prefill 极致压算力与掩盖延迟**：Contiguous 连续排布 + Direct-to-LDS 向量加载 + `LDS_SWIZZLE` 消除共享内存 bank conflict，榨干矩阵单元算力；`SGLANG_HCU_W4A8_SHARED_OVERLAP=1`（`mega_moe.py:368–420`）把共享专家和路由专家放到两条 GPU 流并行重叠，隐藏相互等待。

**5. 通用性与适用条件**

- **`Tier 2`（思路通用）**：量化 MoE 的“Offline 权重预重排 + On-the-fly 寄存器解包 + Decode Masked / Prefill Contiguous 分治 + 共享/路由双流重叠”适用于几乎所有大型量化 MoE。
- **`Tier 3`（内核强绑定微架构）**：HIPC 权重布局、Direct-to-LDS 指令与 `LDS_SWIZZLE` 强绑定 `gfx936/gfx938` 微架构。不同后端（DeepGEMM HIPC、MegaMoE、AITER MoE、Triton W4A16）的打包格式互不兼容（见 `slimquant_w4a8_marlin.py:803–865` 各自的转换函数），切后端时必须保证权重重排与计算内核成对切换。

**6. 源码与实操**

| 入口 | 看什么 |
|---|---|
| `inf/P.sh:71–73, 88–94`、`inf/D.sh:80–81` | Prefill MegaMoE 与 Decode Masked HIPC 全套开关 |
| `sglang/srt/layers/quantization/slimquant_w4a8_marlin.py:795–865` | 不同后端如何各自重排 INT4 权重及 `scale/16` 约定 |
| `sglang/srt/layers/moe/ep_moe/layer.py:162`、`:1947–2036` | Decode 端 `_use_w4a8_masked_hipc` 切换与两次专家 GEMM 调用 |
| `sglang/srt/layers/moe/mega_moe.py:360–420` | Prefill Eager 模式下 `SGLANG_HCU_W4A8_SHARED_OVERLAP=1` 如何用独立 stream 重叠共享与路由专家 |
| `/usr/local/lib/python3.10/dist-packages/megamoe/dcu_megamoe_opt/csrc/kernels/` | **容器自带完整微架构源码**：`w4a8_gemm.cu`、`w4a8_route.cu`、`w4a8_intrinsics.h`、`W4A8_ORIGIN.md` |

开源参考仓：[HYGON-AI/deepgemm-das](https://github.com/HYGON-AI/deepgemm-das)、[HYGON-AI/Moe](https://github.com/HYGON-AI/Moe)、[HYGON-AI/hytlass](https://github.com/HYGON-AI/hytlass)。已对照容器源码核验。进阶阶段最值得精读的就是容器里自带的 `w4a8_intrinsics.h` 和 `w4a8_gemm.cu`，能直接看到真实的 Direct-to-LDS 指令和 INT4 寄存器解包实现。

#### 【卡片 20】 HIP 运行时收口与硬件温控/频率基线锁死

**相关配置** `HIP_GRAPH_USE_CMD_CACHE=1`、`HIP_GRAPH_ACCUMULATE_DISPATCH=1`、`HIP_BUFFER_EXTRA_SIZE=0`、`GPU_MAX_HW_QUEUES=3`（D）/ `5`（P）、`HSA_USE_SVM=0`、`SGLANG_ROCM_USE_MULTI_STREAM=0` + 服务器 BMC 散热锁频  
**来源归属** `ROCm/HIP 运行时 + 本机硬件运维实战`（HIP/HSA 环境变量来自 ROCm/DTK 运行时；BMC 拉满风扇防 `90°C` 降频为本机双机 8 卡实测踩坑基线）

**1. 模型位置与优化目的**

位于 **全栈最底层的 HIP/ROCm 运行时驱动与物理机散热供电底座**，影响每一次 kernel 发射、每一次 HIP Graph 回放、每一次显存分配，以及所有硬件计算单元的实际运行主频。

目的有两个：
1. **压低运行时固定税**：让 HIP Graph 命令包可缓存复用、收回多余显存对齐填充、收紧硬件队列数与关掉不必要的多流开销；
2. **杜绝硬件热节流**：把 8 张卡在满载压测下的温度和核心主频死死锁在满血基线，防止“代码没改但跑着跑着性能莫名腰斩 25%”的硬件玄学退化。

**2. 基础操作**

| 层面 | 关键配置（核对 `inf/P.sh:33–45`、`inf/D.sh:36–47, 105`） | 它在底层干什么 |
|---|---|---|
| **HIP Graph 回放** | `HIP_GRAPH_USE_CMD_CACHE=1`<br>`HIP_GRAPH_ACCUMULATE_DISPATCH=1` | 缓存 Graph 回放的硬件命令包并合并下发，避免每次 replay 重复组装命令队列（旧版脚本曾设为 `CMD_CACHE=0`） |
| **硬件队列与指令池** | `GPU_MAX_HW_QUEUES=3`（D）/ `5`（P）<br>`ROC_AQL_QUEUE_SIZE=131072`<br>`HSA_KERNARG_POOL_SIZE=8388608`<br>`HIP_KERNEL_BATCH_CEILING=100` | 限制过多硬件队列导致的资源切分与调度争抢；给足 AQL 环形队列与内核参数池空间，防长图回放阻塞 |
| **显存与多流收口** | `HIP_BUFFER_EXTRA_SIZE=0`<br>`HSA_USE_SVM=0`<br>`SGLANG_ROCM_USE_MULTI_STREAM=0` | 取消 HIP 分配器默认额外填充省显存；禁用不必要的 SVM 路径；D 端关闭多流避免小步切换与事件同步开销 |
| **PCIe / 拷贝阈值** | `HSA_FORCE_FINE_GRAIN_PCIE=1`<br>`GPU_FORCE_BLIT_COPY_SIZE=16`（D）<br>`HIP_H2D/D2H_*_THRESHOLD`（P） | 控制小包 H2D/D2H 走 Blit/DMA 拷贝策略与细粒度 PCIe 一致性 |
| **硬件散热与主频** | BMC 风扇策略拉满（`10k–12.8k RPM`） | 维持 BW1100 满载核心温度远低于节流阈值，锁死满载主频 `1350 MHz` |

**3. 新旧路径（本次真实硬件踩坑对比）**

```text
旧状态（踩坑现场）
  软件侧：HIP_GRAPH_USE_CMD_CACHE=0，未收口 HIP_BUFFER_EXTRA_SIZE / GPU_MAX_HW_QUEUES / HSA_USE_SVM
  硬件侧：`<DECODE_MGMT_IP>` BMC 默认保守风扇策略
    → 满载压测几分钟后卡温冲上 90°C
    → 触发热节流，核心主频从 1350 MHz 跌至 1000 MHz（直接掉速 ~25%！）
    → 任何软件 A/B 对比结果都会被降频噪声彻底污染

新基线（现网 D.sh / P.sh + BMC 锁散热）
  软件侧：全套 HIP Graph 缓存 + 队列/显存收口对齐 v2-opt 新版基线
  硬件侧：BMC 风扇拉满（10k–12.8k RPM）
    → 持续满载温度稳在 ≤ 38°C，8 卡主频全程锁死 1350 MHz
    → 同负载重复压测方差极低，所有软件 A/B 结论可信
```

**4. 为什么快**

1. **硬件锁频是最硬的底盘**：主频从 `1000 MHz` 恢复到 `1350 MHz` 本身就是 **+35% 的算力与片上吞吐差距**；如果不先锁死频率，后面调 10 个算子都不如拉满风扇来得实在。
2. **软件运行时降抖动**：`HIP_GRAPH_USE_CMD_CACHE=1` 减少每次 Decode step 回放 3 组 Graph 的主机/驱动下发延迟；`HIP_BUFFER_EXTRA_SIZE=0` 辅助减少显存边角损耗。

**5. 通用性与适用条件**

**`Tier 1` 100% 通用——做任何压测与性能优化的第 0 步铁律！**
无论换 NVIDIA、AMD 还是海光平台，动任何模型参数和算子代码前，必须先确认：散热风道正常、满载不降频、ECC 无告警、核心功耗未撞软墙、日志调试开关（如 `NCCL_DEBUG`、`HIPBLASLT_LOG_LEVEL`、`ROCBLAS_LAYER`，见 `D.sh:24–26` 的 `unset`）全部清空。

**6. 源码与实操**

| 入口 / 巡检命令 | 看什么 |
|---|---|
| `inf/P.sh:33–45`、`inf/D.sh:24–27, 36–47, 105` | 调试变量清理 + 全套 HIP/HSA 运行时环境变量 |
| `hy-smi --showtemp --showclocks --showpower --showuse` | 压测前、中、后三阶段巡检卡温、主频（确认 `1350 MHz`）、功耗与利用率 |

已对照现场脚本并经本机 `<DECODE_MGMT_IP>` 热节流排查与 BMC 调速实测核验。养成习惯：**每轮正式压测前跑一遍 `hy-smi` 看温度和频率，确认不在降频态再记数。**

---

## 五、遇到新模型怎么不再“像无头苍蝇”？（五层定位 SOP）

以后拿到一个**全新模型 + 新业务 SLA**，严格按下面 5 步走，就能把未知问题精准映射到上面的某几张卡片上：

```mermaid
flowchart TD
    S0["第0步: 锁硬件与口径<br/>查温度/主频/风扇(卡片20); 固定语料; 抽出无噪声 ms/step"] --> S1["第1步: 看 config.json 过一遍体检单<br/>(Dense/MoE? GQA/MLA/DSA? 量化格式? 词表大小? 有无MTP?)"]
    S1 --> S2["第2步: 抓 1-2 个稳定 step 的 Profiler Trace<br/>列出 Top-10 耗时 Kernel 和 CPU 空洞, 只打 Top-3 热点"]
    S2 --> B{"用 Roofline 判断 Top-3 热点瓶颈类型"}
    B -->|"显存/槽位不够 or 排队偏斜"| P1["查 L5 显存账本 & L4 调度<br/>对应卡片 14, 15, 16, 17"]
    B -->|"跨卡/PD 传输占大头"| P2["查 L3 通信与流水线<br/>对应卡片 10, 11, 12, 13"]
    B -->|"大量小核 / HBM 带宽打满"| P3["查 L2 融合/零拷贝/算法减算<br/>对应卡片 01–08"]
    B -->|"大 GEMM / TopK 算力打满"| P4["查 L2/L1 BLAS 搜优与定制内核<br/>对应卡片 09, 18, 19"]
    P1 --> AB["单变量 A/B 验证<br/>核对 吞吐 + 延迟 + 显存 + 精度"]
    P2 --> AB
    P3 --> AB
    P4 --> AB
```

### 5 分钟新模型速查表（看到特征 → 立刻检查对应卡片）

- **模型用了激活量化（FP8 / W4A8 / W8A8 INT8）** → 立刻查 **卡片 01、02**（Norm+Quant、SiLU+Quant 融合有没有生效）。
- **模型是 MLA / 稀疏注意力（DSA/NSA）** → 立刻查 **卡片 03、04、05、08、09、11**（QCat 原地写、Draft 阶段融合、MTP IndexShare、Exact TopK、流式 Index-K）。
- **模型是 MoE + EP** → 立刻查 **卡片 05、07、14、16、17、19**（Fused Gate、DeepEP `max_dispatch` 显存账本、Weight View Copy、DP 调度同步、Grouped GEMM）。
- **模型带投机解码（EAGLE / MTP）且词表 >100k** → 立刻查 **卡片 03、06、08、13**（Draft 阶段融合、VP+IPC Gather、IndexShare）。
- **业务是 PD 分离 + Prefix Cache** → 立刻查 **卡片 10、11、15**（Early-Send、Stream Index-K、`round_robin` 均衡与 Router 抗熔断）。

---

## 六、代码地图与 `HYGON-AI` 开源仓速查（指挥 Agent 精准定位用）

容器内根目录：`/usr/local/lib/python3.10/dist-packages/` 与 `/opt/glm53/`。

| 代码层 | 容器内位置与形态 | 对应 `HYGON-AI` GitHub 开源仓 | 能否让 Agent 直接改 |
|---|---|---|---|
| **SGLang 框架层** | `sglang/srt/`（纯 `.py`） | [sglang-das](https://github.com/HYGON-AI/sglang-das) / [sglang-plugin-das](https://github.com/HYGON-AI/sglang-plugin-das) / [adapter-das](https://github.com/HYGON-AI/adapter-das) | **✅ 直接改 `.py` 即生效** |
| **SGLang 内置算子层** | `sglang/kernels/`（`519 .py` + `211 .cu/.cuh`）+ `srt` 内联 Triton/JIT | 同上 | **✅ 直接改/新增 Triton 或 `.cuh`，运行时自动 JIT**（练手首选！） |
| **`lightop`** | `143 .py` + `7 .so`（`op.so`） | [lightop](https://github.com/HYGON-AI/lightop)（另参考 [BoltOPs](https://github.com/HYGON-AI/BoltOPs)、[TileKernels-das](https://github.com/HYGON-AI/TileKernels-das)） | 容器内 `.py` 可改；C++ 内核去 GitHub 仓看/重编 |
| **`deepgemm`** | `25 .py` + `2 .so`（`configs/w4a8_masked_hipc.py` 可读） | [deepgemm-das](https://github.com/HYGON-AI/deepgemm-das)、[Moe](https://github.com/HYGON-AI/Moe)、[hytlass](https://github.com/HYGON-AI/hytlass)、[composable_kernel-das](https://github.com/HYGON-AI/composable_kernel-das) | 容器内 `configs/*.py` 可调；C++ 内核去 GitHub 仓看/重编 |
| **`flash_mla`** | `3 .py` + `1 cuda.so` | [FlashMLA-das](https://github.com/HYGON-AI/FlashMLA-das)、[flash-attention-das](https://github.com/HYGON-AI/flash-attention-das) | 容器内黑盒 `.so`；完整 HIP 源码在 GitHub 仓 |
| **`aiter`** | `217 .py` + `53 jit/*.so` | [aiter-das](https://github.com/HYGON-AI/aiter-das) | 通信与调度 `.py` 可改；完整源码在 GitHub 仓 |
| **`megamoe`** | `18 .py` + `6 .so` + **`17 .cu/.cuh/.cpp`** | 镜像内自带完整源码 | **✅ 容器内自带 `.cu/.cuh` 源码**，可直接精读 |
| **`hcu_ops` / `sgl_kernel`** | 预编译 `.so` | `hcu_ops` 暂未单列公开主仓 | 容器内黑盒，可在 SGLang 侧写 Triton/JIT 替代实验 |
| **通信 / PD / 编译器 / 工具** | 系统库与容器工具 | [DeepEP-das](https://github.com/HYGON-AI/DeepEP-das)、[rocSHMEM-das](https://github.com/HYGON-AI/rocSHMEM-das)、[UltraEP-das](https://github.com/HYGON-AI/UltraEP-das)、[mooncake-das](https://github.com/HYGON-AI/mooncake-das)、[LMCache-das](https://github.com/HYGON-AI/LMCache-das)、[triton-das](https://github.com/HYGON-AI/triton-das)、[pytorch-das](https://github.com/HYGON-AI/pytorch-das)、[one-click-quant](https://github.com/HYGON-AI/one-click-quant)、[inference-cookbook-das](https://github.com/HYGON-AI/inference-cookbook-das)、[SkillHub](https://github.com/HYGON-AI/SkillHub) | 全部开源可读；重编 `.so` 前务必核对与镜像版本的 commit/API 一致性，并在独立开发容器测试 |
| **BLAS 调优配置** | `/opt/glm53/tuning/accepted.config` + `rocblas/library_gpu6` | 镜像内置 | **✅ `accepted.config` 为纯文本**，Agent 可自动解析与生成 |

---

## 七、如何用 Agent 做算子与全栈优化（能力边界 + 6 步闭环 + 成长路线）

### 1. 你和 Agent 怎么分工最有效？

- **✅ Agent 可主导（70%–80% 工作量）**：源码审计找隐蔽开关（卡片 03/06/08/14/15）、显存账本与自动化 A/B（卡片 16/17）、零拷贝框架改造（卡片 04）、**Triton 级 Memory-bound 融合算子**（卡片 01/02/07）、以及离线 BLAS 搜优流水线（卡片 18）。
- **🤝 人机协同**：HIP/CUDA C++ 定制内核（卡片 09 的 `topk_v2_hybrid.cuh`、卡片 05 的 `mqa_logits`）、复杂异步通信防竞态与 Graph 兼容（卡片 10/11/13）——**你定算法不变式与同步边界，Agent 写代码、写对抗单测并跑压测**。
- **⚠️ 你的核心护城河（必须自己修）**：指令级微架构极限压榨（卡片 19 的 W4A8 汇编/LDS Swizzle/VGPR 排布）、看懂 `rocprof` 硬件计数器、以及端到端架构与业务取舍。

### 2. 指挥 Agent 写算子的 6 步标准闭环

1. **锁基线**：验温度主频，抽无噪声核心指标（如 `ms/step`）。
2. **抓 Trace**：只盯 Top-3 耗时热点，不碰占比 <1% 的边角。
3. **Roofline 定性**：算出有效 `GB/s` 和 `TFLOPS`，分清是 Memory-bound、Compute-bound 还是 Launch/Sync-bound。
4. **给 Agent 下“验收合同”**：明确输入输出 layout + PyTorch 黄金 Reference + 精度容差 + 真卡 microbenchmark 脚本 + 环境变量开关。
5. **单变量端到端 A/B**：微基准赢了再接进 SGLang，单变量对比速度、显存、尾延迟。
6. **精度与稳态回归**：过 EvalScope / MMLU-Pro 和并发长稳压测，确认不掉点、不 OOM、不卡死。

### 3. 四阶段落地练手计划（按顺序打怪升级）

1. **阶段 1（先看清全局，1–2 个月）**：啃完 **卡片 15、16、17、20、03、04、08**；在机器空闲时抓一份 `100k B=1` 的 profiler trace，亲眼把 `68.37 ms/step` 拆成饼图。
2. **阶段 2（亲手写 Triton 算子，2–4 个月）**：啃完 **卡片 01、02、07**；让 Agent 配合你在 BW1100 上独立用 Triton 写出 `Fused RMSNorm + Per-Token INT8 Quant` 和 `Fused SiLU×Mul + Quant`，跑单测并和 `lightop` 比带宽。
3. **阶段 3（深入 HIP C++ 与多卡通信，4–8 个月）**：啃完 **卡片 05、06、09、10、11、12、13、14**；clone `HYGON-AI/lightop`、`FlashMLA-das`、`aiter-das`，精读 `topk_v2_hybrid.cuh` 与 `draft_lm_head_vp.py`，在本机跑通一次 `DSA DCP`（`DP4×TP2×DCP2`）实验。
4. **阶段 4（微架构与极限 GEMM，8 个月+）**：啃完 **卡片 18、19**；用 Agent 搭一套自动化 `hipBLASLt` 离线搜优脚本复现 `accepted.config`，并精读容器里现成的 `megamoe` `w4a8_gemm.cu` + `rocprof` 硬件计数器。
