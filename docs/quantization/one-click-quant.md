---
title: 海光 one-click-quant 架构与模型量化笔记
date: 2026-12-08
description: 从零梳理量化原理与两套 INT4 打包契约，拆解 7 大开源模型族混合精度选层实战，内置交互式架构图。
pageClass: quant-notes-page
outline: [2, 3]
---

<header class="doc-intro">
  <p class="doc-eyebrow">HYGON-AI / one-click-quant · main@9171d1f</p>
  <h1>海光 one-click-quant 架构、模型量化与推理优化</h1>
  <p class="doc-lead">
    本文先从零梳理大模型量化的完整原理（权重/激活/KV、数值编码、粒度、离群值与主流算法），再以海光开源工具 <code>one-click-quant</code> 源码为基线，拆解执行路径、七大模型族选层实战、新模型接入核验与推理性能优化。
  </p>
  <div class="doc-meta-bar">
    <span>更新：2026-12</span>
    <span>覆盖：零基础量化原理 · 7 大模型族实战</span>
    <a href="#architecture">交互式架构图 →</a>
    <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49" target="_blank" rel="noopener noreferrer">固定源码快照 ↗</a>
  </div>
</header>

<span class="section-anchor" id="principles"></span>

## 1. 量化原理

### 1.1 什么是模型量化？先分清权重、激活与 KV Cache

大语言模型本质上是一个由几十亿到上万亿个小数（参数）组成的巨型矩阵计算网络。训练完成后，这些小数通常以 **16 位浮点数（BF16 或 FP16，每个数占 2 字节）** 存盘。

**量化（Quantization）**做的事情非常直白：把原本用 16 位高精度小数表示的数字，改用 **8 位（1 字节）甚至 4 位（0.5 字节）** 的低精度数字来近似表示——用尽量小的精度损失，换取显存占用大幅下降和推理加速（实际误差与加速幅度需按模型与算子分别实测）。

要看懂所有量化术语（比如 `W4A8`、`W8A8`），必须先分清大模型推理时的**三个核心对象**：

- **权重（Weights，简称 `W`）**：模型训练完成后固定保存在磁盘里的参数矩阵。它们在推理期间**不会随用户输入改变**，因此可以提前离线压缩好。
- **激活（Activations，简称 `A`）**：你输入一段提示词（Prompt）后，数据流经每一层神经网络时实时算出来的中间向量。每次输入内容不同，激活值也**实时变化**。
- **KV Cache（键值缓存）**：模型逐字生成回答时，为了不必每生成一个新字就重算前面所有字的注意力，把历史 token 的 Key 和 Value 向量缓存在显存里。对话越长、并发越高，KV Cache 占用的显存越大。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>直观图解：一次大模型推理中，权重 (W)、激活 (A) 与 KV Cache 各自在哪里</strong>
    <span>理解 W4A8 / W8A8 / KV 量化分别压的是哪一部分</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 228" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Transformer 推理中权重、激活与 KV Cache 位置示意图">
      <defs>
        <marker id="arw1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <!-- Input Activation -->
      <rect x="12" y="48" width="132" height="58" class="box-a"/>
      <text x="78" y="71" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">激活 A (实时输入)</text>
      <text x="78" y="91" text-anchor="middle" class="t-s">随当前文本动态变化</text>
      <path d="M144 77 H172" class="edge"/>
      <!-- Attention Compute -->
      <rect x="176" y="30" width="232" height="94" class="box"/>
      <text x="292" y="53" text-anchor="middle" class="t-h">Attention 线性层：Y = A × Wᵀ</text>
      <rect x="194" y="64" width="196" height="46" class="box-w"/>
      <text x="292" y="84" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">权重 W (固定存盘)</text>
      <text x="292" y="100" text-anchor="middle" class="t-s">可离线压成 INT4 / INT8 / FP8</text>
      <!-- KV Cache branch -->
      <path d="M292 124 V146" class="edge"/>
      <rect x="158" y="150" width="268" height="36" class="box-kv"/>
      <text x="292" y="172" text-anchor="middle" class="t-m" fill="var(--fp8-fg,#1d4ed8)">KV Cache · 历史 K/V 向量 (独立精度)</text>
      <!-- Middle Activation -->
      <path d="M408 77 H442" class="edge"/>
      <rect x="446" y="48" width="136" height="58" class="box-a"/>
      <text x="514" y="71" text-anchor="middle" class="t-m" fill="var(--int8-fg,#0f766e)">中间激活 A'</text>
      <text x="514" y="91" text-anchor="middle" class="t-s">送入 FFN / MoE</text>
      <!-- FFN / MoE -->
      <path d="M582 77 H618" class="edge"/>
      <rect x="622" y="30" width="224" height="94" class="box"/>
      <text x="734" y="53" text-anchor="middle" class="t-h">FFN / MoE 专家层</text>
      <rect x="638" y="64" width="192" height="46" class="box-w"/>
      <text x="734" y="84" text-anchor="middle" class="t-m" fill="var(--int4-fg,#92400e)">专家权重 W (占全模 90%+)</text>
      <text x="734" y="100" text-anchor="middle" class="t-s">压缩收益最大，首选 INT4</text>
      <!-- Bottom takeaway -->
      <line x1="12" y1="199" x2="848" y2="199" stroke="var(--border,#e5e7eb)"/>
      <text x="12" y="217" class="t-s">W4A8 含义：权重 W 离线存 4-bit，激活 A 算矩阵乘前动态量化成 8-bit · KV Cache 精度单独配置</text>
    </svg>
  </div>
</div>

#### 为什么要量化？算清显存与速度两笔账

大模型推理分为两个截然不同的阶段，量化对它们的帮助各不相同：

1. **Prefill 阶段（读入整段提示词，决定首字延迟 TTFT）**：一次并行处理成百上千个输入 token，属于**计算密集型（Compute-Bound）**。此时只有把权重和激活都量化到低比特（如 `W8A8`、`W4A8`）并命中硬件低比特矩阵乘单元，才能显著加速。
2. **Decode 阶段（逐字往外吐答案，决定每字延迟 TPOT）**：每吐出 1 个新字，计算量很小，低并发下显卡必须把整批激活的权重从显存（HBM）搬运到计算核心里读一遍，属于**显存带宽受限（Memory-Bandwidth Bound）**。把权重从 16-bit 压到 4-bit，需要搬运的数据量直降近 4 倍，同时腾出巨量显存给 KV Cache 支持更长上下文与更高并发。

下面按“每参数字节数（十进制 GB，按经验口径含约 5%～9% 的 BF16 保留层与 scale 开销）”算一笔直观的纯权重显存账：

| 模型规模参考 | BF16 (16-bit) 纯权重 | W8A8 (8-bit) 纯权重 | 混合 W4A8（94% 专家 4-bit + 其余 8-bit） | 相对 BF16 体积 |
| --- | --- | --- | --- | --- |
| **70B 稠密模型** | ~140 GB | ~74 GB | ~40 GB（整网 4-bit 估算） | ~29% |
| **~397B 大 MoE**（如 Qwen3.5） | ~794 GB | ~417 GB | **~232 GB** | ~29% |
| **~671B 大 MoE**（如 DeepSeek-V3） | ~1,342 GB | ~704 GB | **~388 GB** | ~29% |

> 实际部署卡数除纯权重外，还须为 KV Cache 池、图捕获和运行时激活缓冲预留显存。例如 671B BF16 纯权重约 1,342 GB（约 1,250 GiB），单权重就几乎占满 20 张 64 GiB 显存卡；而压成混合 W4A8 后纯权重降至约 388 GB（约 361 GiB），在合理分片与 KV 预算下 8 卡即可装载。

---

### 1.2 整数量化怎么算？INT4 / INT8 范围、对称、非对称与步长精修

#### 先搞清楚：INT4 和 INT8 到底能存哪些整数？

初学者很容易把 4 位和 8 位有符号整数的范围记成 `-7 到 8` 或 `-127 到 128`——**其实多出来的那 1 个数在负数这边，不在正数这边**。

计算机用**二进制补码**存有符号整数，最高位是符号位（`0` 为非负，`1` 为负）：

| 目标格式 | 总码值数 | 完整有符号存储范围 | 严格对称量化常用范围 | 为什么少 1 个？ |
| --- | --- | --- | --- | --- |
| **INT4**（4 位） | `2⁴ = 16` 个 | **`[-8, 7]`**（8 个负 + `0` + 7 个正） | **`[-7, 7]`**（15 个） | `0` 占了 1 个位子，正数最大只能到 `0111₂ = +7`，最小负数 `1000₂ = -8` 在严格对称时留空不用。 |
| **INT8**（8 位） | `2⁸ = 256` 个 | **`[-128, 127]`**（128 个负 + `0` + 127 个正） | **`[-127, 127]`**（255 个） | 同理，正数最大是 `01111111₂ = +127`，最小负数 `10000000₂ = -128` 在严格对称时留空不用。 |

> 补充：也有不少工程实现（例如后文的 MiniMax-M3.1 和 GLM-5.3 INT4 脚本）算步长时按正侧最大刻度 `7` 算，但裁剪边界放宽到完整存储范围 `[-8, 7]`（零点仍为 `0`），把 `-8` 也利用起来。因此读具体代码时，要同时看 `qmin`、`qmax` 和零点 `z`。[ONNX INT4 与 INT8 类型定义](https://onnx.ai/onnx/api/classes.html#onnx.TensorProto) · [ONNX INT4 码值定义](https://onnx.ai/onnx/technical/int4.html)

#### 例 1：对称量化手算对比（同一个数组，分别量化到 INT4 与 INT8）

- **待量化浮点数组**：`x = [-1.0, 0.0, 4.0]`
- **目标精度**：分别量化到 **对称 INT4（`[-7, 7]`）** 和 **对称 INT8（`[-127, 127]`）**，零点均为 `z = 0`，直接就近取整（**RTN**，Round to Nearest）。

1. **量化到对称 INT4（`2⁴` 级，范围 `[-7, 7]`）**
   - **算步长 `s`**：数组最大绝对值是 `4.0`，正侧最大刻度是 `7`，每格代表 `s = 4 / 7 ≈ 0.5714`。
   - **取整得码值 `q = round(x / s)`**：
     - `-1.0 / 0.5714 = -1.75` → 取整为 `-2`
     - `0.0 / 0.5714 = 0` → 取整为 `0`
     - `4.0 / 0.5714 = 7` → 取整为 `7`
     - 得到 INT4 码值 `q = [-2, 0, 7]`。
   - **反量化还原 `q × s`**：`[-2 × 0.5714, 0, 7 × 0.5714] ≈ [-1.1429, 0.0, 4.0]`。元素 `-1.0` 产生了 **`0.143`** 的误差。

2. **量化到对称 INT8（`2⁸` 级，范围 `[-127, 127]`）**
   - **算步长 `s`**：最大绝对值仍是 `4.0`，但正侧最大刻度变成 `127`，每格代表 `s = 4 / 127 ≈ 0.0315`（刻度比 INT4 细了约 18 倍）。
   - **取整得码值 `q = round(x / s)`**：
     - `-1.0 / (4/127) = -31.75` → 取整为 `-32`
     - `0.0` → `0`
     - `4.0 / (4/127) = 127` → 取整为 `127`
     - 得到 INT8 码值 `q = [-32, 0, 127]`。
   - **反量化还原 `q × s`**：`[-32 × (4/127), 0, 127 × (4/127)] ≈ [-1.0079, 0.0, 4.0]`。同一个元素 `-1.0` 的误差从 `0.143` 骤降到 **`0.008`**。

| 量化目标 | 步长 `s` | 量化码值 `q` | 反量化结果 `q × s` | `-1.0` 的绝对误差 |
| --- | --- | --- | --- | --- |
| 对称 INT4 `[-7, 7]` | `4/7 ≈ 0.5714` | `[-2, 0, 7]` | `[-1.1429, 0.0, 4.0]` | `0.143` |
| 对称 INT8 `[-127, 127]` | `4/127 ≈ 0.0315` | `[-32, 0, 127]` | `[-1.0079, 0.0, 4.0]` | `0.008` |

#### 例 2：非对称量化怎么算？为什么多出一个“零点 `z`”？

- **待量化浮点数组**：`x = [-1.0, 0.0, 1.1, 4.0]`（在刚才 3 个数的基础上多加一个 `1.1`，方便看清不在刻度上的数如何舍入）
- **目标精度**：**非对称无符号 UINT4（`[0, 15]`，共 16 个整数）**

回头看例 1 的对称 INT4：数据全落在 `[-1, 4]` 里，但对称量化强行把刻度铺在 `[-4, 4]` 上，负半轴 `-7` 到 `-3` 这 5 个刻度全浪费了。**非对称量化**的做法是：不再强求以 `0` 为中心，而是把 16 个整数刻度 `[0, 15]` 严丝合缝铺在数据的实际区间 `[x_min, x_max] = [-1.0, 4.0]` 上：

1. **算步长 `s`（每格有多宽）**：数据总跨度 `4.0 - (-1.0) = 5.0`，整数 `0` 到 `15` 中间有 `15` 个间隔，所以每格宽 `s = 5 / 15 = 1/3 ≈ 0.3333`（比对称 INT4 的 `0.5714` 细得多）。
2. **算零点 `z`（浮点 `0.0` 落在第几格）**：码值 `0` 代表区间起点 `-1.0`，往右每加 1 格增加 `1/3`，走 3 格正好到达浮点 `0.0`（用公式算即 `z = round(0 - (-1.0) / (1/3)) = 3`）。也就是说，**整数码值 `3` 就代表真实的浮点 `0.0`**——记住这个偏移量 `z`，是为了保证原数据里的 `0`（例如 padding 或零权重）能被精确还原，不发生漂移。
3. **逐项量化（公式 `q = round(x / s) + z`）**：
   - `-1.0` → `round(-1.0 / (1/3)) + 3 = -3 + 3 = 0`
   - `0.0` → `round(0.0 / (1/3)) + 3 = 0 + 3 = 3`
   - `1.1` → `round(1.1 / (1/3)) + 3 = round(3.3) + 3 = 3 + 3 = 6`
   - `4.0` → `round(4.0 / (1/3)) + 3 = 12 + 3 = 15`
   - 最终得到 UINT4 码值 `q = [0, 3, 6, 15]`。
4. **逐项反量化（公式 `x̂ = (q - z) × s`，先减零点回原点，再乘每格宽度）**：
   - `0` → `(0 - 3) × (1/3) = -1.0`（零误差）
   - `3` → `(3 - 3) × (1/3) = 0.0`（零误差）
   - `6` → `(6 - 3) × (1/3) = 1.0`（相对原值 `1.1` 误差 `0.1`）
   - `15` → `(15 - 3) × (1/3) = 4.0`（零误差）

> 非对称量化也可以存成有符号 `[-8, 7]`，只需把上面所有码值和零点同时减 `8`（变成 `q = [-8, -5, -2, 7]`、`z = -5`），反量化出的数值一模一样。

把对称与非对称统一写成标准**整数仿射量化公式**：

<div class="formula-card">
  <div class="formula-body">
    $$q = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x}{s}\right) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = (q - z)\cdot s$$
  </div>
  <div class="formula-foot">
    <span><strong>对称量化：</strong> \(z = 0\)，常用 \(s = \frac{\max(|x|)}{q_{\max}}\)（INT8 取 \(127\)，INT4 取 \(7\)），矩阵乘中无零点交叉项，计算最快。</span>
    <span><strong>非对称量化：</strong> \(s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}\)，\(z = \mathrm{clip}\!\left(\mathrm{round}\!\left(q_{\min} - \frac{x_{\min}}{s}\right), q_{\min}, q_{\max}\right)\)，更贴合偏态分布，但需算子显式支持零点补偿。</span>
  </div>
</div>

> **为什么大模型权重几乎都选对称量化？** 把反量化表达式代进矩阵点积 `∑ a_k · (q_k - z) s = s ∑ a_k q_k - s·z ∑ a_k` 就能看到：只要 `z ≠ 0`，每次矩阵乘都要额外算一项 `-s·z ∑ a_k` 做零点补偿；而大模型权重分布本来就近似关于 `0` 对称，直接用 `z = 0` 精度几乎不亏，硬件算子却简单高效得多。[整数仿射量化论文](https://arxiv.org/abs/1712.05877)

#### 舍入误差 vs 裁剪误差：MiniMax-M3.1 的“最小二乘闭式精修”是什么意思？

前面都直接按最大绝对值 `absmax` 算步长。但如果一行 4096 个权重里，4095 个都在 `[-1, 1]`，偏偏只有 1 个极值是 `10`，硬按 `absmax = 10` 定步长，刻度会拉得非常粗，导致其余 4095 个正常权重的**舍入误差**暴增。反过来，如果我们主动把标尺缩到 `r · absmax`（比如 `r = 0.85`），虽然那 1 个极大值会被截断在边界上（引入一点**裁剪误差**），但整行的总均方误差（MSE）反而大幅下降。

仓库中 **MiniMax-M3.1** 的 [`quantize_minimax_m31_native.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py) 就是这么做的：先以 `absmax / 7`（`clamp(-7, 7)`）为基线，在 FP64 下试 17 组裁剪比例（`0.98 → 0.40`，裁剪候选放宽到 `clamp(-8, 7)`）挑出平方误差最小的 `(s, q)`，然后再做两轮**最小二乘闭式精修**。

拆开这两个看起来很学术的词，其实非常直白：

- **什么是“最小二乘”**？每个权重反量化后的误差是 `q_i · s - w_i`，“二乘”就是“平方”。把整行所有元素的误差平方加起来 `E(s) = ∑ (q_i · s - w_i)²`，我们要找一个最优步长 `s`，让这个误差平方和**最小**。
- **什么是“闭式”**？把已经选出来的整数码值 `q_i` 暂时固定不动，只把 `s` 当成未知数——此时 `E(s)` 就是初中/高中见过的**开口向上的一元二次抛物线**！直接对 `s` 求导并令导数等于 0（`2 ∑ q_i (q_i · s - w_i) = 0`），**不用反复试错，一步直接解出公式**：

<div class="formula-card">
  <div class="formula-body">
    $$s^* = \arg\min_{s} \sum_{i} (q_i \cdot s - w_i)^2 = \frac{\sum_{i} w_i \, q_i}{\sum_{i} q_i^2}$$
  </div>
  <div class="formula-foot">
    <span>“精修”就是：固定当前整数码 \(q_i\) 用上式算出更准的新步长 \(s^*\)，再用 \(s^*\) 重新量化评估；仅在总平方误差严格下降时采纳，最多迭代两轮（全程用 FP64 保证 CPU 与 HCU 跨设备选出一致结果）。</span>
  </div>
</div>

**手算一个小例子看效果**：为方便口算，假设一行权重 `w = [0.9, -1.8, 3.2]`，当前候选步长 `s = 1.0`，取整得整数码 `q = [1, -2, 3]`，还原值 `[1.0, -2.0, 3.0]`，平方误差和 = `(1.0 - 0.9)² + (-2.0 + 1.8)² + (3.0 - 3.2)² = 0.09`。现在固定 `q = [1, -2, 3]` 代入闭式公式精修步长：
- 分子 `∑ w_i q_i = 0.9×1 + (-1.8)×(-2) + 3.2×3 = 14.1`
- 分母 `∑ q_i² = 1² + (-2)² + 3² = 14`
- 算得新步长 `s* = 14.1 / 14 ≈ 1.00714`，重建值变为 `[1.00714, -2.01429, 3.02143]`，平方误差和降到约 **`0.08929`**。

<div class="callout">
  <div class="callout-title">工程细节 · Scale 落盘前预舍入（GLM-5.3）</div>
  <p>如果离线脚本先用 <code>FP32 scale</code> 量化权重，写盘时再转成 <code>BF16 scale</code>，线上反量化读到的是舍入后的 <code>BF16</code> 值，两者并不一致。<code>quantize_glm5_3_int4_channel.py</code> 在量化权重之前即先把 <code>scale</code> 舍入到 <code>BF16</code>，确保离线与线上位级完全对齐。</p>
</div>

---

### 1.3 整数与浮点格式全景：FP32/16、BF16、FP8、INT8、FP4/MXFP4/NVFP4 与两套 INT4

初学者常问：**同样是 8 位或 4 位，INT8 和 FP8、INT4 和 FP4 到底有什么区别？那些 `E2M1`、`E4M3FN`、`MXFP4`、`NVFP4` 又分别是什么意思？**

先看最本质的差别：
- **整数（INT8 / INT4）是均匀刻度**：相邻两个整数乘上同一个 `scale` 后，间距全程相等，硬件实现简单通用。
- **浮点数（FP32 / FP16 / BF16 / FP8 / FP4）是非均匀刻度**：它把二进制位拆成三段——**S（Sign，符号位）**、**E（Exponent，指数位）**、**M（Mantissa，尾数位，存放有效数的小数部分）**。因为带指数位，它在 `0` 附近刻度特别密、远离 `0` 时刻度变疏，更贴合大模型权重“大量集中在 0 附近、少数在尾部”的分布。

#### 拆开看懂 `E2M1`（4 位浮点）与 `FP8 E4M3FN`

1. **`E2M1` 是什么？4 个二进制位怎么拼出一个数？**  
   **E2M1** 就是 **1 位符号（S）+ 2 位指数（E）+ 1 位尾数（M）= 共 4 位**（当前主流 FP4 格式），指数偏置（`bias`）固定为 `1`：
   - **正规数（指数位 `E ≠ 00`）**：按二进制科学计数法，小数点前自带一个隐含的 `1`，数值 = `(-1)^S × (1 + M/2) × 2^(E - 1)`。
     - 举例 `0 | 10 | 1`：`S = 0`（正），`E = 10₂ = 2`（扣除偏置 1 得实际指数 `1`），`M = 1`（小数部分 `1/2 = 0.5`）→ `(1 + 0.5) × 2¹ = 3`；把首位 `S` 改成 `1` 就是 `-3`。
     - 最大正值 `0 | 11 | 1`：`E = 3`（实际指数 `2`），`M = 1` → `(1 + 0.5) × 2² = 6`。
   - **次正规数（指数位 `E = 00`）**：专门用来表示 `0` 和最靠近 `0` 的极小数，省去隐含的 `1`，指数固定为 `2^(1 - bias) = 2⁰ = 1`。因此 `0 | 00 | 1` 表示 `0.5 × 1 = 0.5`，`0 | 00 | 0` 表示 `0`。
   - 把 8 种非负组合全算出来，**E2M1 只能表示 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`**（加负号共 16 个编码，全部都是有限数，没有无穷大也没有 NaN）。可以看到 0～2 间距 `0.5`、2～4 间距 `1`、4～6 间距 `2`，越靠 0 越精细。[ONNX E2M1 编码表](https://onnx.ai/onnx/technical/float4.html)

2. **`FP8 E4M3FN` 是什么意思？`FN` 代表什么？**  
   - **`E4M3`** 指 `1S + 4E + 3M`（1 位符号 + 4 位指数 + 3 位尾数，共 8 位，指数偏置 `bias = 7`）。
   - **`FN`** 按 ONNX 规范表示 **Finite + NaN（仅有限数 + 非数值）**：传统 FP16/FP32 会专门划出编码表示正负无穷大（`±Inf`），但 8 位空间太紧，E4M3FN 直接**取消了 `±Inf`**，只保留 `NaN`（Not a Number，非数值，编码 `S.1111.111`），把多出来的编码全留给正常有限数，于是最大正值能到 **`448`**（`(1 + 6/8) × 2^(15 - 7) = 448`）。
   - （在 ROCm / DCU 生态中有时还会遇到 **`E4M3FNUZ`** 变体：`UZ` 表示 Unsigned Zero 无负零，`bias = 8`，最大正值 `240`，第 3 章核对源格式时需区分。）[ONNX FP8 格式](https://onnx.ai/onnx/technical/float8.html)

#### 搞清 `普通 FP4`、`MXFP4`、`NVFP4` 的区别

- **普通 FP4（E2M1）**只是**单个 4 位数的编码规则**——它最大只能表示 `6`，非零最小只能表示 `0.5`，动态范围太窄，没法直接拿来存一整张权重矩阵。
- **MXFP4** 和 **NVFP4** 底层每个元素用的**全都是 E2M1**，区别在于**怎么把相邻元素分组并挂共享 scale**：
  - **MXFP4（OCP 微缩放标准）**：**每 32 个 E2M1 元素共享 1 个 8 位 `E8M0` scale**。`E8M0` 只有 8 位指数、0 位尾数，有效 scale 一定是 **2 的整数次幂**（`2^(val - 127)`），硬件实现最轻。
  - **NVFP4（NVIDIA 双层缩放格式）**：**每 16 个 E2M1 元素共享 1 个 8 位 `FP8 E4M3` 分块 scale**（块小了一半，且 scale 带 3 位尾数更精细），整张张量再额外配一个 **`FP32` 全局 scale**（双层缩放；注意核对源码里全局 scale 是乘还是除，如 MiniMax-M3.1 解码是 `e2m1 × block_scale / weight_global_scale`）。
- 举个反量化小例子：某元素 E2M1 解码得 `3`，所在块有效 scale 为 `2`，恢复出的权重就是 `3 × 2 = 6`。[OCP MX 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [NVIDIA NVFP4 格式说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

#### 格式全景对照表（含 FP32 / FP16）

| 数据格式 | 数值编码结构 | 典型 Scale 编码与粒度 | 在本仓常见角色 |
| --- | --- | --- | --- |
| <span class="badge badge-bf16">FP32</span> | `1S + 8E + 23M`（32-bit 单精度浮点） | 无（自带大动态范围） | 离线参考解码、误差校验、累加器及全局/通道 scale |
| <span class="badge badge-bf16">FP16</span> | `1S + 5E + 10M`（16-bit 半精度，精度高但范围窄易溢出） | 无 | 部分源权重或激活格式（比 BF16 尾数多、指数少） |
| <span class="badge badge-bf16">BF16</span> | `1S + 8E + 7M`（指数位宽同 FP32，不易溢出） | 无 | 大模型默认基线，及 Norm、Router、LM Head 等保留层 |
| <span class="badge badge-fp8">FP8 E4M3FN</span> | `1S + 4E + 3M`，最大有限值 `448`，无 Inf（另需区分 `FNUZ` 最大 `240`） | 源常用二维块 `128×128` 或 `32×32 (ue8m0)`；目标常用 Per-channel | DeepSeek-V3/V4.1、GLM-5.3-Flash、MiMo 源或目标 |
| <span class="badge badge-int8">INT8</span> | 有符号等距整数 `[-128, 127]`（严格对称 `[-127, 127]`） | Per-output-channel FP32 `weight_scale [N, 1]` | 共享专家、Dense MLP、指定 Attention 投影 |
| <span class="badge badge-fp4">FP4 (E2M1)</span> | `1S + 2E + 1M`，正值 `{0,0.5,1,1.5,2,3,4,6}` | 仅定义单元素编码，工程中须配合外层块 scale 使用 | MXFP4 / NVFP4 的底层元素编码 |
| <span class="badge badge-fp4">MXFP4</span> | E2M1 元素，每 2 个打包进 1 字节 `uint8`（偶数在低 4 位） | 每 32 个元素共享 1 字节 **E8M0** 纯指数（<code>s = 2<sup>val−127</sup></code>） | DeepSeek-V4.1、Kimi-K3、MiMo-V2.6 源专家；MiniMax H3 目标 |
| <span class="badge badge-fp4">NVFP4</span> | E2M1 元素，每 2 个打包进 1 字节 `uint8`（偶数在低 4 位） | 双层缩放：每 16 元素 1 个 FP8 E4M3 scale + 整张量 FP32 global scale | MiniMax-M3.1、Qwen3.8 源专家（4 个关联键名后缀） |
| <span class="badge badge-int4">INT4 契约 A</span> | **compressed-tensors (`pack-quantized`)**：码值 `+8` 转无符号，**8 个打入 1 个 `int32`**（小索引在低 4 位） | `s = absmax / 7`（`bf16`/`fp32`）；含 `.weight_packed` / `.weight_scale` / `.weight_shape` | GLM-5.3 / Flash、DeepSeek-V4.1、Hy4、MiMo-V2.6 RTN |
| <span class="badge badge-int4">INT4 契约 B</span> | **SlimQuant (`nibble-pair`)**：4 位补码直拼，**2 个打入 1 个 `int8`**（偶数在高 4 位） | **<code>s = (absmax / 7) / 16</code>**（FP32），`/16` 抵消算子高 4 位展开的 `×16` | `slimquant_ptq`、Kimi-K3、MiniMax-M3.1、Qwen3.8 混合版 |

#### 搞懂两套 INT4 的区别：用同一组码值 `[-2, 3]` 手算打包

PyTorch 与磁盘没有原生 4 位类型，必须把多个 4 位数拼进 `int32` 或 `int8` 里存盘。**两套 INT4 契约前面的量化结果完全一样，区别只在“怎么往字节里塞”和“scale 怎么存”**。

假设相邻两个权重的量化码值是 `q = [-2, 3]`，真实步长 `s = 0.5`，正确反量化值应为 `[-1.0, 1.5]`：

1. **INT4 契约 A（`compressed-tensors` 的 `pack-quantized`，如 GLM-5.3 / Hy4）**
   - **怎么塞**：先给每个有符号码值 **加 `8`**，平移成无符号 `[0, 15]`，于是 `[-2, 3]` 变成 `[6, 11]`；再沿输入维 `K` 每 **8 个**塞进 1 个 `int32`，**索引小的放低 4 位**（`6` 放 `bits 3..0`，`11` 放 `bits 7..4`……）。
   - **怎么还原**：解包时减回 `8` 拿回 `[-2, 3]`，乘以原样保存的 `weight_scale = 0.5` 得 `[-1.0, 1.5]`。（这里的 `+8` 只是打包存储编码，有效量化零点仍是 `0`。）
2. **INT4 契约 B（本仓 `SlimQuant` 的 `nibble-pair`，如 Kimi-K3 / MiniMax-M3.1）**
   - **怎么塞**：不加 8，直接取 4 位二进制补码（`-2` 是 `1110`，`3` 是 `0011`），每 **2 个**塞进 1 个 `int8` 字节，但顺序反过来——**偶数索引放高 4 位、奇数索引放低 4 位**，拼成 `1110_0011`（`0xE3`）。
   - **为什么要把存盘的 `weight_scale` 除以 16（存成 `0.5 / 16 = 0.03125`）？** 因为推理算子把这 1 字节拆回两个有符号 `int8` 参与矩阵乘时，为了省去算术右移和符号扩展指令，直接对偶数位做 `b & 0xF0`、对奇数位做 `b << 4`，把 4 位补码**留在 `int8` 的高 4 位**（符号位刚好对齐到最高位 bit 7）！留在高 4 位相当于乘了 `16`（`[-2, 3]` 展开成 `[-32, 48]`），所以离线时把 `weight_scale` 预先除以 `16`，运行时相乘刚好抵消，零额外开销还原 `[-1.0, 1.5]`。

> **排障速记**：MXFP4、NVFP4、INT4 契约 A 都是**偶数/小索引在低 4 位**；只有 INT4 契约 B（SlimQuant）是**偶数索引在高 4 位且 `scale` 预除 16**。绝不能只看文件 dtype 是 `int8` 还是 `int32` 就直接加载。[GLM 打包源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_int4_channel.py) · [MiniMax SlimQuant 导出](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py)

<div class="visual-card">
  <div class="visual-card-head">
    <strong>位布局图解：低比特浮点格式与仓库两套 INT4 打包契约</strong>
    <span>源码实证：GLM-5.3 / Hy4 (契约 A) vs Kimi-K3 / MiniMax-M3.1 (契约 B)</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 296" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="低比特浮点格式与两套 INT4 打包契约位布局图">
      <text x="8" y="20" class="lbl">1. 低比特浮点格式（非均匀刻度，零点附近分辨率更高）</text>
      <text x="8" y="48" class="sub">BF16 (16b)</text>
      <rect x="116" y="33" width="26" height="22" rx="4" fill="var(--bf16-bg,#f4f4f5)" stroke="var(--border-strong,#d1d5db)"/><text x="129" y="48" class="bit" fill="var(--bf16-fg,#52525b)">1S</text>
      <rect x="145" y="33" width="114" height="22" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/><text x="202" y="48" class="bit" fill="var(--fp8-fg,#1d4ed8)">8-bit Exponent</text>
      <rect x="262" y="33" width="98" height="22" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="311" y="48" class="bit" fill="var(--int8-fg,#0f766e)">7-bit Mantissa</text>
      <text x="394" y="48" class="sub">FP8 E4M3FN</text>
      <rect x="486" y="33" width="24" height="22" rx="4" fill="var(--bf16-bg,#f4f4f5)" stroke="var(--border-strong,#d1d5db)"/><text x="498" y="48" class="bit" fill="var(--bf16-fg,#52525b)">1S</text>
      <rect x="513" y="33" width="66" height="22" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/><text x="546" y="48" class="bit" fill="var(--fp8-fg,#1d4ed8)">4E (bias7)</text>
      <rect x="582" y="33" width="46" height="22" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="605" y="48" class="bit" fill="var(--int8-fg,#0f766e)">3M</text>
      <text x="640" y="48" class="sub">max = 448</text>
      <text x="8" y="82" class="sub">MXFP4 (u8)</text>
      <rect x="116" y="67" width="106" height="22" rx="4" fill="var(--fp4-bg,#ede9fe)" stroke="var(--border,#e5e7eb)"/><text x="169" y="82" class="bit" fill="var(--fp4-fg,#6d28d9)">High: w[2i+1]</text>
      <rect x="226" y="67" width="100" height="22" rx="4" fill="var(--fp4-bg,#ede9fe)" stroke="var(--border-strong,#d1d5db)"/><text x="276" y="82" class="bit" fill="var(--fp4-fg,#6d28d9)">Low: w[2i]</text>
      <text x="338" y="82" class="sub">+ 每32元素共享 E8M0: s=2^(val-127) · E2M1=±{0,0.5,1,1.5,2,3,4,6}</text>
      <line x1="8" y1="104" x2="852" y2="104" stroke="var(--border,#e5e7eb)"/>
      <text x="8" y="128" class="lbl">2. INT4 契约 A：compressed-tensors pack-quantized（int32 8-in-1，小索引在低位，+8 偏置）</text>
      <text x="8" y="156" class="sub">int32 [N, K/8]</text>
      <g transform="translate(116,140)">
        <rect x="0"   y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="41"  y="17" class="bit" fill="var(--int4-fg,#92400e)">b31..28 q7+8</text>
        <rect x="85"  y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="126" y="17" class="bit" fill="var(--int4-fg,#92400e)">b27..24 q6+8</text>
        <rect x="170" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="211" y="17" class="bit" fill="var(--int4-fg,#92400e)">b23..20 q5+8</text>
        <rect x="255" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="296" y="17" class="bit" fill="var(--int4-fg,#92400e)">b19..16 q4+8</text>
        <rect x="340" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="381" y="17" class="bit" fill="var(--int4-fg,#92400e)">b15..12 q3+8</text>
        <rect x="425" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="466" y="17" class="bit" fill="var(--int4-fg,#92400e)">b11..8  q2+8</text>
        <rect x="510" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/><text x="551" y="17" class="bit" fill="var(--int4-fg,#92400e)">b7..4   q1+8</text>
        <rect x="595" y="0" width="82" height="26" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border-strong,#d1d5db)"/><text x="636" y="17" class="bit" fill="var(--int4-fg,#92400e)">b3..0   q0+8</text>
      </g>
      <text x="116" y="182" class="sub">键名：.weight_packed (int32) + .weight_scale (bf16/fp32) + .weight_shape (int64) · 有效零点仍为 0</text>
      <line x1="8" y1="198" x2="852" y2="198" stroke="var(--border,#e5e7eb)"/>
      <text x="8" y="222" class="lbl">3. INT4 契约 B：SlimQuant nibble-pair（int8 2-in-1，偶数 K 在高 4 位，scale 预除 16）</text>
      <text x="8" y="250" class="sub">int8 [N, K/2]</text>
      <g transform="translate(116,234)">
        <rect x="0"   y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border-strong,#d1d5db)"/><text x="82"  y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 7..4 : q_even &amp; 0xF</text>
        <rect x="170" y="0" width="164" height="26" rx="4" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/><text x="252" y="17" class="bit" fill="var(--int8-fg,#0f766e)">bits 3..0 : q_odd &amp; 0xF</text>
        <rect x="348" y="0" width="329" height="26" rx="4" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border-strong,#d1d5db)"/><text x="512" y="17" class="bit" fill="var(--text-1,#18181b)">weight_scale = (absmax / 7) / 16</text>
      </g>
      <text x="116" y="276" class="sub">键名：.weight (int8 [N, K/2]) + .weight_scale (fp32 [N, 1]) · 混用契约 A/B 会导致解包错位或缩放差 16 倍</text>
    </svg>
  </div>
</div>

<div class="callout danger">
  <div class="callout-title">高频陷阱 · MXFP4 E8M0 解码不可重复减 2</div>
  <p>FP4 E2M1 的最大正规指数为 <code>e_max = 2</code>（最大幅值 <code>6 = 1.5 × 2²</code>），按 OCP MX 规范，源权重编码生成 E8M0 字节时已经减过一次 2（<code>val = floor(log2(absmax)) - 2 + 127</code>）。因此离线解码还原 FP32 时，存储的 E8M0 字节已直接对应反量化缩放因子 \(s = 2^{\text{val} - 127}\)，若再减 2 会导致权重整体缩小 4 倍。查阅 <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi/kimi_k3_mxfp4_to_int4.py"><code>kimi_k3_mxfp4_to_int4.py</code></a> 时注意：文件头注释仍写着旧公式 <code>2^(value - 127 - 2)</code>，实际以 <code>decode_mxfp_scale</code> 函数中的 <code>val - 127</code> 为准。</p>
</div>

---

### 1.4 量化粒度、静态/动态与常见方案

**量化粒度（Granularity）**解决的是“**多少个数字共用同一个 `scale`**”的问题。以线性层权重矩阵 `W[N, K]` 为例（`N` 为输出通道数，`K` 为输入特征数，推理计算 `Y = X Wᵀ`），拆得越细精度越高，但额外存储和算子约束也越多：

| 粒度 | 谁共用同一个 scale | scale 逻辑形状 | 精度与工程权衡 |
| --- | --- | --- | --- |
| **Per-tensor（逐张量）** | 整张大矩阵共用 1 个 | 标量 | 元数据最少，但哪怕 1 个异常值也会拉粗整张矩阵的刻度（PLE ngram 表有时采用）。 |
| **Per-channel（逐通道）** | 权重矩阵每一行（每个输出通道）各配 1 个 | `[N, 1]` | **海光 W8A8 / W4A8 最常用粒度**。不同输出通道互不干扰，且最容易放进矩阵乘后处理。 |
| **Per-group（逐组）** | 每一行再沿 `K` 切成每 128 或 32 个数一段 | `[N, ceil(K/G)]` | 局部自适应更强、精度更高（常见于 W4A16 或 MXFP4/NVFP4），但 scale 数量与算子约束增加。 |
| **Per-block（二维逐块）** | 把矩阵切成 `128×128` 或 `32×32` 的小方格，每格 1 个 | `[ceil(N/Bₙ), ceil(K/Bₖ)]` | DeepSeek、GLM-5.3-Flash 官方 FP8 源权重常用。转 channel 时须先还原浮点再重算。 |
| **Per-token（逐词元）** | 推理时每个输入 token 的激活向量单独配 1 个 | `[T, 1]` | 动态激活量化标配，互不影响不同 token 间的数值波动；须关注求 max 是否与上游算子融合。 |

#### 从整体流程看清最常见的 `Per-block` 与 `Per-channel`：分别在哪一步做？

先用一张 `2 × 4` 的小权重矩阵（竖线代表 `2 × 2` 分块边界）直观感受两者的切法差别：

~~~text
W = [ 1   -2  |  4   -8 ]
    [ 0.5 -1  |  2   -4 ]
~~~

- **Per-channel（按行切）**：第 1 行最大绝对值 `8`（`s = 8/7`），第 2 行 `4`（`s = 4/7`）。第 1 行的 `-2` 受同行的 `-8` 拖累，INT4 量化为 `-2`，反量化成 `-16/7 ≈ -2.286`。
- **Per-block（按左右 `2×2` 方格切）**：左块最大绝对值 `2`（`s = 2/7`），右块 `8`（`s = 8/7`）。第 1 行的 `-2` 落在左块，量化为 `-7`，反量化正好等于 `-2`。

理解了切法后，把它们放回**“源模型 → 离线量化/转换 → 在线推理”**整条链路里，就能一眼看清各自发生在哪一部分：

<div class="visual-card">
  <div class="visual-card-head">
    <strong>全链路图解：Per-block、Per-channel 与 Per-token 分别发生在哪一步</strong>
    <span>源 FP8 二维分块 → 离线重算逐通道 INT8/INT4 → 推理现场逐 token 激活 + 后处理统一缩放</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Per-block、Per-channel 与 Per-token 全链路位置流程图">
      <defs>
        <marker id="arw4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <!-- Stage 1: Per-block Source -->
      <rect x="10" y="14" width="246" height="164" class="f-card"/>
      <text x="133" y="36" text-anchor="middle" class="f-h">① 官方源权重（Per-block）</text>
      <text x="133" y="53" text-anchor="middle" class="f-s">原厂导出 FP8 checkpoint</text>
      <g transform="translate(26,64)">
        <rect x="0"   y="0"  width="104" height="28" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/>
        <text x="52"  y="18" text-anchor="middle" class="f-m" fill="var(--fp8-fg,#1d4ed8)">块00 · s₀₀</text>
        <rect x="110" y="0"  width="104" height="28" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/>
        <text x="162" y="18" text-anchor="middle" class="f-m" fill="var(--fp8-fg,#1d4ed8)">块01 · s₀₁</text>
        <rect x="0"   y="34" width="104" height="28" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/>
        <text x="52"  y="52" text-anchor="middle" class="f-m" fill="var(--fp8-fg,#1d4ed8)">块10 · s₁₀</text>
        <rect x="110" y="34" width="104" height="28" rx="4" fill="var(--fp8-bg,#dbeafe)" stroke="var(--border,#e5e7eb)"/>
        <text x="162" y="52" text-anchor="middle" class="f-m" fill="var(--fp8-fg,#1d4ed8)">块11 · s₁₁</text>
      </g>
      <text x="133" y="148" text-anchor="middle" class="f-s">二维 128×128 或 32×32 切块</text>
      <text x="133" y="165" text-anchor="middle" class="f-s">落盘 FP8 + weight_scale_inv</text>
      <!-- Arrow 1 -> 2 -->
      <text x="281" y="84" text-anchor="middle" class="f-s">离线转换</text>
      <path d="M258 96 H302" class="f-edge"/>
      <!-- Stage 2: Per-channel Offline -->
      <rect x="306" y="14" width="248" height="164" class="f-card"/>
      <text x="430" y="36" text-anchor="middle" class="f-h">② 离线量化（Per-channel）</text>
      <text x="430" y="53" text-anchor="middle" class="f-s">one-click-quant 转换脚本</text>
      <g transform="translate(328,64)">
        <rect x="0"   y="0"  width="146" height="18" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/>
        <text x="73"  y="13" text-anchor="middle" class="f-m" fill="var(--int4-fg,#92400e)">输出通道 0（整行 K）</text>
        <rect x="152" y="0"  width="52"  height="18" rx="4" fill="var(--bg,#fff)" stroke="var(--border-strong,#d1d5db)"/>
        <text x="178" y="13" text-anchor="middle" class="f-m" fill="var(--text-1,#18181b)">s_w0</text>
        <rect x="0"   y="22" width="146" height="18" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/>
        <text x="73"  y="35" text-anchor="middle" class="f-m" fill="var(--int4-fg,#92400e)">输出通道 1（整行 K）</text>
        <rect x="152" y="22" width="52"  height="18" rx="4" fill="var(--bg,#fff)" stroke="var(--border-strong,#d1d5db)"/>
        <text x="178" y="35" text-anchor="middle" class="f-m" fill="var(--text-1,#18181b)">s_w1</text>
        <rect x="0"   y="44" width="146" height="18" rx="4" fill="var(--int4-bg,#fef3c7)" stroke="var(--border,#e5e7eb)"/>
        <text x="73"  y="57" text-anchor="middle" class="f-m" fill="var(--int4-fg,#92400e)">输出通道 2（整行 K）</text>
        <rect x="152" y="44" width="52"  height="18" rx="4" fill="var(--bg,#fff)" stroke="var(--border-strong,#d1d5db)"/>
        <text x="178" y="57" text-anchor="middle" class="f-m" fill="var(--text-1,#18181b)">s_w2</text>
      </g>
      <text x="430" y="148" text-anchor="middle" class="f-s">逐块还原浮点 → 逐行重算 [N, 1]</text>
      <text x="430" y="165" text-anchor="middle" class="f-s">落盘 INT4 / INT8 + weight_scale</text>
      <!-- Arrow 2 -> 3 -->
      <text x="579" y="84" text-anchor="middle" class="f-s">引擎加载</text>
      <path d="M556 96 H600" class="f-edge"/>
      <!-- Stage 3: Per-token Online GEMM -->
      <rect x="604" y="14" width="246" height="164" class="f-card"/>
      <text x="727" y="36" text-anchor="middle" class="f-h">③ 在线推理（Per-token + GEMM）</text>
      <text x="727" y="53" text-anchor="middle" class="f-s">SGLang / vLLM 实时执行</text>
      <rect x="620" y="64" width="214" height="28" rx="5" fill="var(--int8-bg,#ccfbf1)" stroke="var(--border,#e5e7eb)"/>
      <text x="727" y="82" text-anchor="middle" class="f-m" fill="var(--int8-fg,#0f766e)">激活现场求 Per-token scale (s_x)</text>
      <path d="M727 92 V104" class="f-edge"/>
      <rect x="620" y="106" width="214" height="30" rx="5" fill="var(--bg,#fff)" stroke="var(--border-strong,#d1d5db)"/>
      <text x="727" y="125" text-anchor="middle" class="f-m" fill="var(--text-1,#18181b)">纯整数累加 → 后处理 × s_x·s_w</text>
      <text x="727" y="156" text-anchor="middle" class="f-s">scale 不随累加维 K 变化</text>
      <text x="727" y="171" text-anchor="middle" class="f-s">直接命中 DCU 高速融合算子</text>
      <!-- Bottom takeaway -->
      <line x1="10" y1="191" x2="850" y2="191" stroke="var(--border,#e5e7eb)"/>
      <text x="10" y="209" class="f-s">分工速记：Per-block 多见于官方源 FP8 · Per-channel 是离线转换落盘主力 · Per-token 在在线推理时按 token 动态计算</text>
    </svg>
  </div>
</div>

1. **环节一：官方源权重发布阶段（常见 `Per-block`）**  
   DeepSeek-V3/V4.1、GLM-5.3-Flash 等模型在原厂导出 FP8 checkpoint 时，会按二维 `128×128` 或 `32×32` 切块做 **`Per-block`** 量化，写盘成 FP8 权重和二维 `weight_scale_inv`。这样切块能把局部大值隔离开，原厂静态精度很高。
2. **环节二：离线量化 / 转换阶段（`one-click-quant` 脚本执行，生成 `Per-channel`）**  
   当你准备部署到海光 DCU/HCU 上跑 `W8A8 INT8` 或 `W4A8 INT4` 时，转换脚本根据源格式走两条路：
   - **源权重是 BF16**：直接对 `W[N, K]` 每一行统计最大绝对值，算出 `Per-channel` 的 `weight_scale [N, 1]`，量化并打包写盘。
   - **源权重已经是 `Per-block FP8`**：不能直接保留块 scale，而是由模板（如 [`w8a8_block_cast_channel.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py)）先逐块乘回各自的 `weight_scale_inv` 还原近似浮点行，再对整行重新算 **`Per-channel`** scale 并量化成 INT8/INT4 写盘。
   - **手算一个 4 元素转换例子**：某行前两个 FP8 码值 `[1, -2]` 所在块 scale 为 `0.5`，后两个 `[1, -2]` 所在块 scale 为 `2` → 先还原浮点行 `[0.5, -1, 2, -4]` → 再按整行最大绝对值 `4` 重算逐通道对称 INT8，得 `s = 4/127`、新码值 `q = [16, -32, 64, -127]`。（源块已损失的精度在这步找不回来，因此手头同时有 BF16 和 FP8 源权重时，优先从 BF16 量化。）
3. **环节三：在线推理 GEMM 阶段（为什么海光主力选 `Per-channel` + `Per-token`？）**  
   在线推理执行 `Y = X Wᵀ` 时，激活在进入矩阵乘之前按每个 token 现场算一个 **`Per-token`** scale `s_x`（这就是动态激活量化发生的位置），权重从显存读入离线算好的 **`Per-channel`** scale `s_w`。看单个输出元素的点积公式：

<div class="formula-card">
  <div class="formula-body">
    $$\sum_{k=1}^{K} \bigl(s_x \cdot q_{x,k}\bigr)\bigl(s_w \cdot q_{w,k}\bigr) \;=\; s_x s_w \sum_{k=1}^{K} q_{x,k} q_{w,k}$$
  </div>
  <div class="formula-foot">
    <span><strong>为什么 <code>Per-channel</code> 对推理算子最友好？</strong> 因为 <code>s_x</code> 和 <code>s_w</code> 都不随累加维 <code>k</code> 变化，可以完整提到求和号外面——矩阵乘核心一路做纯整数累加，只在最后输出阶段（epilogue）统一乘一次 <code>s_x · s_w</code>。而 <code>Per-block</code> 的 <code>s_w</code> 沿 <code>k</code> 维每隔 128 个元素就变一次，无法直接提取，必须在内层循环分块缩放或提前反量化。</span>
  </div>
</div>

**常见 W/A 精度组合与静态/动态概念：**

- **静态（Static）**指 scale 提前算好固定存盘（权重量化都是静态的；激活也可以用样本提前估算固定 scale）。
- **动态（Dynamic）**指推理时按当前实际输入的激活向量现场求 scale（如逐 token 动态 INT8）。动态比静态精度更稳，代价是增加一点在线求 max 与转换耗时。

| 方案 | 权重 `W` | 运行时激活 `A` | 一句话定位 |
| --- | --- | --- | --- |
| <span class="badge badge-int4">INT4 W4A16</span> | 离线 INT4 权重 + scale | 保持 `BF16` / `FP16` | **只压权重**：省显存、加速 Decode 读权重；Prefill 仍按浮点算。 |
| <span class="badge badge-int4">INT4 W4A8</span> | 离线逐通道 INT4 + scale | 动态逐 token `INT8` | **本仓大 MoE 主力**：既有 4-bit 显存压缩，又能吃 INT8 矩阵算力。 |
| <span class="badge badge-int8">INT8 W8A8</span> | 离线逐通道 INT8 + scale | 动态或静态 `INT8` | **稳妥高精度低比特**：适合共享专家、Dense MLP、敏感 Attention 与通用模型。 |
| <span class="badge badge-fp8">FP8 W8A8</span> | 离线 FP8 E4M3 + scale | 动态或分块 `FP8` | 保留浮点动态范围，对离群值更宽容；需确认卡型原生支持 FP8 算子。 |
| <span class="badge badge-fp4">MXFP4 W4A4</span> | 4-bit E2M1 + E8M0 scale | MXFP4 激活 | 前沿低比特路径（如 MiniMax H3 扩散模型示例）。 |

> **如何读懂一句完整的量化描述？** 以“**逐输出通道、对称、RTN、INT4 W4A8**”为例，它其实只是把四个独立维度拼在一起：scale 粒度（逐输出通道）+ 零点规则（对称 `z=0`）+ 选值算法（直接取整 RTN）+ 权重与激活位宽（权重 INT4、激活 INT8）。

---

### 1.5 为什么会掉点？离群值、PTQ/QAT 与主流算法

按介入阶段分，量化有两条路线：**QAT（量化感知训练）**在模型训练阶段就模拟量化误差，精度上限高但训练成本极贵；**PTQ（训练后量化）**直接拿训练好的模型离线压缩，几分钟到几小时就能完成，是 `one-click-quant` 的核心路线。部分 PTQ 方法会拿几百条代表性文本跑一遍前向来观察激活分布，这批文本叫做**校准集（Calibration Dataset）**。

#### 为什么大模型量化常常“一压就掉点”？

研究者发现，大模型激活值里存在一种奇特的**激活离群值（Activation Outliers）**现象：在几千个隐藏维度里，绝大多数通道的数值都在 `[-1, 1]` 之间，但有极少数固定通道的数值高达 `50～100`。如果直接对整条向量做低比特量化，这几个极端通道会把步长 `scale` 撑大几十倍，导致其余 99% 的正常数值全被压成 `0` 或相邻的极少数码值，输出精度大幅下降。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>直观图解：激活离群值如何破坏量化，以及 SmoothQuant 如何把极值分摊到权重</strong>
    <span>左：激活有极高尖峰、权重平滑 → 右：等价缩放后两边都变得平缓易量化</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 186" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="离群值与 SmoothQuant 平滑迁移直觉示意图">
      <!-- Left: Before SmoothQuant -->
      <rect x="10" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="26" y="32" class="tl">变换前：激活存在极端尖峰通道（极难量化）</text>
      <!-- Activation bars -->
      <text x="26" y="72" class="ts">激活 X</text>
      <g transform="translate(80,58)">
        <line x1="0" y1="42" x2="285" y2="42" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="38"  y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="66"  y="34" width="16" height="8"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="94"  y="4"  width="16" height="38" rx="2" fill="var(--danger-bg,#fef2f2)" stroke="var(--danger-bd,#dc2626)"/>
        <text x="116" y="14" font-size="10.5" fill="var(--danger-fg,#991b1b)">离群 ×50</text>
        <rect x="122" y="31" width="16" height="11" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="150" y="33" width="16" height="9"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="178" y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="206" y="34" width="16" height="8"  rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="234" y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
      </g>
      <!-- Weight bars -->
      <text x="26" y="144" class="ts">权重 W</text>
      <g transform="translate(80,120)">
        <line x1="0" y1="36" x2="285" y2="36" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="94"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
      </g>
      <!-- Arrow -->
      <text x="430" y="84" text-anchor="middle" class="ts">按通道缩放</text>
      <text x="430" y="104" text-anchor="middle" font-size="18" fill="var(--accent,#0d9488)">→</text>
      <text x="430" y="122" text-anchor="middle" class="ts">(X/s)(Ws)ᵀ</text>
      <!-- Right: After SmoothQuant -->
      <rect x="470" y="10" width="380" height="166" rx="7" fill="var(--bg-soft,#f6f6f7)" stroke="var(--border,#e5e7eb)"/>
      <text x="486" y="32" class="tl">平滑后：激活尖峰削低、权重略抬高（两边皆好量化）</text>
      <text x="486" y="72" class="ts">激活 X/s</text>
      <g transform="translate(546,58)">
        <line x1="0" y1="42" x2="285" y2="42" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="38"  y="28" width="16" height="14" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="66"  y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="94"  y="20" width="16" height="22" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="122" y="29" width="16" height="13" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="150" y="31" width="16" height="11" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="178" y="28" width="16" height="14" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="206" y="32" width="16" height="10" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
        <rect x="234" y="30" width="16" height="12" rx="2" fill="var(--int8-bg,#ccfbf1)" stroke="var(--accent,#0d9488)"/>
      </g>
      <text x="486" y="144" class="ts">权重 W·s</text>
      <g transform="translate(546,120)">
        <line x1="0" y1="36" x2="285" y2="36" stroke="var(--border-strong,#d1d5db)"/>
        <rect x="10"  y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="38"  y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="66"  y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="94"  y="12" width="16" height="24" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="122" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="150" y="25" width="16" height="11" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="178" y="22" width="16" height="14" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="206" y="24" width="16" height="12" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
        <rect x="234" y="23" width="16" height="13" rx="2" fill="var(--int4-bg,#fef3c7)" stroke="var(--warn-bd,#d97706)"/>
      </g>
    </svg>
  </div>
</div>

按 `W[N, K]`、`Y = X Wᵀ` 的线性层约定，等价缩放与正交旋转公式如下：

<div class="formula-card">
  <div class="formula-body">
    $$\text{通道等价缩放（SmoothQuant / AWQ）：}\quad Y = X W^{\top} = \bigl(X \cdot \mathrm{diag}(s)^{-1}\bigr)\bigl(W \cdot \mathrm{diag}(s)\bigr)^{\top}$$
    $$\text{SmoothQuant 迁移系数：}\quad s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_{:,j}|)^{1-\alpha}}$$
    $$\text{QuaRot 正交旋转：}\quad Y = X W^{\top} = (X H)(W H)^{\top}, \quad H^{\top} H = I$$
  </div>
  <div class="formula-foot">
    <span><strong>区分 SmoothQuant 与 AWQ：</strong>二者都采用相同的通道等价缩放，但 SmoothQuant 按两侧极值比值算 \(s_j\) 均衡激活与权重；AWQ / Flex AWQ-SSZ 则按激活幅值统计或网格搜索输出误差来定 \(s_j\)，重点保护显著权重通道。</span>
    <span><strong>离线吸收边界：</strong>作用在可折叠子图上（如本仓 <code>preprocess/</code> 的 <code>Norm → Linear</code>、<code>Up → Down</code> 及折叠 RMSNorm 后的残差流旋转）时，可直接吸收进离线浮点权重，推理零额外计算；完整 QuaRot 论文中的部分层内旋转则需在线 Hadamard 算子。</span>
  </div>
</div>

主流 PTQ 算法各有侧重，它们导出的是相同位宽，区别在于如何确定步长、裁剪范围或误差补偿策略：

| 算法 | 核心直觉 | 是否需校准集 | 仓库入口与适用时机 |
| --- | --- | --- | --- |
| **RTN / MSE 裁剪** | 确定步长后直接就近取整（或搜最优裁剪比例压低均方误差）。 | 否 | `model_free_ptq`、`slimquant_ptq` 与多数 `examples/` 脚本。**首选基线**，最快且省显存。 |
| **GPTQ** | 逐列量化权重，每量化完一列后，利用校准集算出的二阶曲率（<code>H<sup>−1</sup></code>）把该列误差实时补偿给后面还没量化的列。 | 是 | `llmc_oneshot.py --alg gptq`、`utils/MoE-Quant/`。当 RTN 掉点超标时优先升级。[论文](https://arxiv.org/abs/2210.17323) |
| **AWQ / Flex AWQ-SSZ** | 用激活统计挑出影响输出最显著的通道，按搜索得到的系数放大其权重再量化，把反向缩放折叠进前驱层以保护关键通道。 | 是（或代理统计） | `llmc_oneshot.py --alg awq`、`preprocess/` 中的 `flex_awq_ssz`。[论文](https://arxiv.org/abs/2306.00978) |
| **SmoothQuant / Flex Smooth** | 按迁移系数 `α` 把高幅值激活通道缩小、对应权重放大，把激活离群峰平摊给权重。 | 是（或采集 `acts.pt`） | `preprocess/` 中的 `flex_smooth_quant`、MiniMax DSpark、Kimi-K3 混合版。[论文](https://arxiv.org/abs/2211.10438) |
| **QuaRot** | 乘以正交 Hadamard 旋转矩阵 `H`，把集中在单个通道里的极端幅值均匀分散到全部通道，压低单通道极值。 | 否 | `main.py --alg preprocess --transforms quarot,...`（输出仍为浮点目录）。[论文](https://arxiv.org/abs/2404.00456) |

#### 为什么现实工程几乎全是“混合精度”而不是一刀切？

如果把一个大 MoE 模型拆开看，各层的体积占比和对误差的敏感度差异极大：

- **MoE 路由专家（占比 90%+）**：体量最大、每次前向只激活少数几个专家，压成 **INT4** 省显存和访存的收益最大，是低比特首选目标；
- **共享专家、Dense MLP 与大部分 Attention 投影（占比不足 10%）**：每个 token 都会经过，压成 **INT8 / FP8** 既有计算加速又能稳住精度；
- **高敏感关键小权重（占比不足 1%～3%）**：如 **MoE 路由器（Router）**（算错 logits 选错专家整层跑偏）、**词嵌入 Embedding / 输出头 LM Head**（直接决定词表输入输出映射）、**各类归一化 Norm**、以及特定注意力投影（如 `kv_b_proj`），保留 **BF16** 几乎不费显存却能有效避免整网精度大幅退化。

---

### 1.6 总结：拿到一个模型怎么走完全流程？一般选哪种量化方式？

把前面 5 节的“零件”拼成一套可直接上手的行动路线：拿到一个新模型目录后，不要急着套算法，按**“先查源权重 → 分情况直转或先反量化 → 定量化方案与算法 → 打包验收”**四步推进。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>总体决策流程图：拿到模型目录后，从源格式判断到量化落盘</strong>
    <span>先判断源权重是否已量化及是否兼容，再决定直转、先反量化重算，还是直接部署</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 278" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="拿到模型后的总体量化决策流程图">
      <defs>
        <marker id="arw5" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <!-- Col 1: Start -->
      <rect x="10" y="94" width="142" height="68" class="d-box"/>
      <text x="81" y="118" text-anchor="middle" class="d-h">拿到模型目录</text>
      <text x="81" y="136" text-anchor="middle" class="d-s">查 config.json 与</text>
      <text x="81" y="151" text-anchor="middle" class="d-s">safetensors dtype</text>
      <!-- Split spine -->
      <path d="M152 128 H172" class="d-line"/>
      <path d="M172 46 V210" class="d-line"/>
      <path d="M172 46 H190" class="d-edge"/>
      <path d="M172 128 H190" class="d-edge"/>
      <path d="M172 210 H190" class="d-edge"/>
      <!-- Col 2: Three source cases -->
      <rect x="194" y="14" width="238" height="64" class="d-a"/>
      <text x="313" y="36" text-anchor="middle" class="d-m" fill="var(--int8-fg,#0f766e)">① 未量化（BF16 / FP16）</text>
      <text x="313" y="53" text-anchor="middle" class="d-s">原始高精度浮点，无叠加误差</text>
      <text x="313" y="68" text-anchor="middle" class="d-s">直接进入目标量化</text>
      <rect x="194" y="96" width="238" height="64" class="d-b"/>
      <text x="313" y="118" text-anchor="middle" class="d-m" fill="var(--fp8-fg,#1d4ed8)">② 已量化，但格式 / 粒度不匹配</text>
      <text x="313" y="135" text-anchor="middle" class="d-s">如 Block FP8 / MXFP4 / NVFP4</text>
      <text x="313" y="150" text-anchor="middle" class="d-s">先反量化还原浮点，再重量化</text>
      <rect x="194" y="178" width="238" height="64" class="d-soft"/>
      <text x="313" y="200" text-anchor="middle" class="d-h">③ 已量化，且与引擎完全兼容</text>
      <text x="313" y="217" text-anchor="middle" class="d-s">格式 / scale / 打包契约全对齐</text>
      <text x="313" y="232" text-anchor="middle" class="d-s">无需重算（仅容器不同可重打包）</text>
      <!-- Merge cases 1 & 2 into Col 3 -->
      <path d="M432 46 H452 V128 H432" class="d-line"/>
      <path d="M452 87 H470" class="d-edge"/>
      <!-- Col 3: Target quantize & pack -->
      <rect x="474" y="20" width="188" height="134" class="d-w"/>
      <text x="568" y="42" text-anchor="middle" class="d-m" fill="var(--int4-fg,#92400e)">目标量化与打包落盘</text>
      <text x="568" y="64" text-anchor="middle" class="d-s">1. 选位宽与混合精度分层</text>
      <text x="568" y="81" text-anchor="middle" class="d-s">大 MoE→W4A8 · 常规→W8A8</text>
      <text x="568" y="102" text-anchor="middle" class="d-s">2. 先跑免校准 RTN / MSE</text>
      <text x="568" y="119" text-anchor="middle" class="d-s">掉点再上预处理 / GPTQ</text>
      <text x="568" y="140" text-anchor="middle" class="d-s">3. 按契约 A / B 打包写盘</text>
      <!-- Arrows to Col 4 -->
      <path d="M662 87 H690" class="d-edge"/>
      <path d="M432 210 H690" class="d-edge"/>
      <!-- Col 4: Deploy & verify -->
      <rect x="694" y="46" width="156" height="184" class="d-box"/>
      <text x="772" y="72" text-anchor="middle" class="d-h">引擎部署与验收</text>
      <line x1="712" y1="84" x2="832" y2="84" stroke="var(--border-subtle,#eff0f3)"/>
      <text x="772" y="106" text-anchor="middle" class="d-s">核对 config 与 dtype</text>
      <text x="772" y="127" text-anchor="middle" class="d-s">确认命中低比特算子</text>
      <text x="772" y="148" text-anchor="middle" class="d-s">评测质量（PPL/任务）</text>
      <text x="772" y="169" text-anchor="middle" class="d-s">实测 TTFT / TPOT</text>
      <text x="772" y="206" text-anchor="middle" class="d-m" fill="var(--accent,#0d9488)">实操见第 2–5 章 →</text>
      <!-- Bottom takeaway -->
      <line x1="10" y1="252" x2="850" y2="252" stroke="var(--border,#e5e7eb)"/>
      <text x="10" y="269" class="d-s">核心原则：同时有官方 BF16 原版和已量化版时，优先从 BF16 起步；仅拿到低比特源权重时，先按源规则准确反量化再重算</text>
    </svg>
  </div>
</div>

#### 第一步：按源 checkpoint 状态分流（什么时候要“先反量化再量化”？）

同一个开源模型经常同时放出 BF16、分块 FP8、MXFP4、NVFP4 等多份权重，先按实际文件状态选路径：

| 源 checkpoint 状态 | 怎么处理 | 工程注意点 |
| --- | --- | --- |
| **未量化（BF16 / FP16 浮点）** | 直接按目标格式量化并打包导出。 | 最干净的起点，不会引入上一轮源量化的残留误差。 |
| **已量化，且与目标引擎完全兼容** | 直接加载验证，不需要重新量化。 | 仅容器布局不同且码值/scale 语义不变时，可只做重排或重打包。 |
| **已量化，但格式或粒度不匹配** | **先按源规则反量化还原近似浮点，再按目标规则重量化**（如 `Per-block FP8 → Per-channel INT8/INT4`，或 `MXFP4/NVFP4 → INT4`）。 | 反量化必须核对块尺寸、scale 乘除方向及 E8M0 不重复减 2；源格式已丢掉的信息无法找回。 |
| **同时拿得到高精度浮点版与已量化版** | **优先用高精度浮点版**作为输入，并拿它做精度基线对照。 | 避免在已量化权重上做“二次量化”导致误差叠加。 |

> **“先反量化再量化”在代码里有两种落法**：一种是**流式临时反量化**（逐分片在内存/显存中解码成 FP32、立刻重算目标 INT8/INT4 并写盘，省磁盘空间，仓库多数 `examples/` 脚本和 `w8a8_block_cast_channel.py` 采用这种方式）；另一种是**先完整导出 BF16 中间目录**（如 `--scheme FP8_TO_BF16`），多占一份浮点硬盘空间，但方便反复试多种量化方案，或先接入 `preprocess/` 做 QuaRot / SmoothQuant 浮点预处理。

#### 第二步：一般我们用哪种量化方式？（海光场景默认选型）

实际落地时，通常按**模型体量**和**精度要求**套下面这套默认优先级：

| 典型场景 | 一般首选的量化方式 | 为什么这么选 |
| --- | --- | --- |
| **超大 MoE 模型**（百 B ～ 671B+，如 DeepSeek / GLM / Kimi / MiniMax / Qwen MoE） | **混合精度 `INT4 W4A8 + INT8 W8A8`**（路由专家逐通道对称 INT4 + 共享专家/Dense/常规 Attention 逐通道 INT8 + Router/Embedding/LM Head/Norm 留 BF16） | 路由专家占 90%+ 体积，压成 INT4 能大幅降卡并加速低并发 Decode；动态逐 token INT8 激活又能吃到 INT8 矩阵算力，关键小权重留 BF16 保住精度。 |
| **中小模型 / Dense 稠密模型 / 高精度敏感业务** | **逐通道 `INT8 W8A8`**（若目标卡型原生支持高效 FP8 算子，可同步对照 `FP8 W8A8`） | 8-bit 相对 BF16 精度损失极小、纯权重体积直接减半，且能命中 8-bit 矩阵乘算子，性价比最稳。 |
| **显存紧张，但想避免激活量化误差（或暂无 W4A8 算子）** | **`INT4 W4A16`**（权重 INT4、激活保持 BF16/FP16） | 只压权重不压激活，精度风险低于 W4A8；主要省显存和加速低并发 Decode，Prefill 仍按浮点算。 |

选好目标位宽后，**算法上统一遵循“先简后繁”**：
1. **先跑免校准基线**：优先用免校准的 **RTN**（如 `model_free_ptq` / `slimquant_ptq`）或 **MSE 裁剪搜索**，速度快、不吃校准显存，很多 8-bit 和大 MoE 场景直接就能达标；
2. **掉点先查敏感层**：精度略差时先跑敏感度分析（`--analysis`），把最敏感的少数层加入 `ignore` 保留高精度（注意别拆散融合算子）；
3. **仍不达标再升级算法**：按需在前面加 **`preprocess/` 等价变换**（`QuaRot` / `Flex Smooth` / `Flex AWQ-SSZ`），或改用带校准集的 **`GPTQ`**（`llmc_oneshot.py` / `utils/MoE-Quant/`）。

> 打包契约（`compressed-tensors` int32 vs `SlimQuant` int8 `/16`）与目标引擎版本强绑定，具体命令行与核验步骤见 [第 4 章：新模型的量化接入](#new-model)。

理解了这一整套原理与选型流程后，下面正式进入海光 `one-click-quant` 工具链，看看这些原理在真实大模型的源码里是如何一步步落地的。

---

<span class="section-anchor" id="repository"></span>

## 2. 仓库结构与执行路径

海光 [`HYGON-AI/one-click-quant`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49)（本文固定基线 `main@9171d1f`）把上述量化算法、主流大模型选层规则和权重打包封装成了统一工具箱。

**新手上手心智地图：** 拿到一个模型时，常规架构优先走根入口 `main.py`（自动查模板或调用 `slimquant_ptq` / `llmc_oneshot`）；涉及原生低比特解码、混合精度或草稿模型的超大型 MoE 则直接查阅 `examples/` 对应模型目录；若量化后精度不达标，先跑 `--analysis` 定位敏感层，再引入 `preprocess/` 预处理或 `utils/MoE-Quant/` GPTQ 校准。

### 2.1 模块职责

| 路径 | 核心职责 | 什么时候看它 |
| --- | --- | --- |
| [`main.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/main.py) | 总入口：解析命令行、读 `config.json` 识别架构与签名、决定走评测 / 分析 / 预处理 / 模板还是通用量化。 | 核对命令参数与实际执行分支。 |
| [`templates/quant_templates.yaml`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml) | 路由查表文件：按 `architectures[0]` + `(hidden_size, num_hidden_layers)` + `scheme` 匹配脚本或默认 `ignore`。 | 查看哪些模型已内置自动规则，或注册新模板。 |
| [`llmc_oneshot.py`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/llmc_oneshot.py) | 基于 LLM Compressor 的通用量化路径，支持 PTQ / GPTQ / AWQ 与校准集加载。 | Transformers 原生可加载模型的常规量化。 |
| [`templates/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates) | 免加载流式脚本：`model_free_ptq`、`slimquant_ptq`、`fp8_to_bf16`、`w8a8_block_cast_channel` 等。 | 不依赖 Transformers、直接操作 safetensors 文件流式转换。 |
| [`examples/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples) | 七大模型族专用转换脚本：包含精细选层、三维专家拆分、原生 FP4/FP8 解码、打包与 MSE 校验。 | 大型 MoE 混合精度（W4A8+W8A8）与模型专用布局转换。 |
| [`preprocess/`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/preprocess.md) | 独立预处理框架（adapter + YAML），执行 QuaRot / Flex Smooth / Flex AWQ-SSZ，写出仍是浮点的 HF 目录。 | 先消除离群值并验证浮点等价性，再接下游任意量化。 |
| [`utils/MoE-Quant/`](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/utils/MoE-Quant) | 面向大 MoE 的单机校准 GPTQ 工具，量化与打包分步执行（支持 W4A16 / W4A8）。 | RTN 精度低于预期时引入校准 GPTQ。 |
| [`docs/precision-tuning.md`](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/docs/precision-tuning.md) | 离群通道 `outlier`、静态 `mse`、动态 `activation_sensi` 与 `fisher` 敏感度分析。 | 掉点后定量找出最敏感的几层加入 `ignore`。 |

### 2.2 `main.py` 执行路由流程图

`main.py` 按严格顺序路由分支。特别注意：若同一 `scheme` 命中了专用模板，即使你传了 `--alg gptq` 也可能依然走模板脚本，因此务必看运行日志里的 `matched template:` 或 `running generic quant via llmc_oneshot` 确认实际路径。

<div class="visual-card">
  <div class="visual-card-head">
    <strong>main.py 执行路由决策流</strong>
    <span>源码依据：main.py L291–340 &amp; templates/quant_templates.yaml</span>
  </div>
  <div class="visual-card-body">
    <svg viewBox="0 0 860 320" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="main.py 执行路由流程图">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a"/>
        </marker>
      </defs>
      <rect x="12" y="16" width="136" height="44" class="bx-hi"/>
      <text x="80" y="35" text-anchor="middle" class="t1">python main.py</text>
      <text x="80" y="50" text-anchor="middle" class="t2">解析 CLI 参数</text>
      <path d="M148 38 H184" class="ln"/>
      <rect x="188" y="12" width="166" height="52" class="bx"/>
      <text x="271" y="33" text-anchor="middle" class="t1">1. 优先工具分支</text>
      <text x="271" y="50" text-anchor="middle" class="t2">--lm-eval / --analysis</text>
      <path d="M354 38 H390" class="ln"/>
      <rect x="394" y="12" width="172" height="52" class="bx"/>
      <text x="480" y="33" text-anchor="middle" class="t1">2. 独立浮点预处理</text>
      <text x="480" y="50" text-anchor="middle" class="t2">--alg preprocess</text>
      <path d="M566 38 H604" class="ln"/>
      <rect x="608" y="12" width="238" height="52" class="bx-hi"/>
      <text x="727" y="33" text-anchor="middle" class="t1">3. 读 config.json 提取签名</text>
      <text x="727" y="50" text-anchor="middle" class="t2">(arch[0], hidden, layers)</text>
      <path d="M271 64 V92" class="ln"/>
      <rect x="194" y="96" width="154" height="32" class="bx-soft"/>
      <text x="271" y="116" text-anchor="middle" class="t2">run_lm_eval / analysis</text>
      <path d="M480 64 V92" class="ln"/>
      <rect x="394" y="96" width="172" height="32" class="bx-soft"/>
      <text x="480" y="116" text-anchor="middle" class="t2">templates/preprocess_ptq</text>
      <path d="M727 64 V144" class="ln"/>
      <text x="736" y="106" class="t2">--from-preprocessed</text>
      <text x="736" y="121" class="t2">先校验为纯浮点目录</text>
      <rect x="562" y="148" width="284" height="50" class="bx"/>
      <text x="704" y="168" text-anchor="middle" class="t1">4. 查询 quant_templates.yaml</text>
      <text x="704" y="185" text-anchor="middle" class="t2">精确签名 → (-1,-1) → "*" 通配</text>
      <path d="M562 173 H444 V238" class="ln"/>
      <path d="M704 198 V238" class="ln"/>
      <path d="M800 198 V218 H150 V238" class="ln"/>
      <rect x="12" y="242" width="272" height="64" class="bx-hi"/>
      <text x="148" y="263" text-anchor="middle" class="t1">A. 显式流式算法</text>
      <text x="148" y="280" text-anchor="middle" class="t2">--alg model_free_ptq / slimquant_ptq</text>
      <text x="148" y="295" text-anchor="middle" class="t2">跳过 YAML extra_kwargs 注入</text>
      <rect x="304" y="242" width="272" height="64" class="bx"/>
      <text x="440" y="263" text-anchor="middle" class="t1">B. 命中专用模板</text>
      <text x="440" y="280" text-anchor="middle" class="t2">日志：matched template: ...</text>
      <text x="440" y="295" text-anchor="middle" class="t2">DeepSeek / Qwen3.5 / Kimi / FP8→BF16</text>
      <rect x="596" y="242" width="250" height="64" class="bx-soft"/>
      <text x="721" y="263" text-anchor="middle" class="t1">C. 通用 llmc_oneshot</text>
      <text x="721" y="280" text-anchor="middle" class="t2">日志：running generic quant</text>
      <text x="721" y="295" text-anchor="middle" class="t2">继承 YAML ignore（若未显式覆盖）</text>
    </svg>
  </div>
</div>

<div class="callout warn">
  <div class="callout-title">新手易踩坑 · 两条路径中 <code>--ignore</code> 的行为完全相反</div>
  <ul>
    <li><strong><code>llmc_oneshot</code> / 通用路径：</strong>命令行传 <code>--ignore</code> 会<strong>完全覆盖</strong>默认和 YAML 排除规则（CLI &gt; YAML &gt; 内置默认）。如果只写 <code>--ignore "re:.*o_proj.*"</code> 忘了带上 <code>lm_head</code> 和 <code>mlp.gate</code>，输出头与路由器会被意外量化！</li>
    <li><strong><code>slimquant_ptq</code> 路径：</strong>命令行 <code>--ignore</code> 是<strong>追加（APPEND）</strong>到该架构自动匹配的默认排除清单之上。</li>
  </ul>
</div>

### 2.3 常用 CLI 命令速查与 OOM 避坑参数

```bash
# 1. 最简单上手：直接用内置模板转换（自动匹配 quant_templates.yaml）
python3 main.py --model /models/DeepSeek-R1 --scheme DeepseekV3_FP8_TO_INT8
python3 main.py --model /models/Qwen3-1.7B-FP8 --scheme FP8_TO_BF16

# 2. 免校准、免 Transformers 加载的 SlimQuant W4A8（MoE 专家 INT4 + 非 MoE INT8）
python3 main.py --model /models/DeepSeek-V3.2-bf16 \
  --alg slimquant_ptq --scheme W4A8 \
  --save-dir ./output-w4a8 \
  --ignore "re:.*self_attn.o_proj.*,re:.*self_attn.q_proj.*"

# 3. 两段式解耦预处理（先消除离群值落盘浮点目录，再做下游量化）
python3 main.py --alg preprocess \
  --model /path/Kimi-K3 --save-dir /path/Kimi-K3-preprocessed \
  --recipe preprocess/recipes/kimi_k3.yaml \
  --transforms quarot,flex_awq_ssz,flex_smooth_quant --preprocess-gpus 8

python3 main.py --alg slimquant_ptq \
  --model /path/Kimi-K3-preprocessed --scheme W4A8 \
  --save-dir /path/Kimi-K3-W4A8 --from-preprocessed

# 4. 量化掉点排查：扫描离群通道或动态激活敏感层，定位 Top-10 敏感模块
python3 main.py --model /models/Qwen3-4B --analysis outlier --analysis-top 10
python3 main.py --model /models/Qwen3-4B --save-dir /models/Qwen3-4B-W8A8 \
  --analysis activation_sensi --num-calibration-samples 128 --max-seq-length 512

# 5. 大模型带校准跑 GPTQ 显存不足（OOM）时的减负组合参数
python3 main.py --model /models/BigModel --scheme W8A8 --alg gptq \
  --pipeline sequential --sequential-targets Linear \
  --offload-hessians --device-map auto_offload --patch-for-llmc
```

> 大于 100B 模型用 `torchrun --nproc_per_node=N main.py` 加速时，上游建议 `N` 取 `2` 或 `4`；设为 `8` 可能触发 `shmem-rss`、`vm.max_map_count`、CPU RAM OOM 或多卡 hang 死。

### 2.4 导出到部署的六维核对

“脚本跑完写出文件”只是第一步，推理引擎（如 SGLang / vLLM）能不能正确读取、有没有跑进高效算子，取决于下面六个维度全部对齐：

| 核对维度 | 确认要点 | 不对齐的典型后果 |
| --- | --- | --- |
| **源权重真实格式** | 以 safetensors header 真实 dtype 与 scale 键名为准，区分 BF16、FP8 block、MXFP4、NVFP4。 | 把 `uint8` MXFP4 当普通整数或漏乘 global scale。 |
| **目标权重与激活** | 明确位宽与类型（`INT4 W4A8`、`INT4 W4A16`、`INT8 W8A8`、`FP8 W8A8`）。 | 混淆动态 INT8 与 FP8 激活路径，分发错误算子。 |
| **Scale 粒度与算法** | Per-channel / Per-group / Per-block；登记 RTN、MSE 搜索、GPTQ 或预处理。 | scale 形状（如 `[N,1]` vs `[N,K/g]`）不符导致启动报错。 |
| **分模块量化范围** | 分别写清 routed experts、shared experts、Dense MLP、Attention、Indexer、草稿与视觉分支。 | 融合投影两半精度不同，加载器崩溃。 |
| **落盘 Schema 与打包** | 区分 `compressed-tensors`（int32 8-in-1）与 `SlimQuant`（int8 2-in-1 + `/16` scale）。 | 契约混用导致解包错位或数值缩放差 16 倍。 |
| **引擎实际运行路径** | 核对精确镜像版本上的 loader、部署 kernel、TP/EP 本地 shape、融合开关与草稿接受率。 | 静默退回 eager 或通用反量化，量化后反而更慢。 |

---

<span class="section-anchor" id="model-quantization"></span>

## 3. 公开模型量化方案

开始读具体模型方案前，先用四句话扫清现代大模型里的常见架构词：

- **MoE（混合专家）**：把原本单一的大 FFN 拆成几十到几百个小专家（**路由专家 Routed Experts**），每个 token 经**路由器（Router）**只挑少数几个激活；此外通常还有 1～2 个所有 token 都会经过的**共享专家（Shared Experts）**，以及最前面几层常规的 **Dense MLP**。
- **新型注意力结构**：**MLA** 把 KV 压缩到低秩空间省显存；**DSA / CSA2** 通过 **Indexer** 筛选稀疏候选位置加速长上下文；**KDA / 线性注意力**与**滑窗注意力（SWA）**常与稀疏/全注意力交错排布以降低长文本开销。
- **投机解码草稿模型（MTP / DSpark / DFly）**：挂在主模型旁边的轻量级预测模块，先快速“草拟”接下来几个 token 再交由主模型一次并行验证，从而提速 Decode。草稿接受率（α）直接决定加速收益。
- **融合算子（Fused Kernel）**：推理引擎常把多个相邻矩阵合并成一个大矩阵一次算完（如 `q_a + kv_a` 融合为 `fused_qkv_a`），融合在一起的矩阵往往必须采用相同精度。

### 3.1 七大模型族横向速查矩阵

<div class="matrix-controls" id="model-matrix-controls">
  <div class="filter-pills" role="group" aria-label="按模型特性筛选">
    <button type="button" class="filter-pill is-active" data-filter="all">全部</button>
    <button type="button" class="filter-pill" data-filter="mla">MLA / DSA / CSA2</button>
    <button type="button" class="filter-pill" data-filter="linear">线性注意力</button>
    <button type="button" class="filter-pill" data-filter="swa">滑窗 SWA</button>
    <button type="button" class="filter-pill" data-filter="fp4">原生 FP4 源</button>
    <button type="button" class="filter-pill" data-filter="draft">含草稿模型</button>
    <button type="button" class="filter-pill" data-filter="dit">扩散 DiT</button>
  </div>
  <input id="model-matrix-search" class="matrix-search" type="search" placeholder="过滤模型名、精度或关键词…" aria-label="过滤模型矩阵">
</div>
<p class="matrix-count" id="model-matrix-count"></p>

<div class="table-scroll">
  <table id="model-matrix-table">
    <thead>
      <tr>
        <th>模型版本</th>
        <th>主干与专家</th>
        <th>注意力 / 特性</th>
        <th>源格式</th>
        <th>代表目标方案</th>
        <th>草稿与核心保留项</th>
        <th>入口</th>
      </tr>
    </thead>
    <tbody>
      <tr data-tags="mla draft">
        <td><strong>GLM-5.3</strong></td>
        <td>78L（3 Dense + 75 MoE）<br>256 选 8 + 1 共享</td>
        <td>MLA + DSA Indexer</td>
        <td><span class="badge badge-bf16">BF16</span> / <span class="badge badge-fp8">FP8</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span><br>另含 GPTQ W4A16</td>
        <td>MTP 1 层（默认 INT8，<code>--mtp-int4</code> 可降）；保留 <code>kv_b_proj</code>、Router</td>
        <td><a data-diagram-model href="./architecture/?model=GLM-5.3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla linear draft">
        <td><strong>GLM-5.3-Flash</strong></td>
        <td>45L（3 Dense + 42 MoE）<br>288 选 8 + 1 共享</td>
        <td>34 KDA + 11 DSA + 视觉</td>
        <td><span class="badge badge-fp8">FP8 128×128</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span></td>
        <td>MTP 1 层；保留 KDA 门控/conv1d/状态、<code>kv_b_proj</code>、视觉</td>
        <td><a data-diagram-model href="./architecture/?model=GLM-5.3-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm/quantize_glm5_3_flash_int4_channel.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla draft">
        <td><strong>DeepSeek-V3</strong></td>
        <td>61L（3 Dense + 58 MoE）<br>256 选 8 + 共享</td>
        <td>MLA</td>
        <td><span class="badge badge-fp8">FP8 block</span></td>
        <td><span class="badge badge-int8">INT8 channel</span> / <span class="badge badge-fp8">FP8</span></td>
        <td>独立 MTP；根模板转换 + 独立预处理 recipe</td>
        <td><a data-diagram-model href="./architecture/?model=DeepSeek-V3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/quant_templates.yaml" target="_blank" rel="noopener noreferrer">模板 ↗</a></td>
      </tr>
      <tr data-tags="mla fp4 draft">
        <td><strong>DeepSeek-V4.1-Flash</strong></td>
        <td>40L MoE<br>384 选 6 + 共享</td>
        <td>CSA2 + Engram</td>
        <td><span class="badge badge-fp4">MXFP4</span> + <span class="badge badge-fp8">FP8 32×32</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + 分级 <span class="badge badge-int8">INT8</span></td>
        <td>DSpark（默认 INT4）；<code>wo_a</code> 留 BF16，<code>engram.embed</code> 透传原 FP8</td>
        <td><a data-diagram-model href="./architecture/?model=DeepSeek-V4.1-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="mla draft">
        <td><strong>Hy4 / Hy4-Flash</strong></td>
        <td>Hy4: 1 Dense + 77 MoE<br>Flash: 1 Dense + 41 MoE</td>
        <td>门控 MLA/DSA（Flash 含 SWA + Engram）</td>
        <td><span class="badge badge-bf16">BF16 3D融合</span><br>Preview: MXFP8</td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + 开关 <span class="badge badge-int8">INT8</span></td>
        <td>DFly2 草稿；<code>linear_gate</code> INT8 会触发融合回退 eager</td>
        <td><a data-diagram-model href="./architecture/?model=Hy4">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="linear fp4">
        <td><strong>Kimi K2.5 / Kimi-K3</strong></td>
        <td>K2.5: 61L (384→8)<br>K3: 93L (896→16, 2 共享)</td>
        <td>K2.5: MLA<br>K3: KDA + Attn Residuals</td>
        <td><span class="badge badge-fp4">MXFP4</span> / W4</td>
        <td><span class="badge badge-int4">SlimQuant INT4</span> + 混合 <span class="badge badge-int8">INT8</span></td>
        <td>支持 QuaRot / Flex AWQ-SSZ / Flex Smooth 两段式预处理</td>
        <td><a data-diagram-model href="./architecture/?model=Kimi-K3">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="swa fp4 draft">
        <td><strong>MiMo-V2.6-Flash-RL</strong></td>
        <td>48L MoE<br>256 选 8 + 共享</td>
        <td>全局 + 滑窗 SWA 交错</td>
        <td><span class="badge badge-fp4">MXFP4</span> + <span class="badge badge-fp8">FP8</span> + <span class="badge badge-bf16">BF16</span></td>
        <td><span class="badge badge-int4">W4A8 INT4</span> + <span class="badge badge-int8">INT8</span>（含 GPTQ）</td>
        <td>源 TP 交错融合 QKV 须按原 TP 分片独立解码再拆分</td>
        <td><a data-diagram-model href="./architecture/?model=MiMo-V2.6-Flash-RL">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo/quantize_mimo_v26_flash_rl_int4_channel.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="fp4 draft">
        <td><strong>MiniMax-M2.5 / M3.1</strong></td>
        <td>M2.5: 62L (256→8)<br>M3.1: 60L (128→4 + 共享)</td>
        <td>MoE + DSpark 独立草稿</td>
        <td>M2.5: <span class="badge badge-fp8">FP8</span><br>M3.1: <span class="badge badge-fp4">NVFP4</span> + MXFP8</td>
        <td><span class="badge badge-int4">SlimQuant INT4</span> + <span class="badge badge-int8">INT8</span></td>
        <td>M3.1 含 FP64 MSE 搜索；DSpark 独立导出 FP8 / INT8 / Smooth</td>
        <td><a data-diagram-model href="./architecture/?model=MiniMax-M3%20%2F%203.1-Flash">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="dit">
        <td><strong>MiniMax H3 DiT</strong></td>
        <td>扩散 Transformer 主干</td>
        <td>DiT + AdaLN + 音频/时间</td>
        <td><span class="badge badge-bf16">diffusers 权重</span></td>
        <td>中段 FFN <span class="badge badge-fp4">MXFP4</span>，QKV/AdaLN 可选 <span class="badge badge-fp8">FP8</span></td>
        <td>首 2 块与末 3 块按位置保留；音频/时间/外部投影保留</td>
        <td><a data-diagram-model href="./architecture/?model=MiniMax%20H3%20DiT">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_h3_t2va_mxfp4.py" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
      <tr data-tags="linear mla draft">
        <td><strong>Qwen3.5 / Qwen3.8</strong></td>
        <td>3.5: 60L (512→10)<br>3.8: 48L (512→10)</td>
        <td>3.5: 45 Linear + 15 Full<br>3.8: 36 Linear + 12 Sparse + PLE</td>
        <td><span class="badge badge-bf16">BF16 3D融合</span> / NVFP4</td>
        <td>3.5: <span class="badge badge-int8">INT8</span><br>3.8: 4 阶段 <span class="badge badge-int4">W4A8</span> + <span class="badge badge-int8">INT8</span></td>
        <td>3.8 含 ~102GiB PLE ngram（Stage 3）与 MTP（Stage 4），逐段配 MSE 校验</td>
        <td><a data-diagram-model href="./architecture/?model=Qwen3.8-Flash-Next">图解</a> · <a href="https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen" target="_blank" rel="noopener noreferrer">源码 ↗</a></td>
      </tr>
    </tbody>
  </table>
</div>

<span class="section-anchor" id="architecture"></span>

### 3.2 模型架构图解

点击不同模型族与版本，选中任意模块可查看量化边界与加载约束；带青色圆点的版本支持切换真实 CLI 开关，直观观察哪些模块位宽随之改变。

<figure class="figure">
  <iframe id="model-diagram" title="模型架构与量化路径交互图" src="./architecture/?embed=1"></iframe>
  <figcaption>
    <span>覆盖 7 大模型族 20 个变体 · 支持真实 CLI 开关联动模拟</span>
    <a href="./architecture/">打开独立图解 ↗</a>
  </figcaption>
</figure>

### 3.3 七大模型族选层细节与工程约束

以下层数均指文本主干；离线脚本支持的布局、发布模型配置与推理引擎运行时布局需分别核对。

<div class="model-heading">
  <h4>GLM-5.3 与 GLM-5.3-Flash</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=GLM-5.3">在架构图中查看 →</a>
</div>

- **架构与选层**：GLM-5.3 为 78 层（前 3 层 Dense，后 75 层 MoE 256 选 8）+ 1 层 MTP，全层 MLA + DSA；W4A8 主干路由专家走 INT4，MTP 专家（默认 INT8，`--mtp-int4` 可降）、共享专家、Dense MLP、MLA 4 投影与 Indexer `wq_b/wk` 走 INT8，`kv_b_proj` 与 Router 保留。GLM-5.3-Flash 为 45 层混合注意力（34 层 KDA 线性 + 11 层 DSA 稀疏），288 选 8，从官方 `FP8 128×128` 转换，KDA 门控/conv1d/状态与视觉分支保留。
- **融合与映射约束**：`q_a_proj + kv_a_proj_with_mqa` 运行时融合为 `fused_qkv_a_proj_with_mqa`，必须同档；共享专家与路由专家精度不同，非自动关闭平台须加 `--disable-shared-experts-fusion`；CUDA 上 `indexer.wk` 融合冲突需设 `SGLANG_DISABLE_DSA_INDEXER_FUSION=1`（DCU 不融合）；MTP `layers.78` 运行时映射到 `model.decoder.*`，ignore 规则不可写死 `layers.N`。[GLM-5.3 配置](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [GLM 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/glm)

<div class="model-heading">
  <h4>DeepSeek-V3、DeepSeek-V4-Pro 与 DeepSeek-V4.1-Flash</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=DeepSeek-V4.1-Flash">在架构图中查看 →</a>
</div>

- **架构与选层**：DeepSeek-V3 为 61 层（3 Dense + 58 MoE，256 选 8）+ MTP，由根模板注册 `FP8 block → Channel INT8 / FP8`。DeepSeek-V4.1-Flash 为 40 层（384 选 6），含 CSA2（Full/Reindex/Reuse）、Engram 与 3 层 DSpark 草稿；源格式为 MXFP4 专家 + FP8 `32×32 (ue8m0)` 线性层。混合脚本提供 P1 默认（专家 INT4 + 共享 INT8）、`--int8-p2`（`wq_a/wkv/wq_b`）、`--int8-p3`（`wo_b/indexer.wq_b/engram.wkv`）与 `--mtp-experts` 三档体积权衡（`int4 6.34G / int8 12.67G / bf16 25.31G`）。
- **引擎约束**：`wo_a` 带 `is_bmm=True` 走手写分组 BMM 路径，仅支持 fp8/bf16，直接量化 INT8 会在 `profile_run` 抛 `view size` 崩溃；跑 compressed-tensors INT4 须绕过硬编码 MXFP4 的 MegaMoE 后端；`engram.embed` 须原样透传 FP8 + 裸 `.scale`。[V4.1-Flash 说明](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [V4.1-Flash 混合源码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/deepseek/quantize_deepseek_v4_1_flash_mixed_int4_int8.py)

<div class="callout danger">
  <div class="callout-title">经典故障 · DSpark 草稿未与主干同档导致“主模型流畅，MTP 接受率精确归零”</div>
  <p>DSpark 运行时把 3 个草稿层直接注册在 <code>model.layers.40/41/42</code>，无 <code>mtp.</code> 前缀。开启 <code>--int8-p2</code> 移除兜底 ignore 后，INT8 配置组同时命中主干与草稿；若草稿对应权重仍存 BF16，加载器会静默截断为 int8 且 <code>weight_scale</code> 留在 <code>torch.empty</code> 未初始化脏内存。草稿因与主干共享 Embedding/LM Head 仍能吐出合法词元，但每步皆错，导致接受率精确塌到 0。</p>
</div>

<div class="model-heading">
  <h4>Hy4、Hy4-Flash 与 Hy4-Preview</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Hy4">在架构图中查看 →</a>
</div>

- **架构与选层**：Hy4 为 1 Dense + 77 MoE（门控 MLA/DSA + Hyper-Connections + 视觉 + DFly2）；Hy4-Flash 为 1 Dense + 41 MoE（稀疏 + SWA 交错 + Engram + DFly2）；Hy4-Preview 面向 MXFP8 源并给 MTP 专家单留档位。BF16 源专家为融合三维张量 `gate_up_proj[E, 2I, H]` 与 `down_proj[E, H, I]`，脚本拆分为逐专家二维矩阵后再打包 INT4，其余线性层由 `--int8-mla / --int8-mlp / --int8-dfly` 等开关按需扩展。
- **引擎约束**：`self_attn.linear_gate` 区别于 MoE 路由 `mlp.gate`，HPC 融合 gated-MLA 内核硬性要求 BF16 gate，开启实验项 `--int8-linear-gate` 会退回 eager 模式降速；主干正则须带 `^(?!.*dfly_layers)` 防止误伤草稿；sglang 的 `normalize_hyv4_weight_scale` 与 dfly 校验默认仅放行 FP8/MXFP4，需确认镜像补丁。[Hy4 架构](https://github.com/Tencent-Hunyuan/Hy4) · [Hy4 转换示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/hy4)

<div class="model-heading">
  <h4>Kimi K2.5 与 Kimi-K3</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Kimi-K3">在架构图中查看 →</a>
</div>

- **架构与选层**：Kimi K2.5 为 61 层（1 Dense + 60 MoE，384 选 8）+ MLA + 视觉，由根模板处理 W4 → INT8/FP8 channel。Kimi-K3 为 93 层（1 Dense + 92 MoE，896 选 16，2 共享专家）+ Kimi Delta Attention + Attention Residuals + 视觉。
- **两条路线**：纯专家脚本将原生 MXFP4 重编码为 SlimQuant INT4（int8 2-in-1，`scale / 16`），保留 Attention/共享专家/视觉；公开混合模型另结合 ModelSlim、Flex AWQ-SSZ 与 Flex SmoothQuant。使用 `preprocess/recipes/kimi_k3.yaml` 时须注意先解包 MXFP4 至 BF16 会使中间目录体积显著大于源 1.5 TB。[Kimi-K3 配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) · [Kimi 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/kimi) · [K3 混合模型卡](https://modelscope.cn/models/hygon/Kimi-K3-Channel-W4A8-INT4-W8A8-INT8)

<div class="model-heading">
  <h4>MiMo-V2、MiMo-V2.5 与 MiMo-V2.6-Flash-RL</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=MiMo-V2.6-Flash-RL">在架构图中查看 →</a>
</div>

- **架构与选层**：三代均为 48 层全局 + 滑窗 SWA 交错、256 选 8 MoE。V2.6-Flash-RL RTN 脚本按源 dtype 与键名自动分流：MXFP4 专家 → INT4 W4A8，FP8 线性层 → INT8 W8A8，原有 BF16/FP32 原样保留；另有基于 `moe-quant-v2` 分支的校准 GPTQ W4A8 方案。
- **TP 融合 QKV 约束**：源融合 QKV 按原 `metadata.tp_size` 交错拼接，必须逐原 TP 分片独立解码再拆成标准 `q_proj/k_proj/v_proj`，禁止在整个拼接矩阵上直接广播 scale。启动时同步校验 index `total_size` 与 header 字节偏移。[MiMo-V2.6 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/main/config.json) · [MiMo 脚本](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/mimo)

<div class="model-heading">
  <h4>MiniMax-M2.5、M3 / M3.1-Flash 与 H3 DiT</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=MiniMax-M3%20%2F%203.1-Flash">在架构图中查看 →</a>
</div>

- **MoE 与草稿**：M2.5（62 层，256 选 8）先 FP8 转 BF16 再做无数据 W8A8 PTQ，排除 `lm_head`、`moe.gate` 与 `e_score_correction_bias`。M3.1-Flash（60 层，128 选 4 + 共享专家）分别解码原生 NVFP4 专家（经 FP64 17 档裁剪 MSE 搜索转 SlimQuant INT4）与 MXFP8 线性层（转 INT8）；DSpark 独立导出 FP8、直接 INT8 或激活采集 Smooth INT8。
- **H3 扩散 Transformer（DiT）**：不同于文本大模型按模块类型选层，扩散模型按去噪 block 位置选层——仅中段 block 的 FFN 默认量化为 MXFP4，首 2 块与末 3 块保留原精度，QKV 与 AdaLN 有独立 FP8 开关，音频/时间/外部投影保留。[M3.1-Flash 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json) · [MiniMax 示例](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax)

<div class="model-heading">
  <h4>Qwen2.5、Qwen3、Qwen3.5 MoE 与 Qwen3.8-Flash-Next</h4>
  <a class="model-link" data-diagram-model href="./architecture/?model=Qwen3.8-Flash-Next">在架构图中查看 →</a>
</div>

- **模板与 4 阶段流水线**：Qwen2.5-0.5B `(896, 24)`、Qwen3-1.7B `(2048, 28)` 与 Qwen3.5-397B（60 层：45 线性 + 15 全注意力，512 选 10）均由根模板处理。Qwen3.8-Flash-Next（48 层：36 线性 + 12 稀疏/全注意力，512 选 10）采用四阶段渐进混合量化，每阶段均配独立 `-MSE.py` 还原校验：
  1. **Stage 1**：主网融合专家拆分为逐专家二维矩阵 → INT4；
  2. **Stage 2**：追加 `self_attn.{q,k,v}_proj`、`shared_expert`、`linear_attn.{in_proj_qkv,in_proj_z}` → INT8；
  3. **Stage 3（可选）**：将约 102 GiB 的 PLE ngram 表压为 INT8（`per_tensor` 或 `per_channel`，需核对 lookup 反量化路径）；
  4. **Stage 4（可选）**：同步量化 MTP 专家 INT4 + 指定层 INT8，并更新 `compression_config` 移除整段 `re:^mtp\..*` 排除。[Qwen3.8 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json) · [四阶段说明](https://github.com/HYGON-AI/one-click-quant/tree/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/qwen/qwen3_8-flash-next)

### 3.4 五条可复用的选层原则与转换管线

1. **按参数占比与真实算子红利定优先级**：MoE 路由专家永远优先评估 INT4；共享专家、Dense 与 Attention 投影从 INT8 / FP8 起步，前提是存在高效融合算子。
2. **以“运行时融合单元”为单位配位宽**：`fused QKV`、`q_a + kv_a`、`indexer.wk + weights_proj`、`shared + routed experts` 必须成组核对，严禁半边量化。
3. **保留项写明原因与物理动作**：区分原样复制、低精度解码转 BF16 与仅配置 ignore，注明出于质量、引擎限制还是收益考量。
4. **把草稿模型作为独立一等公民验收**：核对运行时层号映射、配置命中、接受率 α 与端到端 TPOT。
5. **单一分类清单驱动写盘与配置生成**：对每张张量维护 `(src_key, runtime_module, action, target_format)`，在 dry-run 阶段断言分组互斥与覆盖率。

| 源 → 目标转换 | 离线数值处理 | 落盘与核验重点 |
| --- | --- | --- |
| **BF16/FP16 → INT4 / INT8** | 转 FP32/FP64 → 按通道/组求 scale（max-abs 或 MSE 搜索）→ 取整裁剪。 | 核对契约 A（int32）还是契约 B（int8 + `/16`）与 scale dtype。 |
| **BF16/FP16 → Channel FP8** | 按输出通道求 scale，裁剪至 `[-448, 448]` 后强转 `float8_e4m3fn`。 | 核对 E4M3FN / E4M3FNUZ 变体与激活量化路径。 |
| **FP8 Block → BF16** | 按源 `weight_block_size` 还原浮点写 BF16。 | 清除过期源量化元数据，确保走纯浮点加载。[模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/fp8_to_bf16.py) |
| **FP8 Block → Channel INT8 / FP8** | 按源块（或原 TP 分片）解码到 FP32，按输出通道重算 scale 并量化。 | 同为 FP8 时因粒度由 block 变 channel 仍须完整重算。[模板](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/templates/w8a8_block_cast_channel.py) |
| **MXFP4 / NVFP4 → INT4 / FP8** | 解包 nibble → 查 E2M1 表 → 乘 E8M0 或 FP8+Global scale 还原 FP32 → 重编码。 | 防 E8M0 重复减 2、防漏乘 global scale。[MiniMax 解码](https://github.com/HYGON-AI/one-click-quant/blob/9171d1f7171d5394e4be6154c1f42206d1eaac49/examples/minimax/quantize_minimax_m31_native.py) |
| **预处理 / 校准后量化** | QuaRot / Smooth / AWQ 折叠进浮点权重，或 GPTQ 校准补偿误差。 | 预处理先按纯浮点加载验证等价性，再接入量化。 |

---

<span class="section-anchor" id="new-model"></span>

## 4. 新模型的量化接入

当你拿到一个仓库尚未收录的新模型时，不要一上来就盲跑整模转换，按“**定目标 → 查源格式 → 选路线 → 分阶段验收**”四步推进最稳妥。

### 4.1 锁定部署目标与算子约束

先登记目标硬件、引擎版本和延迟要求，可结合 [海光部署 Cookbook](https://github.com/HYGON-AI/inference-cookbook-das) 与 [海光 MoE 算子列表](https://github.com/HYGON-AI/Moe) 筛选候选精度，最终以目标镜像实测加载日志为准：

```text
目标环境：卡型 / 引擎与精确镜像 ID / TP-EP-PD 拓扑 / 质量红线 / TTFT 与 TPOT SLA
主干规格：专家目标位宽 / 激活类型 / scale 粒度 / 打包契约 (compressed-tensors 或 SlimQuant) / 本地 (N, K)
草稿规格：MTP / DSpark / DFly 独立格式 / 运行时层号映射 / 加载校验限制
执行路径：预期 loader / Prefill & Decode 后端 / 融合开关 / 是否启用 Graph
```

### 4.2 源 Checkpoint 零拷贝格式核验

先查 `config.json` 摸清结构和声明格式，再用下方无需 GPU 的小脚本直接读取 `.safetensors` 文件头部元数据（不加载庞大权重，几秒即可扫描 TB 级模型），确认真实 dtype 与权重/scale 是否同片：

| 配置类别 | 核对字段 | 检查目的 |
| --- | --- | --- |
| **架构与签名** | `architectures[0]`、`model_type`、`hidden_size`、`num_hidden_layers`、`text_config` | 对照 `main.py` 顶层优先、`text_config` 回退的签名逻辑。 |
| **Dense / MoE 边界** | `mlp_layer_types`、`first_k_dense_replace`、`moe_layer_freq`、`n_routed_experts` | 明确 Dense 层与 MoE 层范围及专家数量。 |
| **注意力与分支** | 头数/KV 头数、层注意力类型、MTP 层数、`vision_config`、PLE/Engram | 识别 MLA/KDA/SWA 交错规律及独立草稿/视觉分支。 |
| **源量化元数据** | `quant_method`、`format`、`weight_block_size`、`group_size`、`scale_fmt` | 判断直接量化浮点，还是先按 FP8/MXFP4/NVFP4 解码。 |
| **混合精度分组** | `config_groups`、`targets`、`ignore`、`weights`、`input_activations` | 拆清原生混合 checkpoint 各模块组的真实精度。 |

```python
#!/usr/bin/env python3
"""零拷贝扫描 checkpoint safetensors header：统计真实 dtype、后缀及跨分片 scale。"""
import json, struct, sys
from collections import Counter, defaultdict
from pathlib import Path

def read_header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}

def inspect(model_dir: str) -> None:
    root = Path(model_dir)
    idx = root / "model.safetensors.index.json"
    shards = sorted(set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())) if idx.exists() else [p.name for p in sorted(root.glob("*.safetensors"))]

    dtypes, suffixes = Counter(), Counter()
    key_shard, samples = {}, defaultdict(list)

    for sh in shards:
        for name, info in read_header(root / sh).items():
            key_shard[name] = sh
            dt = info["dtype"]
            dtypes[dt] += 1
            for suf in (".weight_packed", ".weight_scale_inv", ".weight_scale", ".weight_global_scale", ".scale", ".weight"):
                if name.endswith(suf):
                    suffixes[suf] += 1
                    break
            if len(samples[dt]) < 3:
                samples[dt].append((name, info["shape"], sh))

    cross = []
    for k, sh in key_shard.items():
        for s_suf in (".weight_scale_inv", ".weight_scale", ".scale"):
            if k.endswith(s_suf):
                base = k[:-len(s_suf)]
                for w_suf in (".weight", ".weight_packed"):
                    if base + w_suf in key_shard and key_shard[base + w_suf] != sh:
                        cross.append((base + w_suf, key_shard[base + w_suf], k, sh))

    print("Dtypes:", dict(dtypes))
    print("Suffixes:", dict(suffixes))
    for dt, rows in samples.items():
        for name, shape, sh in rows:
            print(f"  [{dt:10s}] {str(shape):22s} {name} ({sh})")
    print("Cross-shard weight/scale pairs:", len(cross))

if __name__ == "__main__":
    inspect(sys.argv[1])
```

### 4.3 方案选型与五阶段上线验收

| 输入条件 | 转换路径 |
| --- | --- |
| 已有同架构、同源格式、同目标格式示例 | 复用 `examples/` 脚本与参数，先 `--dry-run` 核对新版本层数与命中统计。 |
| 常规浮点模型，仅排除少量层 | 使用通用 PTQ 或无校准模板，验证通过后注册到 `templates/quant_templates.yaml`。 |
| 需解码原生低比特、拆分融合专家或输出混合格式 | 参考 `examples/` 编写流式分片脚本，单一分类清单同时驱动写盘与配置生成。 |
| RTN 质量不达标 | `--analysis` 定位并保留敏感层；评估 MSE 裁剪搜索、`preprocess/` 或 `MoE-Quant` GPTQ。 |

| 验收阶段 | 验证动作 | 取证要点 |
| --- | --- | --- |
| **1. 数值单测** | 源解码参考对照、目标 pack/unpack 往返、scale dtype、非整除尾块。 | 相邻块必须使用**不同 scale**，避免全同 scale 掩盖轴序错误。 |
| **2. Dry-run 与单分片** | 执行 `--dry-run` 核对计数与互斥性；`--only-files` 抽转含专家/Attention/草稿的分片。 | 检查运行时模块名映射及局部分片是否完整写出索引与配置。 |
| **3. 引擎加载与功能** | 目标镜像按部署拓扑启动，短文本与长上下文压测 Prefill/Decode 与 Graph 回放。 | 核查日志实际 loader 与 kernel，确认无 eager 或通用反量化回退。 |
| **4. 质量对照** | 固定源基线、评测集、prompt 与采样参数，核对困惑度（PPL）与关键业务得分。 | 同步留存张量级误差与任务得分；更换源基线须分栏报告。 |
| **5. 性能与归档** | 同卡数同 SLA 下测稳态吞吐与草稿接受率；独立目录落盘重打包产物。 | 归档源版本、脚本 commit、CLI 参数、选层表、配置哈希与部署日志。 |

---

<span class="section-anchor" id="performance"></span>

## 5. 推理性能优化

量化上线后，常见的误区是“盲目把所有层都压到最低位宽”。实际优化应先定位瓶颈在哪一阶段，再每次只改一个变量做严格对照。

### 5.1 常见性能瓶颈与故障速查

| 现象 / 瓶颈 | 典型根因 | 单一对照变量与观测指标 | 优先工程动作 |
| --- | --- | --- | --- |
| **显存吃紧 / 并发受限** | 大 MoE 权重挤占 HBM，KV 池容量不足。 | 主干专家 W4A8 对 W8A8；KV 精度另作独立变量。观测 KV 池容量、OOM 频率与最少卡数。 | 优先压缩路由专家至 INT4 释放显存或降卡，确认降卡后本地 shape 命中高效 kernel。 |
| **Decode TPOT 偏慢** | 低 Batch 访存受限，或在线激活量化/解包未融合。 | 真实小 `M` 与波动路由下对比 W4A8 / W8A8 INT8 / FP8 / W4A16。测完整调用链与 Graph 回放。 | 用 AITER 复现部署实测 `(E, N, K, topk, tokens)` 耗时，定位是 GEMM 还是在线转换开销。 |
| **Prefill TTFT 偏慢** | 大 chunk 计算受限，或排队/KV 交接占主导。 | 固定专家位宽，单调共享专家/Dense/Attention 的 INT8/FP8；分离排队、计算与 KV 交接。 | 确认融合态保持生效；若通信/排队占主导，应调 P/D 拓扑而非继续压权重位宽。 |
| **MTP / 草稿接受率暴跌** | ① 层号重映射导致权重与 config 错配（接受率归零）；② 草稿 INT4 退化。 | 固定主干，单调草稿位宽（INT4/INT8/BF16/FP8）。记录草稿步耗时、接受率 α 与最终 TPOT。 | 先查草稿键名与 `config_groups` 匹配；若数值退化，升档草稿至 INT8 或采用 Smooth INT8。 |
| **量化精度掉点超标** | 敏感层被误压、解码/打包契约错写或纯 RTN 误差大。 | 单层反量化 MSE 排错；`--analysis` 排序敏感层；同格式对比 RTN / MSE 裁剪 / 预处理 / GPTQ。 | 优先回调 Top-K 敏感层且不破坏融合单元；验证无 bug 后再引入校准或预处理。 |
| **量化后变慢或启动崩溃** | 破坏融合约束（如 Hy4 `linear_gate` 退回 eager）或撞上手写路径（如 `wo_a` BMM 报错）。 | 比对 BF16 与量化版 profile kernel 清单与启动 loader 日志。 | 核对平台开关（`--disable-shared-experts-fusion` 等），回退触发回退的实验性开关。 |

### 5.2 对照实验规范与四步调优顺序

1. **固定基线**：锁定源 checkpoint、卡数、并行拓扑（TP/EP/PD）、镜像 ID、缓存开关、MTP 配置与压测负载；若新格式要求切后端，标记为格式与后端联合对照。
2. **先验路径再报跑分**：通过启动日志与 profiler 确认实际命中的 kernel、激活 dtype、融合态与 Graph 路径，将搬运、缓冲、激活量化与解包开销完整纳入。
3. **负载扫描与稳态验证**：相同到达过程与预热窗口下，先并发扫点找拐点，再持续 RPS 验稳态不积压；SLA 临界点附近拉长窗口重复多轮。
4. **统一达标吞吐口径**：

<div class="formula-card">
  <div class="formula-body">
    $$\text{每卡输出吞吐} = \frac{\text{测量窗口内完成并计入统计的输出 Token 总数}}{\text{测量窗口时长 (s)} \times \text{P 与 D 实际占用的总卡数}}$$
  </div>
  <div class="formula-foot">
    <span>须同时报告质量得分、延迟分位数、完成 RPS、成功率与峰值显存；Prefill-Only 分开报实际重算输入 tok/s 与缓存命中逻辑吞吐。</span>
  </div>
</div>

| 调优顺序 | 实验动作 | 判定依据 |
| --- | --- | --- |
| **1** | 在现有基线拆分阶段耗时（Router 排队、Prefill 计算、KV 交接、Decode）。 | 锁定瓶颈阶段及其中真正与量化相关的算子。 |
| **2** | 只改变瓶颈相关模块组与目标位宽（专家对比 W4A8/W8A8；草稿主导则固定主干调草稿）。 | 同步记录 kernel、显存、质量与达标吞吐。 |
| **3** | 在真实业务长度与持续负载下压测候选方案。 | 选出质量与 SLA 双达标的最大稳态吞吐并注明适用边界。 |
| **4** | 精度差临门一脚时回调敏感层，或同格式升级 MSE 裁剪 / 预处理 / GPTQ。 | 复验精度与算子路径未退化；P/D 拓扑调整另立部署对照。 |

**实验台账字段**：`产物 SHA | 改动模块 | 预期 kernel | 实际 kernel | 质量 | 独立 P/D 结果 | TTFT & TPOT | 达标 RPS | 输出 tok/s/卡 | 峰值显存`

### 5.3 各精度算子实验与 AITER 测试入口

加载器分发同时取决于权重/激活 dtype、scale 粒度、打包契约、卡型、融合方式与本地矩阵 shape。海光 MoE 仓库列出了 `INT4×INT8`、`INT8×INT8`、`FP8×FP8`、`INT4×BF16/FP16` 等实现，部署时须以精确安装版本实测确认。[海光 MoE 支持算子](https://github.com/HYGON-AI/Moe#supported-operators)

| 对照组 | 验证重点 | 易漏计的额外开销 |
| --- | --- | --- |
| <span class="badge badge-bf16">W16A16</span> | BF16/FP16 Dense / MoE GEMM 浮点参考。 | 原始权重容量、读取带宽与融合基线。 |
| <span class="badge badge-int8">W8A8 INT8</span> | INT8 权重 + 动态 INT8 激活；核对粒度实际分发。 | 激活求 scale、量化与重排是否融合及回退耗时。 |
| <span class="badge badge-fp8">W8A8 FP8</span> | FP8 权重 + FP8 激活；确认 dtype、scale 粒度与卡型支持。 | 激活转换、scale 处理与累加路径；与 INT8 同层同 shape 对照。 |
| <span class="badge badge-int4">W4A16</span> | 4-bit 权重 + BF16/FP16 激活；核对 group size、零点与打包。 | 解包/反量化耗时与融合度；小批 Decode 与大批 Prefill 分开测。 |
| <span class="badge badge-int4">W4A8</span> | 逐通道 INT4 权重 + 动态 INT8 激活；核对 packed 布局与后端。 | 权重解包 + 动态激活量化 + GEMM + Graph 回放。 |
| <span class="badge badge-fp4">原生 FP4</span> | 区分 MXFP4 / NVFP4 及激活精度，验证 WFP4 路径。 | scale 解码、分组布局，及保留原生与重编码 INT4 路径对照。 |

**三层计时边界**：须将**纯 GEMM**（输入预量化）、**完整算子调用链**（从统一 BF16/FP16 输入起，含在线量化/路由/融合）与**服务端端到端**（含调度与通信）分开计时。使用 GPU Event 或边界同步，充分预热后报分布；编译与首次 Graph 捕获单列，**仅纳入通过数值校验的结果**。

以下命令在已安装、与部署版本匹配的 `aiter-das` checkout 根目录执行。形状取自当前 W4A8 脚本默认值以便与 W8A8 对齐；正式实验请替换为部署实测 `(E, N, K, topk, tokens)`：

```bash
python op_tests/ci_tests/test_aiter_moe_with_config_w4a8_perchannel.py

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant int8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_int8.csv

python op_tests/ci_tests/test_aiter_moe_with_config_w8a8_channelwise.py \
  --quant fp8 --dtype bf16 --e 256 --n 256 --k 7168 --topk 8 \
  --tokens 1 8 16 32 128 512 2048 --output w8a8_fp8.csv
```

> W4A16 使用同目录 `test_aiter_moe_with_config_w4a16.py` 并指定 `--group_size`。若卡型不支持而输出 `SKIP`，应如实登记为未测。以上命令整理自公开测试脚本，**本文未在物理设备上执行设备性能测试**。[AITER MoE 测试目录](https://github.com/HYGON-AI/aiter-das/tree/main/op_tests/ci_tests)
