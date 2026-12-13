# DFlash2 在 Tesla V100（sm_70）上跑通 — Qwen4-35B-A3B GSQ-RCO 单卡实测

> **结论**：Strata 官方标注 DFlash2 的硬件门槛是 **compute capability ≥ 7.5（RTX 20 系起）**，
> V100 的 **sm_70 不在列**。但实测 **sm_70 可以跑 DFlash2**，且比 MTP 更快 ——
> 因为门槛落在 **control 层（Python）**，不在引擎层（CUDA kernel）。
> 直接把 `--draft*` 参数写进 config 即可绕开该判定，引擎照常加载草稿头。
>
> 单卡 V100-SXM2-16GB，Qwen4-35B-A3B GSQ-RCO IQ3_XXS：总体中位 **119.1 → 128.0 tok/s（+7.5%）**，
> 代码场景 **136.9 → 166.1 tok/s（+21.3%）**，峰值 **138.3 → 183.8 tok/s**。

---

## 1. 三层门槛：哪一层才是真的（OBSERVED）

| 层 | 位置 | 判定 | 是否封锁 V100 |
|---|---|---|---|
| **control 层（Python）** | `terminal/strata_control/drafting.py` → `qwen4_cuda_arch_ok()` | `sm >= 75` | ✅ **真门槛**（`qwen4_hardware_support('cuda',['sm_70']).can_run == False`） |
| **引擎层（CUDA）** | `engine/src/kernels/cuda/dflash2.cu` → `df2_dev_is_sm80_plus()` | attention 走 TC 路径需 sm80+，否则回落 **纯 f32 `attn_part_kernel`** | ❌ **不封锁**：conv / norm / rope / GEMM(MMVQ) 全是 f32 kernel，sm_70 原生可跑 |
| **app 层（TypeScript）** | `app/host/src/lib/drafting.ts` → `resolveDrafter()` | 依 Control 上报的 `capabilities.dflash2` | ⚠️ 下拉框不显示 DFlash2（属预期，不影响 CLI/config 启动） |

**关键认知**：Strata 的 DFlash2 并非全内核挑架构。真正要求 sm80+ 的只有 attention 的 tensor-core 路径；
f32 回落路径在 Volta 上本来就是正确的，只是慢一点。所以 sm_70 上 DFlash2 是"降级可用"，不是"不可用"。

对照实现（1Cat-vLLM 已为 sm_70 重写 DFlash2 attention kernel，证明 Volta 的 `mma.m8n8k4` 吃得下这条路）：
`csrc/attention/sm70_grouped_long/include/fused_mma.h`（`#error "Volta WMMA: This header is for sm_70 ONLY!"`）、
`csrc/attention/sm70_grouped_long/kernel/flash_v100_traits.cuh`、`benchmarks/benchmark_sm70_dflash2_fp32_attention.py`。

---

## 2. 草稿头获取与打包

### 2.1 权重

`RadixArk/Qwen4-35B-A3B-Dflash2`（Apache-2.0），唯一权重文件 `model.safetensors`：

```
大小      790,326,352 B
SHA256    50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d
config.json 2072 B, SHA256 62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f
```

### 2.2 下载渠道（实测坑，2026-12）

| 渠道 | 结果 |
|---|---|
| `huggingface.co` 直连 | ❌ DNS 污染 / 只回 IPv6 无默认路由 |
| `hf-mirror.com` `resolve/main` | ❌ 302 跳 `cas-bridge.xethub.hf.co`（Xet 存储桥）→ 连接建立但**零字节**，790 MB 挂 15 min 仍 0 B |
| ModelScope `resolve/master` | ⚠️ 可用但限速 **~145 KB/s**（790 MB 约 90 min），仅适合取 URL + sha256 |
| **迅雷（用户侧）** | ✅ 唯一实用路径：多线程直链下载 790 MB |

ModelScope 直链（含 sha256 基准）：

```
https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/master/model.safetensors
https://www.modelscope.cn/api/v1/models/RadixArk/Qwen4-35B-A3B-Dflash2/repo/files   # 带 Size / Sha256
```

### 2.3 打包为引擎 pack 格式

Strata 自带 `control/tools/dflash2_pack.py`（numpy 即可，无需 torch）：

```bash
python3 control/tools/dflash2_pack.py \
    model.safetensors config.json dflash2.pack \
    --q4_0 --q4_0-selector
# wrote dflash2.pack: 81 tensors, 222.7 MB
# sha256 5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b
```

`--q4_0` 把矩阵压成 ggml Q4_0，`--q4_0-selector` 连 selector codebook 一起压
（引擎日志：`selector codebooks: Q4_0 rows (about 174 MiB less than bf16)`）。

---

## 3. 启动参数（缺一不可）

```bash
--draft dflash2                                   # 草稿源
--draft-model <STRATA>/models/dflash2/dflash2.pack
--draft-tap block-input                           # ★ RadixArk/Qwen4-DFlash2 专用接法
--draft-fallback none                             # 卸载 MTP 层，腾出 ~0.9 GiB 显存
--draft-conf 0.35                                 # sm_70 不显式给会回落到 --spec-min-p
--draft-cap 6 --spec 6                            # 窗口 6（引擎按卡型默认，sm_70 显式给）
--mtp <STRATA>/models/mtp                         # 仍需要：取 DIR/draft_vocab.bin
```

各参数依据（引擎 `--help` 原文 + 实测）：

| 参数 | 为什么这么给 |
|---|---|
| `--draft-tap block-input` | 官方注明 `block-input` = "the next layer's input after its hyper-connection mix and per-stream norm, before attention — **the RadixArk/Qwen4-DFlash2 tap**"；`output` 是 Flash-Next 的口径 |
| `--draft-fallback none` | `none` = MTP 层完全不加载，DFlash2 为唯一 drafter；显存 15670 → **15462 MiB** |
| `--draft-conf 0.35` | 默认值只在 Blackwell/Ampere 生效，sm_70 会回落 `--spec-min-p`，必须显式 |
| `--draft-cap 6` | 默认按卡型给（Strix Halo / 桌面 Blackwell 才 8），其余用 `--spec` |
| `--mtp DIR` | `--draft-fallback none` 下 MTP 层不加载，但仍需 `DIR/draft_vocab.bin` |

完整固化的 `config.json` 见 [`configs/strata-qwen4-dflash2-v100.json`](../configs/strata-qwen4-dflash2-v100.json)（api_key 已脱敏）。

---

## 4. 加载日志（OBSERVED）

```
[strata] drafting: DFlash2 alone (--draft dflash2, --draft-conf 0.35)
strata generate: --draft dflash2: windows capped at 6 tokens (as asked; --draft-cap N changes it)
strata dflash2: 106299-token draft head (170.3 MiB), drafter 409 MiB of VRAM (Q4_0 weights)
strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)
strata serve: DFlash2 drafter on (dflash2.pack, graphs captured in 4 ms); windows up to 6 tokens;
              no MTP layer is loaded (--draft-fallback none)
strata serve: after the expert cache was written 1104 MiB were free; 324 MiB were taken since
              (priced: 336 MiB of draft head and buffers + 256 MiB for the rest)
```

显存占用：**15462 / 16384 MiB**（DFlash2 409 MiB + draft head 170.3 MiB，同时卸掉 MTP 净省 208 MiB）。

---

## 5. A/B 实测：MTP vs DFlash2

同一台机器、同一模型、同一组 prompt、同参数（`max_tokens = 512`，每组 3 次；long 档 2048 × 2 次），
客户端 OpenAI API 口径：

| 场景 | MTP（`--spec 3`） | **DFlash2（`--spec 6`）** | 变化 |
|---|---:|---:|---:|
| short（33 tok prompt） | 120.7 | **128.0** | **+6.0%** |
| code（合并区间） | 136.9 | **166.1** | **+21.3%** |
| chat（取证问答） | 111.4 | **114.4** | +2.7% |
| long（2048 tok 输出） | 110.1 | **115.6** | +5.0% |
| **总体中位** | **119.1** | **128.0** | **+7.5%** |
| 峰值 | 138.3 | **183.8** | **+32.9%** |

### 5.1 草稿接受率（服务端日志）

| 场景 | 接受/提案 | 接受率 |
|---|---|---:|
| code | 337/513、361/506、339/506 | **65.7–71.3%** |
| short | 198/341、185/343、223/379 | 53.9–58.8% |
| chat | 227/440、222/407、219/388 | 51.6–56.4% |
| long 2048 | 613/1136、614/1118 | 54.0–54.9% |

**结论与官方口径一致**：DFlash2 对**代码/结构化输出**收益最大（+21%），
自由聊天几乎无感（+2.7%）——接受率曲线就是原因。

### 5.2 prefill 与 KV 复用（DFlash2 配置下）

| prompt | prefill 吞吐 |
|---|---:|
| 550 tok | 586 tok/s |
| 2150 tok | 1668 tok/s |
| 8550 tok | **2939 tok/s** |

同一 2102 tok prompt 第二次：**1.29 s → 0.16 s（8×）**，KV 复用生效。

---

## 6. 思考等级与思考预算（xhigh + budget 1000）

> **一个坑比 DFlash2 本身更容易踩**：Qwen4 的思考默认是 `xhigh`（不是 high），
> 而 xhigh 的思考量极不稳定 —— 短问答 ~900 字符，代码 2600+，长文可达 **12500** 字符。
> 客户端 `max_tokens` 给小了，思考会把预算吃光，**整个回复变成空**。

### 6.1 默认等级是 xhigh（OBSERVED）

服务端函数实测（`serve/qwen4_kind.py:effort_default`）：

```python
config: effort='xhigh'  thinking='on'  reasoning_effort=None
qwen4_kind.effort_default(cfg) = 'xhigh'      # 服务端认定的默认等级
DEFAULT_EFFORT (模型自身默认)  = 'high'        # 被 config 覆盖
EFFORT_TEMPLATE_VALUE['xhigh'] = 'xhigh'
```

**优先级链**（源码定义，从上往下覆盖）：

```
请求自身的 reasoning_effort / enable_thinking
  > config 的 reasoning_effort
    > thinking: "off"            （关）
      > config 的 effort 键       ← 本例 xhigh
        > thinking: "on"          （= high）
          > 模型自身默认 high
```

模板里会写入 `Reasoning effort is set to xhigh. Please think carefully through the task...`。

### 6.2 症状：空回复（OBSERVED）

`service.log` 里出现过 **67 次**：

```
[strata] thinking: 463 of max 512 tokens, 116.2 tok/s, 4 s
[strata] done: 512 tokens in 4 s (115.0 tok/s) (length, cancel=False), expert cache 98.2% hit
[strata] the reply reached max tokens while still thinking, so it has no answer:
         a thinking budget (reasoning_budget_tokens, in the request or in strata-<model>.json
         for every request) leaves room to answer
```

`max_tokens=512` 时思考吃掉 463–475 token，剩 40 来个不够出答案 → 空回复 + `finish_reason=length`。

### 6.3 max_tokens 分档（单卡 V100-16G，xhigh，无 budget）

| 场景 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| 短问答 | ✅ stop | ✅ stop | ✅ | ✅ |
| 代码 | ❌ length | ❌ **length** | ✅ **stop** | ✅ stop |
| 长文 | — | — | ❌ length | ⚠️ 需配合 budget |

**结论**：代码至少 4096；短问答 1024 起。

### 6.4 budget 扫描与最优值

`reasoning_budget_tokens` 四档（xhigh，max_tokens=4096，单轮）：

| 场景 | 无 budget | 800 | 1200 | 2000 |
|---|---|---|---|---|
| 短问答 | 2.97 s / stop | 2.70 s / stop | **2.03 s / stop** | 2.27 s / stop |
| 代码 | 11.95 s / 177.5 | **8.24 s / 195.1 / stop** | 11.36 s / 181.1 | 8.79 s / 188.0 |
| 长文 | 35.3 s / **length 截断** | **28.9 s / stop（答案 4572 字符完整）** | 34.8 s / length | 34.6 s / length |

**budget = 1000 三次重复验证**（max_tokens=8192）：

| 场景 | 三次 tok/s | 中位 | finish |
|---|---|---:|---|
| 代码 | 179.3 / 182.7 / 190.5 | **182.7** | **3/3 stop** |
| 长文 | 123.3 / 121.2 / 123.9 | **123.3** | **3/3 stop**（答案 3027–5055 字符） |

**收益不在速度（+3%），在"长任务的答案不再被思考挤掉"。**

### 6.5 推荐配置

```json
{
  "effort": "xhigh",
  "thinking": "on",
  "reasoning_budget_tokens": 1000
}
```

客户端 `max_tokens` 给 **8192**（budget 1000 收思考，余 7000 给答案）。

生效日志（读 config 默认值，无需每次请求传参）：

```
[strata] thinking: 763 of budget 1000 (max 8192) tokens, 111.3 tok/s, 7 s
[strata] thinking budget reached (1000 tokens): wrapping up the thinking
[strata] done: 3760 tokens in 32 s (118.2 tok/s) (stop, cancel=False), expert cache 98.2% hit
```

改造后的三场景（走 config 默认）：

| 场景 | 耗时 | 思考 | 答案 | tok/s | finish |
|---|---:|---:|---:|---:|---|
| 短问答 | 1.81 s | 694 字符 | 156 字符 | 135.0 | stop |
| 代码 | 10.63 s | 2627 字符 | 2803 字符 | 182.7 | stop |
| 长文 | 31.91 s | 3923 字符 | **4783 字符** | 117.8 | stop |

> **注意**：config 一旦写入 `reasoning_budget_tokens`（哪怕是 0），就不再走族默认值
> （`reasoning_budget_configured = True`）。优先级：请求参数 > config 默认。

## 7. 固化与回滚

```bash
# 固化副本（与 config.json 逐字节一致）
config.json                                  sha256 9c77b14abaef48c72a7150c3cc1bf1f67a906080d828957986bb8167cd898b5c
config.json.fixed-dflash2-20261213           （diff → IDENTICAL）
models/dflash2/dflash2.pack                  sha256 5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b

# 回滚到 MTP
sudo systemctl stop strata
cp /opt/strata/config.json.bak-dflash2-20261213-105859 /opt/strata/config.json
sudo systemctl start strata
```

重启持久性已验证：`systemctl restart strata` 后日志仍为 `DFlash2 drafter on ... graphs captured in 4 ms`，
健康检查 `{"status":"ok","loaded":true}`，冒烟 256 tok / 1.68 s = **152.3 tok/s**。

---

## 8. 已知限制（诚实账）

| 项 | 状态 |
|---|---|
| app 的 Drafting 下拉框 | ❌ 仍不显示 DFlash2（control 层判不可用）；改 config 是当前唯一入口 |
| attention 路径 | ⚠️ sm_70 走 **f32 回落**（`attn_part_kernel`），非 TC；WMMA 加速路径未在引擎侧实现 |
| 双卡 TP + DFlash2 | ❓ 未验证（引擎 `--help` 称 `--draft dflash2 runs on a layer split`） |
| 16 GB 卡显存余量 | ⚠️ 15462/16384 MiB，`--prefill 32768` 会报 `no VRAM is left`，必须 16384 |
| 长回复稳定性 | ⚠️ 上游 issue #9541（open）：DFlash2 "taps buffer moved after capture" → illegal memory access，非 sm70 专属，需盯 |

---

## 9. 复现步骤

```bash
# 1) 取草稿头（迅雷下 model.safetensors + config.json），校验 sha256
sha256sum model.safetensors   # 50dd263e...dc9d

# 2) 打包
python3 <STRATA>/control/tools/dflash2_pack.py model.safetensors config.json \
    <STRATA>/models/dflash2/dflash2.pack --q4_0 --q4_0-selector

# 3) 改 config（备份原文件），加入第 3 节那 7 个参数
cp <STRATA>/config.json <STRATA>/config.json.bak

# 4) 重启 + 验证
sudo systemctl restart strata
curl -s http://127.0.0.1:18451/health
grep -E "dflash2:|drafter on" <STRATA>/logs/strata.log | tail -3

# 5) A/B（脚本见 scripts/bench_ab_mtp_vs_dflash2.py）
python3 scripts/bench_ab_mtp_vs_dflash2.py --base http://127.0.0.1:18451/v1 --api-key "$STRATA_API_KEY"
```

---

## 环境版本

- Tesla V100-SXM2-16GB（sm_70, 16384 MiB）/ 驱动 580.196.07 / Ubuntu 24.04.5 / kernel 7.0.0-44 / 62 GiB RAM
- Strata 引擎 `0.1.77`（预编译 CUDA12 binary，本机**无 CUDA toolkit**，无法自行编译）
- 模型：Qwen4-35B-A3B **GSQ-RCO IQ3_XXS**（trunk40 15.05 GB）+ ngram **BF16** 40.96 GB + 视觉 mmproj-F16
- 草稿头：RadixArk/Qwen4-35B-A3B-Dflash2 → dflash2.pack 222.7 MB / 81 tensors
