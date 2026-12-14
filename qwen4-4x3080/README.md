# 4× RTX 3080（10 GB）跑 Qwen4-35B-A3B GSQ-RCO — MTP 胜过 DFlash2，量化阶梯有断崖

在一台 **4× RTX 3080（每卡 10 GB，合计 40 GB）** 的服务器上跑 Strata 0.1.77 +
Qwen4-35B-A3B GSQ-RCO（uncensored），8 slot / 256K 上下文。

> **一句话结论**：这台机的正确配置是 **MTP（spec 4）+ IQ3_S（3.50 bpw）**，
> 不是 DFlash2、不是更大比特的量化。DFlash2 在这档刀卡上**零收益**；
> 量化从 IQ3_S 再往上加一档（UD-Q4_K_XL）**直接掉 28–37%**。

---

## 1. 机器与基线

| 项 | 值 |
|---|---|
| 主机 | `att1210`（FRP 175.27.132.47:6000 SSH；业务 6008/6016） |
| 系统 | Ubuntu 22.04.5 / kernel 5.15.0-203 / **78 GiB RAM** |
| GPU | **4× RTX 3080 10240 MiB**（Ampere sm_86） |
| 驱动 | 595.112.07（**升级后未重启**时内核模块仍是 595.99.02，见 §7 坑 1） |
| 引擎 | Strata **0.1.77** |
| 服务 | `strata-qwen4-batch.service`，端口 8100（网关 8001），8 slot / 256K / `--batch 8 --batch-groups 4` |

## 2. Drafter 三方案对比（同机、同 prompt、同 max_tokens）

窗口/参数除注明外相同：`--batch 8 --batch-groups 4`，BF16 PLE，`--ple-io direct`。

| 场景 | 无投机 | DFlash2 (spec 6) | MTP (spec 6) | **MTP (spec 4)** |
|---|---:|---:|---:|---:|
| 短问答（1024） | 175.2 | 170.6 | 169.0 | **195.3** |
| 代码（4096） | 247.0 | 249.4 | 256.5 | **262.1**（最好轮 267.3） |
| 长文（8192） | 169.4 | 166.5 | 179.8 | **187.8** |

**DFlash2 ≈ 无投机（甚至倒退）**——引擎启动时就警告过：

```
strata generate: --draft dflash2: on a 12 GB NVIDIA card the MTP drafter was faster
in most measurements (code prompts at a window of 6 gained 3%); continuing as asked
```

**根因（OBSERVED）**：10 GB 卡上专家驻留本就吃满，DFlash2 的 verify 开销把收益吃掉；
而 DFlash2 的 attention 路径在 f32 回落（sm_70/sm_86 非 TC 路线），窗口越大越亏。
在 16 GB 的 V100 上相反——那边 DFlash2 代码场景 **+21.3%**（见 [`../dflash2-sm70/`](../dflash2-sm70/README.md)）。

### 2.1 MTP 窗口扫描

| `--spec` | 代码 | 长文 | 草稿接受率 |
|---:|---:|---:|---:|
| 3 | 250.9 | 188.0 | 64.7% |
| **4** | **267.3** | **190.5** | 58.5% |
| 6 | 256.5 | 179.8 | 50–57% |

接受率最高的是 3，**吞吐最高的是 4**——窗口小了，每轮 verify 更便宜。

## 3. 量化阶梯：有断崖

三档同机实测（MTP spec 4 + BF16 PLE + `--ple-io direct` + batch 8）：

| 场景 | IQ3_XXS 3.25 bpw | **IQ3_S 3.50 bpw** | UD-Q4_K_XL ~4.5 bpw |
|---|---:|---:|---:|
| 短问答 | 195.3 | **208.8** | 123.8 |
| 代码 | 262.1 | **259.6** | 181.6 |
| 长文 | 187.8 | **186.7** | 135.5 |
| 显存（4 卡 MiB） | 7025/7993/7615/8211 | 7435/8421/7883/8403 | 8157/8863/8879/9355 |
| `expert cache auto` | 2560 slots @6.45 GiB free | 2560 slots @6.44 GiB free | 2560 slots @6.30 GiB free |

| 结论 | 说明 |
|---|---|
| **IQ3_XXS → IQ3_S = 免费升级** | 多 0.25 bit，速度持平（短问答还快 6.9%），显存够 |
| **IQ3_S → Q4_K_XL = 断崖** | 掉 28–37%。trunk 15 G → 34 G，每卡权重足迹 7.0–8.2 G → 8.2–9.4 G |
| 分界点不在"比特数" | 在**专家装不装得下**。这台机的天花板是 **3.5 bpw** |

> **口径声明（重要）**：UD-Q4_K_XL 用的是 unsloth **基础版**，uncensored 版没有这一档，
> 所以该行同时变了"量化"和"模型版本"两个变量。速度结论可靠（参数全同），
> **质量差异不能从这行得出**。IQ3_XXS vs IQ3_S 才是干净的单变量对比（同 uncensored 仓）。

## 4. PLE 表：只走硬盘，不进 RAM / 显存

`models/ngram-BF16.gguf`（38.15 GiB，sha256 `7acac59c…ad49`，与单卡 V100 机器同一份）。
`--ple-io` 的三档语义（引擎 `--help` 原文）：

| 模式 | 行为 |
|---|---|
| **`direct`（默认，本机采用）** | 无缓冲 SSD 读，**表永不进入 RAM 或文件缓存** |
| `mmap` | A/B 臂 |
| `ram` | 启动时整表锁进内存（mlock），内存要求 38 G+ |

**验证（OBSERVED）**：

```
$ fincore /data/qwen4/models/ngram-BF16.gguf
RES   PAGES  SIZE    FILE
128K  32     38.1G   ngram-BF16.gguf        ← 38 G 的表只驻留 128 KB
$ grep -c ngram-BF16 /proc/<engine>/maps → 0
```

**代价**：再把 `--ple-row-cache` 设 0（连 90 MB 行缓存也关掉）后，长文场景崩塌：

| 场景 | row-cache 默认 1M | **row-cache 0** |
|---|---:|---:|
| 短问答 | 195.3 | 141.8 |
| 代码 | 262.1 | 177.5 |
| 长文 | 187.8 | **95.9**（两轮 140.7 / 51.1，方差极大） |

**生产建议**：`--ple-io direct` + **行缓存保留默认（约 90 MB）**。90 MB 换长文可用，值。

## 5. 并发

两道闸门都是 **8**：

- 网关 `gateway.py`：`MAX_CONCURRENT=8`（信号量）、`QUEUE_TIMEOUT=90` 秒超时返 429
- 引擎：`parallel: 8` + `--batch 8`

| 并发 | 聚合 tok/s（MT=1024） | 单流中位 |
|---:|---:|---:|
| 1 | 193.0 | **193.0** |
| 4 | 436.5 | 109.2 |
| **8** | **596.7** | 74.7 |
| 12（超限，排队） | 604.0 | 50.7 |

8 并发饱和（12 并发几乎不涨），并行效率 39%。**单流聊天用 1，批处理用 8。**

## 6. 复现：从 GGUF 到可跑的 pack

### 6.1 IQ3_S（推荐档）

```bash
DL=/data/qwen4/dl
# 源：alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF（hf-mirror / modelscope）
#     Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf  16,613,949,728 B

# 1) trunk 视图（拆 llama.cpp 的合并张量：attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject）
python tools/qwen4_split_gguf.py --gguf $DL/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --out /opt/iq3s-trunk40.gguf
# → 1021 tensors, trunk 40 (+1 MTP left out), 320 splits

# 2) native pack（i-quant 专家留在 GGUF 里，pack 只放 dense）
python tools/iq_pack.py --gguf /opt/iq3s-trunk40.gguf --out /opt/iq3s-pack/iq --compat-bf16
# → index 901 tensors, 231 native, arena 1.74 GiB；321 转换（80 精确 / 241 取整，max|err| 0.0156）
```

启动参数（关键部分）：

```
--pack /opt/iq3s-pack/iq
--native /opt/iq3s-trunk40.gguf
--native-dense-gguf /opt/iq3s-trunk40.gguf
--ple-gguf /data/qwen4/models/ngram-BF16.gguf     # BF16 表，独立文件
--ple-io direct
--draft mtp --mtp /data/qwen4/models/mtp --mtp-hnorm stream --mtp-q4 all
--spec 4
--batch 8 --batch-groups 4
--layer-split auto --kv int8 --kv-resident 32768 --max-context 262144
```

### 6.2 MTP 权重（本机下载，不搬运）

```bash
# 1) modelscope: unsloth/Qwen4-35B-A3B-GGUF  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf（2,006,805,984 B）
# 2) 转成引擎的 rt 目录
python tools/qwen4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out /data/qwen4/models/mtp --experts iq4_nl
# → experts.bin 452,984,832 B [native IQ4_NL/IQ4_NL] + dense.bin 67,713,024 B（26 tensors）
# 再把 control/data/draft_vocab.bin 拷进该目录（引擎要 DIR/draft_vocab.bin）
```

### 6.3 UD-Q4_K_XL（可跑但无收益，已删除）

```bash
python tools/qwen4_split_gguf.py --gguf UD-Q4_K_XL-00001-of-00002.gguf --out /opt/udq4-trunk40.gguf
python tools/iq_pack.py --gguf /opt/udq4-trunk40.gguf --out /opt/udq4-pack/iq --compat-bf16
```

## 7. 踩过的坑（都是真的，别重复）

| # | 症状 | 根因 / 解法 |
|---|---|---|
| 1 | `nvidia-smi`: `Failed to initialize NVML: Driver/library version mismatch`，但服务还在跑 | 驱动升级后**内核模块未重载**（模块 595.99.02 / 库 595.112.07）。老进程句柄仍有效，**任何新 GPU 进程 init 全失败** → 必须重启 |
| 2 | `strata_pack.py build` 报 `AssertionError: Q4_K` | `pack_layer.py` 硬性断言专家是 `Q2_0`。**Q4_K/GGUF 量化走 `iq_pack.py`，不是 strata_pack** |
| 3 | `you must --ple-gguf the shard that holds per_layer_token_embd.weight` | PLE 表在 **shard2**，指 shard1 会报 `it needs --native SHARD1, --spec T (T >= 2)…` 之类的连锁错误 |
| 4 | `AssertionError`→ 改后仍失败：`Q8_0, but the engine requires BF16; use --compat-bf16` | Unsloth 把 `hc_*` / `ssm_*` 存成 Q8_0，`iq_pack` 必须加 `--compat-bf16` |
| 5 | `Job for … failed because the control process exited` 但 journal 空 | 连败 3 次触发 `StartLimitBurst` → `systemctl reset-failed` 后再 start |
| 6 | 看不到 `drafts accepted` 统计 | **引擎 stderr 指向 `/dev/null`**；config 必须加 `"log": "/path/strata.log"` 才有引擎日志 |
| 7 | 删掉 `--spec` 后引擎 `exit code 2` | **native IQ pack 强制 `--spec T (T>=2)`**（`it needs --native SHARD1, --spec T (T >= 2) and --prefill CHUNK`），即使不开投机也必须给 |
| 8 | 重启后 SSH 连不上 | 走 **FRP**（`frpc.service` enabled + `Restart=always` + `After=network-online.target`）。实测 **130 秒**自动回连；等 `network-online.target` 需要时间，别在 2 分钟内反复重试 |
| 9 | `/data` 塞满 | 权重 + pack 双份占盘。根分区 `/` 有空间时可把 pack 放 `/opt`（本机就是这么绕过去的） |

## 8. 定稿与回滚

| 文件 | 说明 |
|---|---|
| `configs/strata-qwen4-4x3080-iq3s-mtp.json` | 定稿配置（= 线上 `strata-qwen4-4x3080-8slot-256k-df2.json`） |
| `/data/qwen4/strata-qwen4-mtp-spec4.iq3s-FINAL.json` | 同上的机内副本，sha256 `c423af1e…5d56f` |
| `/data/qwen4/strata-qwen4-mtp-spec4.iq3xxs.json` | 回滚到 IQ3_XXS 的配置 |
| `/data/backup-20261213/` | service / frpc / config / docker 全量备份（29 文件 + MANIFEST） |

**回滚 IQ3_S → IQ3_XXS**：

```bash
cp /data/qwen4/strata-qwen4-mtp-spec4.iq3xxs.json \
   /data/qwen4/strata-qwen4-4x3080-8slot-256k-df2.json
systemctl restart strata-qwen4-batch
```

> 服务名保持 `qwen4-35b-a3b-gsq-rco-iq3xxs-uncensored` 不变（客户端与 FRP 路由依赖），
> 只改 systemd `Description` 标注实际的 IQ3_S。
