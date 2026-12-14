# 小模型工具循环：为什么"调温度 + 重复检测"治不好，以及该在哪一层拦

Qwen4-35B-A3B（3.5 bpw）跑 agent 工具调用时，症状是"卡住不动 / 反复重试"。
本机（4× RTX 3080 40 GB，Strata 0.1.77）做了 6 个诱发用例 × 4 组配置 × 4 组多轮 agent 模拟，
结论**反直觉**：

> **思考段的重复循环一次都没复现。**
> 真正的病灶是 **`finish=length` 截断**（客户端当成失败去重试 → 表象像循环）
> 和 **多模式工具导致的"提前收手"**（干一半不动 → 客户端重发 → 再停）。

配套脚本：[`../scripts/loopbench.py`](../scripts/loopbench.py)（诱发测试台）、
[`../scripts/loopguard.py`](../scripts/loopguard.py)（结果级护栏）、
[`../scripts/agent_retry.py`](../scripts/agent_retry.py)（客户端重试协议）、
[`../scripts/gateway_loopguard.py`](../scripts/gateway_loopguard.py)（网关熔断）、
[`LOOPGUARD.md`](LOOPGUARD.md)（三层防治的完整记录与实测）。

> **后记（2026-12-14 11:00）**：上线后又抓到一次真实事件——同一会话 **89 轮**、
> prompt 每轮 **+581 token**、末 23 轮输出**逐字相同的 448 token**、`finish` 全是 `stop`。
> 这次不是截断，是**确定性不动点**：客户端把同一输入重发了 89 次。
> 三层防治已落地并实测，见 [LOOPGUARD.md](LOOPGUARD.md)。

---

## 1. 引擎其实自带三层反循环（默认一层都没开）

| 机制 | 默认 | 行为 |
|---|---|---|
| `reasoning_loop_recovery` | **false** | `"stop"` 结束回复；**`"recover"` 把 system 里 xhigh effort 句替换成 low，拼上已生成 token 续跑**（中途降档，不重来） |
| `repeat_stop_tokens` | **256** | 同一 token 连出 256 次即结束回复（`0` 关闭） |
| 请求级惩罚 | 无 | `repetition_penalty`（中性 1.0）、`frequency_penalty`、`presence_penalty`、`penalty_last_n`（默认 64）；另有 `min_p` |

**检测判据**（`serve/server_parts/base.py`）：

```
LOOP_CHECK_EVERY = 512      # 每 512 个输出 token 在干净解析边界看一眼
LOOP_COVERAGE    = 0.25     # 最近 2000 词里，被"12 词滑窗命中 ≥3 次"覆盖的比例
REPEAT_STOP_TOKENS = 256
```

另带**周期尾串检测**：连续周期性结尾（如超长数字串循环 11 位模式）直接判覆盖 1.0 —— 因为那种情况词数和 token run 都不会增长。

`recover` 触发时的日志（控制层，打到 journal，不在引擎日志文件里）：

```
[strata] repeated reasoning detected at 3418 tokens (coverage=0.412);
         resuming the same output with the low-effort instruction (reasoning_loop_recovery)
```

> **注意**：`recover` 要求 **system message 存在**（要替换里面的 effort 句子），
> 且只在 `parser.state == "reasoning"` 时生效 —— **它看不见工具调用参数里的重复**。

## 2. 实测：recover 一次都没触发

用例：逐位校验 / 三遍复核 / 周期小数（1/7 到 400 位）/ 120 位逐位复核 / 多模式工具（`edit_file` 四模式）/ 20 文件批量改。

| 组 | 配置 | recovery | budget 命中 | 结果 |
|---|---|---:|---:|---|
| A | 现状（temp 0.3 / xhigh / budget 1000） | 0 | — | 2/3 `finish=length`；工具用例吐 **14 次调用**后被截断 |
| B/B2 | + `recovery=recover`（B2 补 system message） | **0** | 3/3 | 无空回复；工具用例 **4 次调用**正常收尾 |
| C | + `frequency_penalty 0.3` / `repetition_penalty 1.05` / `penalty_last_n 128` | **0** | 2/3 | 无改善；工具用例反而 18 次调用被截断 |
| D | + `effort high` / `budget 3000` / `temp 0.7` / `top_p 0.8` | **0** | 2/3 | 思考更长（3153–3894 字符），无收益 |
| agent 模拟 | 工具持续报错 + "失败就重试别停" + `temp 0.95` + 无预算 | — | — | **3–4 轮收尾**，不是死循环 |

**怎么解读**：

- 模型**啰嗦但不重复**（覆盖率没到 0.25）→ `recover` 没有可抓的东西
- `budget 1000` 每一轮都命中 → 它本身就是**最有效的刹车**
- 温度 0.95 也没有把它推进死循环 → "调温度"不是这个病灶的解

## 3. 两个真病灶

### 3.1 截断冒充循环（最常见）

```
budget 1000 + 客户端 max_tokens 1024
  → 思考吃光 1024（预算被夹到 ≈0.75 × max_tokens = 768）
  → finish_reason=length，答案没出来
  → 客户端判失败 → 重试 → 又截断 → 看起来就是"无限循环"
```

**实测证据**：请求 `reasoning_budget_tokens=3000` + `max_tokens=3072`，服务端日志写的是
`thinking budget reached (2304 tokens)` —— **2304 = 0.75 × 3072**，预算被服务端按比例夹过。

| 配比 | 现象 |
|---|---|
| `max_tokens 1024` + `budget 1000` | 思考占满，答案 0 字，`finish=length` |
| `max_tokens 2048` + `budget 1000` | 答案约 700–1000 字，仍可能被切 |
| **`max_tokens ≥ 2048` + `budget 600–800`** | 思考收住、答案有空间 —— **推荐** |

### 3.2 多模式工具 → "提前收手"

`edit_file(mode=insert|replace|append|delete)` 这种**一个工具多套参数**的设计，
让 35B 级模型必须"先隐式分类模式、再回忆该模式的必填项"。实测表现**不是死循环，而是做不完**：

| 任务 | 无护栏 | 说明 |
|---|---:|---|
| 改 20 个文件（奇偶不同操作） | 1–4 次调用即停 | 剩余十几个文件没动 |
| 同上 + 工具持续报错 + 强制重试指令 | 3–4 轮收尾 | 也不循环，就是不干完 |

Agent 框架把"没干完"判成失败 → 重发同一轮 → 又停 → **外部看起来就是循环**。

## 4. 该在哪一层拦

| 层 | 动作 | 治什么 |
|---|---|---|
| **客户端 / agent** | `max_tokens ≥ 2048`，工具轮 `budget 600–800` | 截断冒充循环（收益最大，改动最小） |
| **工具设计** | 一工具一动作（`edit_insert` / `edit_replace` / `edit_append` / `edit_delete`），参数全 enum，单次暴露 ≤ 8 个 | 提前收手 / 模式振荡 |
| **采样** | `temp ≤ 0.8`；工具轮 `temp 0.7 / top_p 0.8 / min_p 0.02`；需要时 `frequency_penalty 0.2–0.4` + `penalty_last_n 128` | 高熵只换格式错率，换不来正确率 |
| **服务端** | `reasoning_loop_recovery: "recover"`（零成本兜底，本机已开） | 真出现思考段重复时能自愈 |
| **框架** | 重复检测（Magpie 那类）：同 tool + 同参 3 次即断 | 拦住外部重试放大 |

`recover` 与客户端护栏不冲突：前者管"模型自己绕圈"，后者管"框架反复重发"。**四层是叠加的，不是替代。**

## 5. 复现

```bash
export STRATA_API_KEY=...          # 或让脚本从 systemd unit 的 --api-key 读
export STRATA_UNIT=/etc/systemd/system/strata-qwen4-batch.service

# 诱发测试台：分组跑，指标含 finish / 生成 token / 延迟 / 日志里 recovery 与 budget 命中次数
python3 scripts/loopbench.py A '{"temperature":0.3,"reasoning_effort":"xhigh","reasoning_budget_tokens":1000}' tools
python3 scripts/loopbench.py B2 '{"temperature":0.3,"reasoning_effort":"xhigh","reasoning_budget_tokens":1000}' tools
python3 scripts/loopbench.py D  '{"temperature":0.7,"top_p":0.8,"reasoning_effort":"high","reasoning_budget_tokens":3000,"frequency_penalty":0.3}' tools

# 客户端护栏演示：同 tool + 同参第 3 次即中断
python3 scripts/loopguard.py          # 无护栏
python3 scripts/loopguard.py guard    # 有护栏
```

`loopbench` 的用例里有 6 个诱发器（逐位校验 / 三遍复核 / 周期小数 / 逐位复核 / 多模式工具 / 20 文件批量），
第 4 个参数可只跑指定序号，例如 `"3,4"`。

## 6. 一句话

> 小模型 agent 的"循环"，多数时候不是模型在绕圈，而是**接口在逼它重来**：
> 预算把答案切掉、工具让它分不清模式、框架把失败当重试信号。
> 先把 `max_tokens / budget` 的配比修对，再去拆工具——比调温度和加检测有用得多。
