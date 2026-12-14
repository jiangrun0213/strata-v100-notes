# 不动点循环：诊断与三层防治（2026-12-14）

## 0. 现象（OBSERVED，抓自 journal + 引擎日志）

```
同一会话连续 89 轮，prompt 从 136,323 涨到 203,348（每轮精确 +581）
最后 23 轮生成量全部 = 448 token，逐字相同
草稿接受 365/381、365/381、365/384、365/384、365/387 —— 几乎一致
结束原因全部 = stop（不是 length、不是 timeout）
每轮 ~5s 一次，读入新 token 仅 134（KV 复用 99.93%）
消耗：约 3.99 万 output token + 89 次 prefill
```

**判读**：输出 23 轮逐字相同 ⇒ 追加进上下文的内容也相同 ⇒ **客户端的重发没有改变输入**。
不是模型自激（实测模型遇错会停手，不会自己重复），是**客户端在确定性不动点上打转**。

## 1. 为什么引擎三层全瞎

| 机制 | 作用域 | 为什么没拦住 |
|---|---|---|
| `reasoning_loop_recovery` | 单次请求的 reasoning 段，覆盖率 ≥0.25 | 循环跨请求；每轮思考干净，无重复推演 |
| `repeat_stop_tokens=256` | 单次回复内连续 256 同 token | 每轮只 448 token 且是新请求 |
| `reasoning_budget_tokens=1000` | 单次请求思考上限 | 没吃满（总生成 448） |

**结论：这类循环必须在"跨请求"层解决。**

## 2. 第 1 层：客户端重试协议（参考实现 `tools/agent_retry.py`）

规则：
1. **重试前必须改变输入** —— 同 `messages` 哈希禁止重发（89 轮的成因就是这条缺失）
2. 连续 3 次无进展（同输出或同失败）→ 升级：回滚 checkpoint / 缩小任务 / 抛 `RetryExhausted`
3. 上下文估算 >200K token → 强制回滚，不再追加

演示（永远判不合格的校验器）：

| 策略 | 结果 |
|---|---|
| 裸重试（现状） | 10 次上限打满仍未收敛 |
| 带协议 | **第 4 次调用后升级**，不再无限 |

## 3. 第 2 层：错误信息可行动（已实测有效）

| 错误文本 | 模型行为 |
|---|---|
| `EACCES 权限不足，修改失败` | **1 次调用就放弃** |
| `EACCES：f1.c 是只读文件。可选：①chmod +w ②改写到 f1.c.new ③跳过。请换一种做法` | **3 次调用，3 个不同动作**（换招） |

> 35B 级模型遇到"裸错误"的行为是**停手**，不是思考。给可选项，它就会换路。

## 4. 第 3 层：网关护栏（已上线）

文件：`/opt/gateway/loopguard_gw.py`（127 行）+ `gateway.py` 接线（`.bak-preloopguard` 可回滚）

**判据**（两条同时成立才判，避免误杀）：
1. 同一会话指纹（首条 user 消息 sha256 前 16）下，连续 K 次响应**内容签名相同**
2. 这 K 次的 `completion_tokens` 也相同

命中 → 该会话熔断，后续请求 `409 looping_session`，冷却期过后自动解锁。

环境变量（写 `/etc/systemd/system/gateway.service.d/` 或 EnvironmentFile）：

| 变量 | 默认 | 说明 |
|---|---|---|
| `LOOPGUARD_MODE` | `block` | `block` / `warn`（只记日志）/ `off` |
| `LOOPGUARD_K` | `3` | 连续几次相同判熔断 |
| `LOOPGUARD_COOLDOWN` | `300` | 熔断秒数 |
| `LOOPGUARD_MAXBUF` | `262144` | 流式缓存上限（签名用） |

**实测（非流式 + 流式各一组）**：

| 请求 | 结果 |
|---|---|
| 同问题 1–3 次 | `200` |
| 第 4、5 次 | **`409` 检测到重复轮次** |
| 换完全不同的问题 | `200`（不误杀） |
| 熔断期内再发原问题 | `409`（冷却未过） |
| 流式（`stream=true`）同问题 | 第 4 次同样 `409` |

日志/计数：

```
[loopguard] TRIP session=202f83fe9ed4ace4 连续 3 次相同响应 (tokens=48) -> 熔断 300s
/gw/stats → {"total": 12, "rejected_loop": 5}
```

## 5. 运维注意

- 熔断状态在**内存里**：重启网关即清空；不重启则等 `LOOPGUARD_COOLDOWN`
- **误杀场景**：合法的"同问题重复跑"（回归测试、benchmark）会被拦。对策：`LOOPGUARD_K=5`，或测试时 `LOOPGUARD_MODE=warn`
- 会话指纹基于**首条 user 消息**：同一批次不同问题的测试不会互撞
- 只拦受限路径（`/v1/chat/completions` 等），`/v1/models`、`/health` 不受影响

## 6. 回滚

```bash
cp /opt/gateway/gateway.py.bak-preloopguard /opt/gateway/gateway.py
systemctl restart gateway
```

或只关护栏（不动代码）：`LOOPGUARD_MODE=off` + `systemctl restart gateway`。

## 7. 一句话

> 89 轮不是模型的锅，是**客户端把"同一输入"重发了 89 次**。
> 三层分别堵住：客户端不许原样重发（1）、工具错误要给可选项（2）、网关强制熔断（3）。
