#!/usr/bin/env python3
"""agent_retry - 客户端重试协议参考实现（第 1 层）

规则（针对"不动点循环"：同输入 → 同输出 → 客户端原样重发）：
  1. 重试前必须改变输入：把失败原因写进对话，且**禁止**发送与上次完全相同的 messages
  2. 连续 N 次无进展 → 升级：回滚到最近 checkpoint / 缩小任务 / 抛 RetryExhausted
  3. 上下文超过阈值（默认 200K token）→ 强制回滚，不再追加
"""
import hashlib
import json
import time

MAX_NO_PROGRESS = 3          # 连续无进展几次就升级
MAX_CONTEXT_TOKENS = 200_000


class RetryExhausted(Exception):
    pass


def _h(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _est_tokens(messages) -> int:
    """粗估：中文 ~1.5 字符/token，英文 ~4 字符/token，取保守 2"""
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    return chars // 2


class GuardedAgent:
    def __init__(self, chat_fn, checkpoint=None):
        self.chat = chat_fn                      # fn(messages, **kw) -> (reply, ok: bool, reason: str)
        self.checkpoint = checkpoint              # 最近一次"进展"时的 messages 快照
        self.last_req_hash = None
        self.last_resp_hash = None
        self.no_progress = 0
        self.history = []                         # [(req_hash, resp_hash, ok)]

    def step(self, messages, **kw):
        req_h = _h(messages)
        if req_h == self.last_req_hash:
            # 规则 1：同输入禁止重发（这就是 89 轮的成因）
            raise RetryExhausted(
                "拒绝对相同输入重发（上次输出已被判定无效）。必须改变输入："
                "①把失败原因写进对话 ②换 seed ③缩小任务")

        if _est_tokens(messages) > MAX_CONTEXT_TOKENS:
            if self.checkpoint is None:
                raise RetryExhausted(f"上下文估算超过 {MAX_CONTEXT_TOKENS} token 且无 checkpoint 可回滚")
            messages = list(self.checkpoint)     # 规则 3：回滚
            req_h = _h(messages)

        reply, ok, reason = self.chat(messages, **kw)
        resp_h = _h(reply)
        self.history.append((req_h, resp_h, ok))

        if ok:
            self.no_progress = 0
            self.checkpoint = list(messages) + [{"role": "assistant", "content": reply}]
            self.last_req_hash, self.last_resp_hash = req_h, resp_h
            return reply

        # 失败：判断是否"同输出"
        same_out = (resp_h == self.last_resp_hash)
        self.no_progress = self.no_progress + 1 if same_out else 1
        self.last_req_hash, self.last_resp_hash = req_h, resp_h

        if self.no_progress >= MAX_NO_PROGRESS:
            if self.checkpoint is not None:
                self.checkpoint = None           # 连 checkpoint 也救不了，交给上层
            raise RetryExhausted(
                f"连续 {self.no_progress} 次无进展（{reason}）。请回滚上下文、缩小任务或换模型")

        # 规则 1 的执行：把失败原因注入，保证下次输入不同
        nudge = {"role": "user",
                 "content": f"【系统】你上一次的回答被拒绝：{reason}。"
                            f"不要重复上一次的做法，换一个思路或换一种调用方式。"}
        return self.step(messages + [nudge], **kw)


if __name__ == "__main__":
    # 演示：一个永远判"不合格"的校验器，比较 裸重试 vs 协议
    calls = {"n": 0}

    def fake_chat(messages, **_):
        calls["n"] += 1
        # 模拟"同输入→同输出"的确定性模型：返回值只取决于最后一条 user 内容
        last_user = [m for m in messages if m.get("role") == "user"][-1]["content"]
        return f"固定答案#{hash(last_user) % 1000}", False, "缺少字段 tool_calls"

    print("=== 裸重试（等同现状：原样重发）===")
    msgs = [{"role": "user", "content": "改 f1.c"}]
    n = 0
    for _ in range(10):
        reply, ok, reason = fake_chat(msgs)
        n += 1
        if ok: break
        msgs.append({"role": "assistant", "content": reply})   # 原样追加，输入其实"换了"但语义没变
    print(f"  10 次上限内未收敛，调用 {n} 次（这就是烧到 203K 的那种）")

    print("\n=== 用协议 ===")
    calls["n"] = 0
    g = GuardedAgent(fake_chat)
    try:
        g.step([{"role": "user", "content": "改 f1.c"}])
    except RetryExhausted as e:
        print(f"  第 {calls['n']} 次调用后升级: {e}")
        print(f"  实际用了 {calls['n']} 次，而不是无限")
