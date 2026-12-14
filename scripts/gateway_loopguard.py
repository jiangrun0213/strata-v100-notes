"""loopguard_gw - 网关层"不动点循环"护栏

症状（2026-12-14 实测）：客户端在**同一条会话**上，prompt 每轮固定 +581 token、
模型每轮输出逐字相同的 448 token、结束原因全是 stop —— 连续 89 轮，prompt 烧到 203K。

判据（两条同时成立才判，避免误杀正常重试）：
  1. 同一会话指纹下，连续 K 次响应的**内容签名相同**（去掉 id/created 等易变字段）
  2. 这 K 次的 completion_tokens 也相同

命中后该会话进入"熔断"：后续请求直接 409，直到 LOOPGUARD_COOLDOWN 秒无请求后自动解锁。

环境变量：
  LOOPGUARD_MODE   block(default) | warn | off
  LOOPGUARD_K      连续相同次数阈值，默认 3
  LOOPGUARD_COOLDOWN  熔断时长（秒），默认 300
  LOOPGUARD_MAXBUF  流式响应最多缓存多少字节用于签名，默认 262144
"""
import hashlib
import json
import os
import time

MODE = os.environ.get("LOOPGUARD_MODE", "block").lower()
K = int(os.environ.get("LOOPGUARD_K", "3"))
COOLDOWN = float(os.environ.get("LOOPGUARD_COOLDOWN", "300"))
MAXBUF = int(os.environ.get("LOOPGUARD_MAXBUF", "262144"))

_hist: dict[str, list[tuple[str, int]]] = {}   # fp -> [(sig, completion_tokens), ...]
_tripped: dict[str, float] = {}                # fp -> 触发时刻
stats = {"observed": 0, "tripped": 0, "blocked": 0, "warned": 0}


def blocked(fp: str | None) -> bool:
    """该会话是否处于熔断期（真则拒绝服务）。"""
    if MODE == "off" or not fp:
        return False
    t = _tripped.get(fp)
    if t is None:
        return False
    if time.monotonic() - t > COOLDOWN:
        _tripped.pop(fp, None)
        _hist.pop(fp, None)
        return False
    if MODE == "block":
        stats["blocked"] += 1
        return True
    return False


def _signature(raw: bytes, stream: bool) -> tuple[str | None, int]:
    """从响应体提取 (内容签名, completion_tokens)。流式只尽力而为。"""
    if not raw:
        return None, -1
    if not stream:
        try:
            d = json.loads(raw)
        except Exception:
            return None, -1
        ch = (d.get("choices") or [{}])[0] if isinstance(d.get("choices"), list) else {}
        msg = ch.get("message") or {}
        parts = [msg.get("content") or "", msg.get("reasoning_content") or ""]
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            parts.append(f"{fn.get('name')}|{fn.get('arguments')}")
        toks = (d.get("usage") or {}).get("completion_tokens", -1)
        if not any(parts):
            return None, toks
        return hashlib.sha256("\x00".join(parts).encode("utf-8", "ignore")).hexdigest()[:16], toks

    # 流式：拼 SSE 里 delta 的 content/reasoning/tool_calls 文本
    buf, toks = [], -1
    for line in raw.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload in (b"[DONE]", b""):
            continue
        try:
            d = json.loads(payload)
        except Exception:
            continue
        if isinstance(d.get("usage"), dict):
            toks = d["usage"].get("completion_tokens", toks)
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            for k in ("content", "reasoning_content"):
                v = delta.get(k)
                if isinstance(v, str):
                    buf.append(v)
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function") or {}
                buf.append(str(fn.get("name") or "") + str(fn.get("arguments") or ""))
    if not buf:
        return None, toks
    return hashlib.sha256("".join(buf).encode("utf-8", "ignore")).hexdigest()[:16], toks


def observe(fp: str | None, raw: bytes, stream: bool) -> tuple[bool, int]:
    """记录一次响应。返回 (是否本轮触发熔断, 连续相同次数)。"""
    if MODE == "off" or not fp or not raw:
        return False, 0
    sig, toks = _signature(raw, stream)
    if sig is None:
        return False, 0
    stats["observed"] += 1
    h = _hist.setdefault(fp, [])
    h.append((sig, toks))
    if len(h) > K:
        del h[:-K]
    run = 1
    for i in range(len(h) - 1, 0, -1):
        if h[i] == h[i - 1]:
            run += 1
        else:
            break
    if run < K:
        return False, run
    if MODE == "warn":
        stats["warned"] += 1
        print(f"[loopguard] WARN session={fp} 连续 {run} 次相同响应 (tokens={toks})",
              flush=True)
        return False, run
    stats["tripped"] += 1
    _tripped[fp] = time.monotonic()
    print(f"[loopguard] TRIP session={fp} 连续 {run} 次相同响应 (tokens={toks}) -> "
          f"熔断 {int(COOLDOWN)}s", flush=True)
    return True, run
