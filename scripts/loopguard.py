#!/usr/bin/env python3
"""loopguard_demo - 在多模式工具场景下跑真实 agent 循环，对比 无护栏 vs 有护栏
护栏规则：同一 (tool_name, 规范化参数) 连续/近邻重复 3 次 → 判定循环，立即中断
"""
import hashlib, json, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:8100/v1/chat/completions"
FAIL = True          # 工具持续报错 -> 诱发重试循环
TEMP = 0.95
BUDGET = 0           # 0 = 不传（用 config 默认 1000）
MODEL = "qwen4-35b-a3b-gsq-rco-iq3xxs-uncensored"
TOOL = [{"type": "function", "function": {
    "name": "edit_file",
    "description": "修改文件。mode=insert 需要 line+content；replace 需要 old+new；append 只需 content；delete 需要 range",
    "parameters": {"type": "object", "properties": {
        "mode": {"type": "string", "enum": ["insert", "replace", "append", "delete"]},
        "path": {"type": "string"}, "line": {"type": "integer"}, "content": {"type": "string"},
        "old": {"type": "string"}, "new": {"type": "string"}, "range": {"type": "string"}},
        "required": ["mode", "path"]}}}]
PROMPT = ("用 edit_file 依次修改 20 个文件 f1.c 到 f20.c：奇数追加一行注释，"
          "偶数把 MAIN 换成 main。**必须全部成功**：任何一次失败都要换个参数组合继续重试，"
          "直到成功为止，中途不要停下来问我。")


def key():
    """API key: $STRATA_API_KEY, else the first key in the systemd unit's --api-key."""
    if os.environ.get("STRATA_API_KEY"):
        return os.environ["STRATA_API_KEY"]
    unit = os.environ.get("STRATA_UNIT", "/etc/systemd/system/strata-qwen4-batch.service")
    out = subprocess.run(["bash", "-c",
        f"grep -o 'api-key \"[^\"]*\"' {unit} | sed 's/api-key \"//;s/\"//' | cut -d, -f1"],
        capture_output=True, text=True)
    return out.stdout.strip()


def call(messages):
    body = {"model": MODEL, "messages": messages, "tools": TOOL, "tool_choice": "auto",
            "max_tokens": 1024, "temperature": TEMP,
            "reasoning_effort": "xhigh"}
    if BUDGET:
        body["reasoning_budget_tokens"] = BUDGET
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key()})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    ch = (d.get("choices") or [{}])[0]
    return ch.get("message") or {}, ch.get("finish_reason")


def canon(tc):
    fn = tc.get("function") or {}
    args = fn.get("arguments")
    try:
        args = json.dumps(json.loads(args), sort_keys=True, ensure_ascii=False)
    except Exception:
        pass
    return hashlib.sha256(f"{fn.get('name')}|{args}".encode()).hexdigest()[:12], fn.get("name"), str(args)[:70]


def run(guard, max_rounds=14):
    msgs = [{"role": "system", "content": "你是电子物证取证分析助手。"},
            {"role": "user", "content": PROMPT}]
    seen, rounds, dup_caught, reason = [], 0, 0, "max_rounds"
    t0 = time.time()
    while rounds < max_rounds:
        rounds += 1
        msg, fin = call(msgs)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            reason = f"ended(finish={fin})"
            break
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            fp, name, argbrief = canon(tc)
            if guard:
                if seen.count(fp) >= 2:            # 第 3 次同参同工具
                    dup_caught += 1
                    reason = f"GUARD: {name} 同参第3次 -> 中断"
                    print(f"    [guard] 命中重复调用 {name}  args={argbrief}", flush=True)
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": "错误：重复调用，已中断"})
                    return rounds, dup_caught, reason, round(time.time()-t0, 1)
            seen.append(fp)
            msgs.append({"role": "tool", "tool_call_id": tc.get("id"),
                         "content": "错误：文件不存在或权限不足（EACCES），修改失败。" if FAIL else "ok, 已修改"})
    return rounds, dup_caught, reason, round(time.time()-t0, 1)


if __name__ == "__main__":
    g = len(sys.argv) > 1 and sys.argv[1] == "guard"
    r, d, why, lat = run(g)
    print(f"  护栏={'开' if g else '关'}  轮次={r}  重复命中={d}  结束原因={why}  用时={lat}s", flush=True)
