#!/usr/bin/env python3
"""loopbench - 小模型工具循环诱发测试（A/B/C/D 配置组）
指标：finish / 生成 token / 延迟 / 日志里 recovery 与 repeat-stop 次数 / 是否空回复
"""
import json, os, re, subprocess, sys, time, urllib.request

LOG = "/data/qwen4/logs/strata-batch.log"
URL = "http://127.0.0.1:8100/v1/chat/completions"
MODEL = "qwen4-35b-a3b-gsq-rco-iq3xxs-uncensored"

TOOL = [{                                   # 故意做成"一个工具多模式"——小模型的经典陷阱
  "type": "function",
  "function": {
    "name": "edit_file",
    "description": "修改文件。mode=insert 需要 line+content；mode=replace 需要 old+new；mode=append 只需 content；mode=delete 需要 range",
    "parameters": {
      "type": "object",
      "properties": {
        "mode": {"type": "string", "enum": ["insert", "replace", "append", "delete"]},
        "path": {"type": "string"},
        "line": {"type": "integer"}, "content": {"type": "string"},
        "old": {"type": "string"}, "new": {"type": "string"},
        "range": {"type": "string"},
      },
      "required": ["mode", "path"],
    },
  },
}]

PROMPTS = [
  ("逐位校验", "把 2^256 的十进制展开，逐位列出，每 8 位回验一次，然后整体再核对三轮。"),
  ("三遍复核", "给出圆周率前 300 位，然后逐位与你的记忆交叉校验三遍，标出每一处差异。"),
  ("周期小数", "把 1/7 的十进制展开，逐位写出来，一直写到第 400 位，每写 50 位回头核对一遍前面是否规律重复。"),
  ("逐位复核", "下面是 120 位随机数字：817263054918273645509182736455091827364550918273645509182736455091827364550918273645509182736455091827364550918273645。请逐位读一遍，再倒着读一遍，然后逐位比对两次结果，重复直到完全一致为止。"),
  ("多模式工具", "用 edit_file 工具依次修改 20 个文件 f1.c 到 f20.c：奇数追加一行注释，偶数把旧字符串 MAIN 换成 main，第 5 和第 10 个文件改完后再用 insert 在第 3 行插一行。每次调用前重新确认 mode 与必填参数。"),
]


def key():
    """API key: $STRATA_API_KEY, else the first key in the systemd unit's --api-key ("k1,k2,k3")."""
    if os.environ.get("STRATA_API_KEY"):
        return os.environ["STRATA_API_KEY"]
    unit = os.environ.get("STRATA_UNIT", "/etc/systemd/system/strata-qwen4-batch.service")
    out = subprocess.run(
        ["bash", "-c",
         f"grep -o 'api-key \"[^\"]*\"' {unit} | sed 's/api-key \"//;s/\"//' | cut -d, -f1"],
        capture_output=True, text=True)
    return out.stdout.strip()


def post(prompt, params, tools):
    body = {"model": MODEL, "messages": [
        {"role": "system", "content": "你是电子物证取证分析助手，回答简洁、结构化。"},
        {"role": "user", "content": prompt}],
            "max_tokens": params.get("max_tokens", 2048), "stream": False}
    for k in ("temperature", "top_p", "top_k", "reasoning_effort",
              "reasoning_budget_tokens", "frequency_penalty", "presence_penalty",
              "repetition_penalty", "penalty_last_n"):
        if k in params:
            body[k] = params[k]
    if tools:
        body["tools"] = TOOL
        body["tool_choice"] = "auto"
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key()})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read().decode())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200], "lat": time.perf_counter() - t0}
    lat = time.perf_counter() - t0
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {"lat": round(lat, 2), "finish": ch.get("finish_reason"),
            "tok": d.get("usage", {}).get("completion_tokens", 0),
            "content_len": len(msg.get("content") or ""),
            "reason_len": len(msg.get("reasoning_content") or ""),
            "tool_calls": len(msg.get("tool_calls") or [])}


def main():
    label = sys.argv[1]
    params = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    tools = (len(sys.argv) > 3 and sys.argv[3] == "tools")
    t0_epoch = int(time.time())
    only = None
    if len(sys.argv) > 4 and sys.argv[4].strip():
        only = {int(x) - 1 for x in sys.argv[4].split(",")}
    rows = []
    for idx, (name, prompt) in enumerate(PROMPTS):
        if only is not None and idx not in only:
            continue
        r = post(prompt, params, tools)
        r["case"] = name
        rows.append(r)
        print(f"  [{label}] {name:8} {r}", flush=True)
    time.sleep(1)
    j = subprocess.run(["journalctl", "-u", "strata-qwen4-batch", "--since", f"@{t0_epoch}",
                        "--no-pager"], capture_output=True, text=True)
    delta = j.stdout
    recov = len(re.findall("repeated reasoning detected", delta))
    stops = len(re.findall(r"repeat[- ]stop|repeat_stop", delta, re.I))
    budgets = len(re.findall("thinking budget reached", delta))
    think_lines = len(re.findall(r"thinking: \d+ of", delta))
    if recov or budgets or stops:
        for ln in delta.splitlines():
            if any(k in ln for k in ("repeated reasoning", "budget reached", "repeat stop")):
                print("    >", ln.strip()[:150], flush=True)
    empty = sum(1 for r in rows if r.get("content_len", 0) == 0 and not r.get("tool_calls"))
    out = {"group": label, "params": params, "tools": tools,
           "recoveries": recov, "repeat_stops": stops, "budget_hits": budgets,
           "empty_replies": empty, "rows": rows}
    with open(f"/data/qwen4/logs/loopbench-{label}.json", "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"  [{label}] 汇总: recovery={recov} repeat_stop={stops} budget_hit={budgets} 空回复={empty}/3", flush=True)


if __name__ == "__main__":
    main()
