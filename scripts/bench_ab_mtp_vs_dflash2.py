#!/usr/bin/env python3
"""MTP vs DFlash2 A/B 基准 —— Strata OpenAI 兼容端点，单卡 V100 口径。

用法:
    export STRATA_API_KEY=...                      # 必填，从 config.json 的 api_key 取
    python3 bench_ab_mtp_vs_dflash2.py --base http://127.0.0.1:18451/v1 \
        --model qwen4-35b-a3b-gsq-rco-uncensored --label dflash2

设计要点（与仓库 README 的 A/B 表同口径）:
  - 客户端 wall-clock 计时，token 数取响应 usage.completion_tokens（规避流式 chunk 干扰）
  - 每场景 3 次取中位，long 档 2048 输出取 2 次
  - 不做 warmup 剔除（首跑含 CUDA graph 捕获，属真实体验）；需要热口径时加 --warmup
  - 只依赖标准库，无 requests/numpy
"""
import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

SCENES = [
    ("short", "用一句话解释什么是 MoE 稀疏专家模型。", 512, 3),
    ("code", "写一个 Python 函数，合并区间列表，输入 [[1,3],[2,6],[8,10]]，返回 [[1,6],[8,10]]。", 512, 3),
    ("chat", "解释一下取证里为什么要先做镜像分块哈希，再讲 E01 和 E00 的区别。", 512, 3),
    ("long", "详细解释电子物证取证中镜像分块哈希的作用，以及不稳定扇区的处理方式。", 2048, 2),
]


def chat(base, model, key, prompt, max_tokens, timeout=900):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    return time.perf_counter() - t0, payload.get("usage", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18451/v1", help="OpenAI 兼容 base URL")
    ap.add_argument("--model", default="qwen4-35b-a3b-gsq-rco-uncensored")
    ap.add_argument("--label", default="run", help="本次跑的标注（mtp / dflash2）")
    ap.add_argument("--warmup", action="store_true", help="先跑一次短请求热身并从统计中排除")
    args = ap.parse_args()

    key = os.environ.get("STRATA_API_KEY")
    if not key:
        print("[FAIL] 请先 export STRATA_API_KEY=...（取自 config.json 的 api_key）", file=sys.stderr)
        return 1

    # 健康检查（不强制失败，便于对照不同版本）
    try:
        with urllib.request.urlopen(args.base.rstrip("/").rsplit("/v1", 1)[0] + "/health", timeout=10) as r:
            print("health:", r.read().decode()[:220])
    except Exception as e:  # noqa: BLE001
        print("health 读取失败（继续）:", e)

    if args.warmup:
        try:
            chat(args.base, args.model, key, SCENES[0][1], 64)
            print("warmup: done")
        except Exception as e:  # noqa: BLE001
            print("warmup 失败（继续）:", e)

    summary = {}
    all_speeds = []
    for label, prompt, max_tokens, runs in SCENES:
        speeds = []
        for i in range(runs):
            try:
                dt, usage = chat(args.base, args.model, key, prompt, max_tokens)
            except urllib.error.HTTPError as e:
                print("  [%s] run%d HTTP %s: %s" % (label, i + 1, e.code, e.read()[:200]))
                continue
            ct = usage.get("completion_tokens", 0)
            pt = usage.get("prompt_tokens", 0)
            if not ct:
                print("  [%s] run%d usage=%s" % (label, i + 1, usage))
                continue
            tok_s = ct / dt
            speeds.append(tok_s)
            print("  [%s] run%d: wall=%.2fs prompt=%d completion=%d -> %.1f tok/s"
                  % (label, i + 1, dt, pt, ct, tok_s))
        if speeds:
            med = statistics.median(speeds)
            summary[label] = med
            all_speeds.extend(speeds)
            print("  [%s] median=%.1f mean=%.1f n=%d" % (label, med, statistics.mean(speeds), len(speeds)))

    print("\n=== summary (%s) ===" % args.label)
    for label, med in summary.items():
        print("  %-6s %6.1f tok/s" % (label, med))
    if all_speeds:
        print("  overall median=%.1f  min=%.1f  max=%.1f  n=%d"
              % (statistics.median(all_speeds), min(all_speeds), max(all_speeds), len(all_speeds)))

    out = os.path.join("results", "ab-%s-%s.json" % (args.label, time.strftime("%Y%m%d-%H%M%S")))
    os.makedirs("results", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"label": args.label, "base": args.base, "model": args.model,
                   "median": summary, "raw": all_speeds}, fh, indent=2, ensure_ascii=False)
    print("  raw ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
