#!/usr/bin/env bash
# pack_dflash2.sh — 把 RadixArk/Qwen4-35B-A3B-Dflash2 的 safetensors 打包成 Strata 引擎的 .pack
#
# 用法:
#   ./pack_dflash2.sh <model.safetensors> <config.json> <out.pack> [--bf16]
#
# 默认 Q4_0（矩阵 + selector codebook 都压），体积 222.7 MB / 81 tensors；
# 加 --bf16 则不压 selector（约多 174 MiB，见引擎日志 "selector codebooks"）。
#
# 前置:
#   - Strata 安装目录（含 control/tools/dflash2_pack.py）
#   - control 自带 python（numpy 即可，无需 torch）：<STRATA>/control/python/bin/python3.12
set -euo pipefail

STRATA_DIR="${STRATA_DIR:-/opt/strata}"
PY="${STRATA_DIR}/control/python/bin/python3.12"
PACKER="${STRATA_DIR}/control/tools/dflash2_pack.py"

if [ $# -lt 3 ]; then
    sed -n '2,12p' "$0"
    exit 1
fi

SRC_SAFETENSORS="$1"
SRC_CONFIG="$2"
OUT_PACK="$3"
MODE="${4:-}"

[ -f "$SRC_SAFETENSORS" ] || { echo "[FAIL] 找不到 $SRC_SAFETENSORS" >&2; exit 1; }
[ -f "$SRC_CONFIG" ]      || { echo "[FAIL] 找不到 $SRC_CONFIG" >&2; exit 1; }
[ -x "$PY" ]              || { echo "[FAIL] 找不到 $PY（用 STRATA_DIR 指定 Strata 根目录）" >&2; exit 1; }
[ -f "$PACKER" ]          || { echo "[FAIL] 找不到 $PACKER" >&2; exit 1; }

echo "[*] source : $SRC_SAFETENSORS ($(stat -c '%s' "$SRC_SAFETENSORS") bytes)"
if [ "$MODE" = "--bf16" ]; then
    echo "[*] mode   : bf16 selector (bigger, slower to load)"
    "$PY" "$PACKER" "$SRC_SAFETENSORS" "$SRC_CONFIG" "$OUT_PACK"
else
    echo "[*] mode   : q4_0 + q4_0-selector (default)"
    "$PY" "$PACKER" "$SRC_SAFETENSORS" "$SRC_CONFIG" "$OUT_PACK" --q4_0 --q4_0-selector
fi

echo "[ok] pack   : $OUT_PACK ($(stat -c '%s' "$OUT_PACK") bytes)"
sha256sum "$OUT_PACK"
echo
echo "[next] 在 config.json 的 args 里加入（详见 dflash2-sm70/README.md 第 3 节）:"
echo "  --draft dflash2 --draft-model $OUT_PACK \\"
echo "  --draft-tap block-input --draft-fallback none \\"
echo "  --draft-conf 0.35 --draft-cap 6 --spec 6"
