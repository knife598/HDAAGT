#!/usr/bin/env bash
# 把 SinD v2.0 全部场景转成 HDAAGT 24 列 CSV，合并成一份，并打印米制归一化参数。
#
# 用法（在 HADDAGT 项目根目录运行）：
#   SIND_V2_DATA=/home/ky1/sjkx/data/SinD_v2/SinD_v2.0.1_CSV_Dataset/Data bash tools/prepare_sind_v2_full.sh
#
# 可调环境变量：
#   SIND_V2_DATA         SinD Data 目录（自动探测几个常见路径）
#   SIND_V2_OUT          每段转换后 CSV 的输出目录
#   SIND_V2_MERGE_OUT    合并后的 CSV 路径
#   SIND_AGENT_TYPES     保留的车辆类型（默认 car,truck,bus,motorcycle）
set -euo pipefail

DATA_ROOT="${SIND_V2_DATA:-}"
if [ -z "$DATA_ROOT" ]; then
  for cand in \
    /home/ky1/sjkx/data/SinD_v2 \
    /home/ky1/sjkx/data/SinD_v2/Data \
    /home/ky1/sjkx/data/SinD_v2/SinD_v2.0.1_CSV_Dataset/Data \
    /home/ky1/sjkx/data/SinD_v2.0.1_CSV_Dataset/Data ; do
    if [ -d "$cand" ]; then DATA_ROOT="$cand"; break; fi
  done
fi
[ -n "$DATA_ROOT" ] || { echo "找不到 Data 目录，请用 SIND_V2_DATA=... 指定"; exit 1; }

OUT_DIR="${SIND_V2_OUT:-/home/ky1/sjkx/data/sind_v2_kin}"
MERGE_OUT="${SIND_V2_MERGE_OUT:-/home/ky1/sjkx/data/SinD_v2_full_merged.csv}"
SCENELET_LEN="${SIND_V2_SCENELET_LEN:-100}"
AGENT_TYPES="${SIND_AGENT_TYPES:-car,truck,bus,motorcycle}"

echo "DATA_ROOT   = $DATA_ROOT"
echo "OUT_DIR     = $OUT_DIR"
echo "MERGE_OUT   = $MERGE_OUT"
echo "AGENT_TYPES = $AGENT_TYPES"

mkdir -p "$OUT_DIR"

INPUTS=()
N_CONVERTED=0
N_SKIPPED=0

for scene_dir in "$DATA_ROOT"/*/*; do
  [ -d "$scene_dir" ] || continue
  veh="$scene_dir/Veh_smoothed_tracks.csv"
  [ -f "$veh" ] || continue

  city="$(basename "$(dirname "$scene_dir")")"
  scene="$(basename "$scene_dir")"
  out="$OUT_DIR/${city}__${scene}.csv"

  if [ -f "$out" ] && [ -f "${out%.csv}.meta.json" ]; then
    echo "skip (exists): $city/$scene"
    N_SKIPPED=$((N_SKIPPED+1))
    INPUTS+=("$out")
    continue
  fi

  # 交通灯文件可能叫 TrafficLight_*.csv 或 Traffic_Lights.csv，自动找
  traffic="$(find "$scene_dir" -maxdepth 1 -type f -name '*Traffic*' | head -1 || true)"

  # 天津(8 个通用灯) 与 重庆 IR/R(8 个车辆灯) 都取 2,4,6,8（每对取一个）
  # 重庆 NR(4 灯)、长春(2 灯)、西安(2 灯) 用自动（本身 ≤4）
  case "$city" in
    tianjin|Chongqing_IR|Chongqing_R)
      LIGHT_ARGS="--light-ids 2,4,6,8"
      ;;
    *)
      LIGHT_ARGS=""
      ;;
  esac

  echo "convert: $city/$scene  (traffic=${traffic:-NONE})"
  if [ -n "$traffic" ]; then
    python tools/convert_sind_to_hdaagt.py \
      --vehicle "$veh" --traffic "$traffic" $LIGHT_ARGS \
      --agent-types "$AGENT_TYPES" --out "$out"
  else
    python tools/convert_sind_to_hdaagt.py \
      --vehicle "$veh" $LIGHT_ARGS \
      --agent-types "$AGENT_TYPES" --out "$out"
  fi

  N_CONVERTED=$((N_CONVERTED+1))
  INPUTS+=("$out")
done

if [ "${#INPUTS[@]}" -eq 0 ]; then
  echo "没有找到任何场景（Veh_smoothed_tracks.csv），请检查 DATA_ROOT"; exit 1
fi

echo "转换完成：新转 $N_CONVERTED 段，复用 $N_SKIPPED 段，共 ${#INPUTS[@]} 段"

python tools/merge_sind_recordings.py \
  --inputs "$(IFS=,; echo "${INPUTS[*]}")" \
  --out "$MERGE_OUT" \
  --scenelet-len "$SCENELET_LEN"

echo "======== 米制归一化参数（填进 config 的 centre / coord_scale） ========"
python tools/compute_meter_norm.py --csv "$MERGE_OUT"
