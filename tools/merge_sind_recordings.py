"""Merge several converted SinD recordings into one scenelet-aligned CSV.

每个输入是 convert_sind_to_hdaagt.py 的产物：24 列无表头 CSV + 同目录的
``.meta.json``（含 ``x_grid_to_m`` / ``y_grid_to_m`` 仿射）。拼接器会：

    * 把每段截断到 ``scenelet_len`` 的整数倍，保证一个 scenelet 不跨两段录制；
    * 紧凑偏移 frame_id（不产生空档）并偏移 track_id（全局唯一）；
    * 把每段的 grid->meter 仿射写进侧车 JSON，而不是塞进 CSV 列。

输出：``<out>``（合并 CSV，24 列、无表头）和 ``<out>.meta.json``（逐段仿射）。
``--scenelet-len`` 必须和 config 里的 ``sl + future + sn*sw`` 一致（默认 100）。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


HEADERS = [
    "Frame", "ID", "BBx", "BBy", "W", "L", "Cls",
    "Tr1", "Tr2", "Tr3", "Tr4", "Zone", "Xreal", "Yreal",
    "vx", "vy", "ax", "ay", "v_lon", "v_lat", "a_lon", "a_lat",
    "yaw_rad", "heading_rad",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True,
                        help="逗号分隔的已转换 CSV 路径，例如 a.csv,b.csv")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenelet-len", type=int, default=100)
    return parser.parse_args()


def read_meta(csv_path: Path) -> dict:
    meta_path = csv_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"缺少 {meta_path}（请先用 convert_sind_to_hdaagt.py 生成）")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    inputs = [Path(x.strip()) for x in args.inputs.split(",") if x.strip()]
    if not inputs:
        raise SystemExit("--inputs 不能为空")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    frame_cursor = 0
    max_track_global = -1
    recordings = []

    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for path in inputs:
            meta = read_meta(path)
            rows = list(csv.reader(path.open(newline="", encoding="utf-8")))
            if not rows:
                continue

            min_frame = min(int(float(r[0])) for r in rows)
            max_frame = max(int(float(r[0])) for r in rows)
            n_frames = max_frame - min_frame + 1
            kept = (n_frames // args.scenelet_len) * args.scenelet_len
            if kept <= 0:
                raise SystemExit(f"{path} 的帧数不足一个 scenelet（{args.scenelet_len} 帧）")

            local_max_track = max(int(float(r[1])) for r in rows)
            track_offset = max_track_global + 1

            for r in rows:
                frame = int(float(r[0]))
                local_frame = frame - min_frame
                if local_frame >= kept:
                    continue
                new_frame = frame_cursor + local_frame
                new_track = int(float(r[1])) + track_offset
                writer.writerow([new_frame, new_track, *r[2:]])

            recordings.append({
                "name": path.stem,
                "frame_start": frame_cursor,
                "frame_end": frame_cursor + kept - 1,
                "x_grid_to_m": meta.get("x_grid_to_m"),
                "y_grid_to_m": meta.get("y_grid_to_m"),
                "original_frames": n_frames,
                "kept_frames": kept,
            })
            frame_cursor += kept
            max_track_global = track_offset + local_max_track

    out_meta = {
        "kind": "merged_sind_recordings",
        "scenelet_len": args.scenelet_len,
        "columns": HEADERS,
        "note": "frame IDs 已按 scenelet 对齐且紧凑拼接；grid->meter 仿射按 frame_start..frame_end 逐段给出",
        "recordings": recordings,
    }
    out_meta_path = args.out.with_suffix(".meta.json")
    out_meta_path.write_text(json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Merged {len(recordings)} recordings -> {args.out}")
    print(f"Wrote merge metadata -> {out_meta_path}")
    for r in recordings:
        print(f"  {r['name']}: frames {r['frame_start']}..{r['frame_end']} "
              f"(kept {r['kept_frames']}/{r['original_frames']})")


if __name__ == "__main__":
    main()
