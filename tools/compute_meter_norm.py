"""从转换/合并后的 HDAAGT CSV 计算米制归一化参数。

CSV 为 24 列无表头（convert_sind_to_hdaagt.py 的输出），列 12/13 = Xreal/Yreal（米）。
输出可直接填进 config 的 centre / coord_scale，保证多场景合并后坐标仍压到 O(1)。
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--margin", type=float, default=0.1,
                        help="在 min/max 基础上外扩的比例（默认 10%%，避免边缘点贴边）")
    args = parser.parse_args()

    xs, ys = [], []
    with args.csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 14:
                continue
            try:
                xs.append(float(row[12]))
                ys.append(float(row[13]))
            except ValueError:
                continue

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad_x = (max_x - min_x) * args.margin
    pad_y = (max_y - min_y) * args.margin
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    sx = max((max_x - min_x) / 2.0 + pad_x, 1e-6)
    sy = max((max_y - min_y) / 2.0 + pad_y, 1e-6)

    print(f"bounds: x=[{min_x:.3f}, {max_x:.3f}], y=[{min_y:.3f}, {max_y:.3f}]")
    print(f"centre: [{cx:.4f}, {cy:.4f}]")
    print(f"coord_scale: [{sx:.4f}, {sy:.4f}]")


if __name__ == "__main__":
    main()
