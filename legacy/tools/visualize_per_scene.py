"""Per-intersection visualization: generate one clear plot per recording (scene).

用法（在 HADDGT 项目根目录运行）：
    python tools/visualize_per_scene.py \
        --config configs/config_sind_meter_neither.yaml \
        --checkpoint Pickled/best_trained_model12-08-20-07.pth \
        --split Test --device cpu --output-dir outputs/per_scene
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_sind_meter_neither.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="模型权重路径；默认用 config 的 Load_Model_Path")
    parser.add_argument("--split", default="Test", choices=("Train", "Test", "Validation"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-agents", type=int, default=8,
                        help="每张图最多画几辆车（按运动幅度取最大的）")
    parser.add_argument("--output-dir", default=None,
                        help="输出目录；默认 outputs/per_scene/<split>")
    return parser.parse_args()


def load_scene_map(config):
    """从合并 CSV 的 meta.json 读取每段录制的 [name, frame_start, frame_end]。"""
    meta_path = Path(config["detection_path"]).with_suffix(".meta.json")
    if not meta_path.is_file():
        raise SystemExit(f"缺少合并元数据：{meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    recordings = meta.get("recordings", [])
    out = []
    for rec in recordings:
        if "name" not in rec or "frame_start" not in rec or "frame_end" not in rec:
            continue
        out.append((str(rec["name"]), int(rec["frame_start"]), int(rec["frame_end"])))
    out.sort(key=lambda item: item[1])
    return out


def scene_name_for_frame(scene_map, frame):
    for name, start, end in scene_map:
        if start <= frame <= end:
            return name
    return "unknown"


def main():
    args = parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import torch
    import yaml

    config_path = Path(args.config)
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["NFeatures"] = len(config["Columns_to_keep"])
    config["output_size"] = len(config["xy_indx"])

    from legacy.utilz.layout import resolve as resolve_layout
    resolve_layout(config)

    device = torch.device(args.device or config.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        print(f"CUDA unavailable for {device}; using CPU.")
        device = torch.device("cpu")
    config["device"] = device

    # 和 main.py 一致地构造 sos/eos
    n_pad = config["input_size"] - len(config["sos"])
    raw_sos = torch.tensor(config["sos"], dtype=torch.float32)
    raw_eos = torch.tensor(config["eos"], dtype=torch.float32)
    config["sos"] = torch.cat((raw_sos, torch.zeros(n_pad))).repeat(config["Nnodes"], 1).to(device)
    config["eos"] = torch.cat((raw_eos, torch.zeros(n_pad))).repeat(config["Nnodes"], 1).to(device)

    from legacy.models.HDAAGT import HDAAGT
    from legacy.utilz.prep import prep_model_input
    from legacy.utilz.decode import decode_positions, gmm_decode_top1

    model = HDAAGT(config).to(device)
    checkpoint = Path(args.checkpoint or config["Load_Model_Path"])
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    pickle_dir = PROJECT_ROOT / config.get("pickle_dir", "Pickled")
    split_dir = pickle_dir / args.split
    required = [split_dir / "Scene.pt", split_dir / "Target.pt",
                split_dir / "Adj_Mat_Scene.pt", split_dir / "Valid.pt", split_dir / "Fr.pt"]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("缺少 Pickled 文件：\n  " + "\n  ".join(missing))

    scene_all = torch.load(required[0], map_location="cpu", weights_only=True)
    target_all = torch.load(required[1], map_location="cpu", weights_only=True)
    adj_all = torch.load(required[2], map_location="cpu", weights_only=True)
    valid_all = torch.load(required[3], map_location="cpu", weights_only=True)
    fr_all = torch.load(required[4], map_location="cpu", weights_only=True)

    out_mode = config.get("output_mode", "grid")
    coords_are_meters = out_mode in ("regression", "gmm")
    valid_idx = config.get("valid_index", None)

    # 每个样本 → 场景
    scene_map = load_scene_map(config)
    samples_by_scene = {}
    for index in range(len(fr_all)):
        fr = fr_all[index]
        first_frame = int(fr[0]) if len(fr) else 0
        name = scene_name_for_frame(scene_map, first_frame)
        samples_by_scene.setdefault(name, []).append(index)

    def sample_score(index):
        scene = scene_all[index]
        tgt = target_all[index]
        valid = valid_all[index]
        if coords_are_meters and valid_idx is not None:
            hist_valid = (scene[:, :, valid_idx] != 0).any(0)
        else:
            hist_valid = (scene[:, :, 0] != 0).any(0)
        fut_valid = (valid != 0).any(0)
        eligible = hist_valid & fut_valid
        n_agents = int(eligible.sum())
        if n_agents == 0:
            return -1.0
        movement = 0.0
        for node in np.flatnonzero(eligible.numpy() if hasattr(eligible, "numpy") else eligible):
            ok = valid[:, node] != 0
            if ok.sum() < 2:
                continue
            pts = tgt[ok, node, :2]
            movement += float(np.linalg.norm(pts[-1] - pts[0]))
        return n_agents + movement / 100.0

    output_root = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / f"per_scene_{args.split.lower()}"
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Split {args.split}: {len(fr_all)} samples over {len(samples_by_scene)} scenes.")

    saved = 0
    for name in sorted(samples_by_scene):
        indices = samples_by_scene[name]
        # 每个场景挑“车辆最多、运动最明显”的那一个样本
        index = max(indices, key=sample_score)

        scene = scene_all[index:index + 1].to(device)
        target = target_all[index:index + 1].to(device)
        adj = adj_all[index:index + 1].to(device)
        valid = valid_all[index].to(device)

        hist_np = scene_all[index, :, :, :2].numpy()   # [history, N, 2] 绝对坐标
        gt_np = target_all[index, :, :, :2].numpy()    # [future, N, 2]
        valid_np = valid_all[index].numpy()            # [future, N]
        if coords_are_meters and valid_idx is not None:
            hist_mask = (scene_all[index, :, :, valid_idx] != 0).numpy()   # [history, N]
        else:
            hist_mask = (hist_np[:, :, 0] != 0)
        hist_any = hist_mask.any(0)   # [N]

        last_obs = scene[0, -1:, :, :2]               # [1, N, 2]
        with torch.no_grad():
            mscene, mask, madj, _ = prep_model_input(
                scene, adj, target, config["sos"], config["eos"], config)
            out = model(mscene, mask, madj)[:, 1:-1]
            if out_mode == "grid":
                pred = decode_positions(out, mode=config.get("decode_mode", "topk5"))[0]
            elif out_mode == "gmm":
                delta = gmm_decode_top1(out, n_components=int(config.get("gmm_components", 5)))[0]
                pred = delta + last_obs
            else:
                pred = out[0] + last_obs
        pred_np = pred.cpu().numpy()

        # 挑最多 max_agents 辆车，按未来真值运动幅度排序
        eligible = np.flatnonzero(hist_any & valid_np.any(0)).tolist()
        def movement(node):
            ok = valid_np[:, node] != 0
            if ok.sum() < 2:
                return 0.0
            pts = gt_np[ok, node]
            return float(np.linalg.norm(pts[-1] - pts[0]))
        eligible.sort(key=movement, reverse=True)
        selected = eligible[:max(0, args.max_agents)]
        if not selected:
            print(f"  skip {name}: no valid agent")
            continue

        palette = plt.get_cmap("tab10")
        fig, ax = plt.subplots(figsize=(14, 14), constrained_layout=True)

        # 全景：先画所有可见车辆（灰色历史 + 淡蓝预测），覆盖完整路口
        visible_nodes = np.flatnonzero(hist_any).tolist()
        extent_pts = []
        for node in visible_nodes:
            past = np.where(hist_mask[:, node:node + 1], hist_np[:, node], np.nan)
            forecast = pred_np[:, node]
            ax.plot(past[:, 0], past[:, 1], color="0.55", linewidth=1.0, alpha=0.4, zorder=2)
            ax.plot(forecast[:, 0], forecast[:, 1], color="tab:blue", linewidth=1.1,
                    linestyle="--", alpha=0.22, zorder=2)
            ok = past[~np.isnan(past[:, 0])]
            if len(ok):
                extent_pts.append(ok[-1])
            extent_pts.append(forecast[0])
            extent_pts.append(forecast[-1])

        # 高亮：运动最明显的 max_agents 辆，画真值 + 预测 + 端点
        for column, node in enumerate(selected):
            color = palette(column % 10)
            past = np.where(hist_mask[:, node:node + 1], hist_np[:, node], np.nan)
            fut_ok = valid_np[:, node] != 0
            truth = np.where(np.repeat(fut_ok, 2).reshape(-1, 2), gt_np[:, node], np.nan)
            forecast = pred_np[:, node]
            ax.plot(past[:, 0], past[:, 1], color=color, linewidth=1.8, alpha=0.85, linestyle=":")
            ax.plot(truth[:, 0], truth[:, 1], color=color, linewidth=2.0)
            ax.plot(forecast[:, 0], forecast[:, 1], color=color, linewidth=2.0, linestyle="--")
            last_h = past[~np.isnan(past[:, 0])]
            if len(last_h):
                ax.scatter(last_h[-1, 0], last_h[-1, 1], color=color, marker="o", s=26, zorder=4)
                ax.annotate(f"N{node}", (last_h[-1, 0], last_h[-1, 1]),
                            xytext=(5, 5), textcoords="offset points", fontsize=8, color=color)
            if fut_ok.any():
                last_gt = truth[fut_ok]
                ax.scatter(last_gt[-1, 0], last_gt[-1, 1], color=color, marker="x", s=45, zorder=5)
            ax.scatter(forecast[-1, 0], forecast[-1, 1], color=color, marker="*", s=64, zorder=5)

        # 自动缩放：覆盖整个路口的所有可见车辆和预测
        if extent_pts:
            extent = np.asarray(extent_pts, dtype=float)
            extent = extent[np.isfinite(extent).all(axis=1)]
            if len(extent):
                lo, hi = extent.min(axis=0), extent.max(axis=0)
                pad = np.maximum((hi - lo) * 0.08, 3.0)
                ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
                ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])

        legend = [
            Line2D([0], [0], color="0.25", linestyle=":", label="History (highlighted)"),
            Line2D([0], [0], color="0.25", linewidth=2, label="Ground truth future"),
            Line2D([0], [0], color="0.25", linestyle="--", label="Predicted future"),
            Line2D([0], [0], color="0.55", linewidth=1.0, label="Other vehicles (history)"),
            Line2D([0], [0], color="tab:blue", linestyle="--", linewidth=1.1,
                   label="Other vehicles (prediction)"),
            Line2D([0], [0], color="0.25", marker="o", linestyle="None", label="Observed endpoint"),
            Line2D([0], [0], color="0.25", marker="x", linestyle="None", label="Last GT point"),
            Line2D([0], [0], color="0.25", marker="*", linestyle="None", label="Prediction endpoint"),
        ]
        ax.legend(handles=legend, loc="best", fontsize=7)
        ax.set_title(f"{name} · {args.split} sample {index} · {len(visible_nodes)} vehicles "
                     f"(highlighted {len(selected)})")
        ax.set_xlabel("X (m)" if coords_are_meters else "X (grid)")
        ax.set_ylabel("Y (m)" if coords_are_meters else "Y (grid)")
        ax.set_aspect("auto")
        ax.grid(True, alpha=0.25)

        output = output_root / f"{name}.png"
        fig.savefig(output, dpi=180)
        plt.close(fig)
        saved += 1
        print(f"  saved {name} (sample {index}, {len(selected)} agents)")

    print(f"Saved {saved} scene plots -> {output_root}")


if __name__ == "__main__":
    main()
