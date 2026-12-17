"""Plot meter-space HDAAGT predictions against SinD history and ground truth."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import runpy
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
SPLITS = ('Train', 'Test', 'Validation')
CLOCK_INPUTS = ('green_phase_age_steps', 'red_release_offset_frames')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/config_sind_gmm_full.yaml')
    parser.add_argument('--checkpoint', help='Main checkpoint, defaults to the configured checkpoint.')
    parser.add_argument('--split', choices=SPLITS, default='Test')
    sample_group = parser.add_mutually_exclusive_group()
    sample_group.add_argument('--sample-index', type=int, default=0, help='Zero-based index in the split.')
    sample_group.add_argument('--all-samples', action='store_true', help='Plot the entire split in one run.')
    agents_group = parser.add_mutually_exclusive_group()
    agents_group.add_argument('--agents', help='Comma-separated node indices, such as 0,3,7.')
    agents_group.add_argument('--focus-agent', type=int, help='Plot a single node index.')
    parser.add_argument('--selection', choices=('moving', 'node'), default='moving',
                        help='Largest observed future displacement or lowest valid node indices.')
    parser.add_argument('--max-agents', type=int, default=8, help='Maximum number of automatically selected agents.')
    parser.add_argument('--panorama', action='store_true',
                        help='Show every observed vehicle and prediction over configured lane-route guides.')
    parser.add_argument('--device', help='Device override, such as cpu or cuda:0.')
    parser.add_argument('--show-candidates', action='store_true',
                        help='Show every GMM candidate and its confidence.')
    parser.add_argument('--decode-mode', choices=('top1', 'mixture'))
    parser.add_argument('--output', type=Path, help='Output PNG, or a directory with --all-samples.')
    args = parser.parse_args()
    if args.max_agents < 1:
        parser.error('--max-agents must be positive')
    if args.all_samples and args.output and args.output.suffix.lower() == '.png':
        parser.error('--all-samples requires an output directory')
    return args


try:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import torch
except ImportError as exc:
    raise SystemExit(f'{exc}. Install the model requirements and matplotlib in the same Python environment.') from exc

from utilz.checkpoint import load_inference_model
from utilz.config import load_config
from utilz.decode import trajectory_metrics
from utilz.prep import prep_model_input
from utilz.signal_clock import SignalClockDataset
from utilz.utils import Scenes, load_data
from utilz.multimodal import point_prediction, trajectory_probabilities, unpack_gmm


def load_split(config, split, config_path):
    cache_dir = Path(config.get('cache_dir', 'Pickled'))
    dataset = Scenes(dict(config, device='cpu'))
    try:
        dataset.load_class(cache_dir, split)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f'Cannot use scene cache at {cache_dir / split}. {exc}\n'
                         f'With generate_data: true, run python -u main.py --config "{config_path}"'
                         ' without the --csv option to create it.') from exc
    print(f'Scene cache: {cache_dir / split}')

    if 'queue_green_profile' in config or 'queue_red_guard_margin_s' in config:
        history_steps = config['sl'] // config['dwn_smple']
        margin = config.get('queue_red_guard_margin_s')
        margin_frames = math.ceil(margin * config['frame_rate_hz']) if margin is not None else None
        return dataset, SignalClockDataset(dataset, load_data(config), history_steps, margin_frames)
    return dataset, dataset


def select_agents(args, history_valid, future_valid, target_xy):
    eligible = history_valid.any(axis=0) & future_valid.any(axis=0)
    if args.agents is not None or args.focus_agent is not None:
        if args.focus_agent is not None:
            indices = [args.focus_agent]
        else:
            try:
                indices = list(dict.fromkeys(int(value) for value in args.agents.split(',')))
            except ValueError as exc:
                raise SystemExit('--agents requires comma-separated integer node indices') from exc
        if any(not 0 <= index < len(eligible) for index in indices):
            raise SystemExit(f'Node indices must be in [0, {len(eligible) - 1}].')
        return [index for index in indices if eligible[index]]

    indices = np.flatnonzero(eligible).tolist()
    if args.selection == 'moving':
        def movement(index):
            points = target_xy[future_valid[:, index], index]
            return np.linalg.norm(points[-1] - points[0])

        indices.sort(key=movement, reverse=True)
    return indices[:args.max_agents]


def meters(distance):
    return f'{distance:.3f} m' if np.isfinite(distance) else 'N/A (missing final point)'


def draw_lane_route_guides(ax, config):
    route_config = config.get('lane_routes', {})
    route_path = route_config.get('path')
    if not route_path:
        raise SystemExit('Panorama mode needs lane_routes.path in the config.')
    route_path = Path(route_path)
    if not route_path.is_absolute():
        route_path = PROJECT_ROOT / route_path
    if not route_path.is_file():
        raise SystemExit(f'Lane-route guide file not found: {route_path}')

    routes = json.loads(route_path.read_text(encoding='utf-8'))
    movement_styles = {'left': '-', 'straight': '--', 'right': ':'}
    extents = []
    zone_starts = {}
    for zone, lanes in routes.items():
        starts = []
        for movements in lanes.values():
            for movement, coordinates in movements.items():
                points = np.asarray(coordinates, dtype=float)
                if points.ndim != 2 or points.shape[1] != 2 or not len(points):
                    continue
                extents.append(points)
                starts.append(points[0])
                ax.plot(points[:, 0], points[:, 1], color='0.72', linewidth=1.1,
                        alpha=0.65, linestyle=movement_styles.get(movement, '-'),
                        zorder=1)
        if starts:
            zone_starts[zone] = np.mean(starts, axis=0)

    if not extents:
        raise SystemExit(f'Lane-route guide file has no usable routes: {route_path}')
    all_points = np.concatenate(extents, axis=0)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    padding = np.maximum((high - low) * 0.08, 3.0)
    ax.set_xlim(low[0] - padding[0], high[0] + padding[0])
    ax.set_ylim(low[1] - padding[1], high[1] + padding[1])
    for zone, point in zone_starts.items():
        ax.annotate(f'Zone {zone}', point, xytext=(4, 4), textcoords='offset points',
                    fontsize=8, color='0.35',
                    bbox={'boxstyle': 'round,pad=0.2', 'facecolor': 'white',
                          'edgecolor': 'none', 'alpha': 0.7},
                    zorder=2)


@torch.inference_mode()
def draw_sample(model, sample, ids, anchor_frame, index, args, config, device, output):
    history, target, adjacency, history_valid, future_valid = (
        item.unsqueeze(0).to(device) for item in sample[:5])
    scene, mask, adjacency, target, future_valid = prep_model_input(
        history, adjacency, target, history_valid, future_valid, config)
    selected = select_agents(args, history_valid[0].cpu().numpy(), future_valid[0].cpu().numpy(),
                             target[0].cpu().numpy())
    history_array = history_valid[0].cpu().numpy()
    visible_nodes = np.flatnonzero(history_array.any(axis=0)).tolist()
    if not visible_nodes:
        return False
    if args.panorama:
        print(f'  Panorama includes {len(visible_nodes)} vehicles with history observations.', flush=True)

    context = {name: value.unsqueeze(0).to(device) for name, value in zip(CLOCK_INPUTS, sample[5:])}
    outputs = model(scene, mask, adjacency, history_valid, **context)
    candidates = probabilities = None
    if outputs.size(-1) != 2:
        _, means, _ = unpack_gmm(outputs)
        candidates = means[0].cpu().numpy()
        probabilities = trajectory_probabilities(outputs)[0].cpu().numpy()
    prediction = point_prediction(outputs, config.get('decode_mode', 'top1'))
    all_prediction = prediction[0].cpu().numpy()
    all_target = target[0].cpu().numpy()
    all_future_valid = future_valid[0].cpu().numpy()
    all_history = scene[0][:, :, config['xy_indx']].cpu().numpy()
    target = target[:, :, selected].cpu()
    selected_prediction = prediction[:, :, selected].cpu()
    selected_future_valid = future_valid[:, :, selected].cpu()
    _, ade, fde = trajectory_metrics(selected_prediction, target, selected_future_valid) if selected else (
        None, torch.tensor(float('nan')), torch.tensor(float('nan')))

    fig, ax = plt.subplots(figsize=(12, 12), constrained_layout=True)
    try:
        if args.panorama:
            draw_lane_route_guides(ax, config)
            for node in visible_nodes:
                observed = history_array[:, node]
                past = np.where(observed[:, None], all_history[:, node], np.nan)
                ax.plot(*past.T, color='0.55', linewidth=1.0, alpha=0.45, zorder=3)
                ax.scatter(*past[observed][-1], color='0.40', s=13, zorder=4)
                forecast = all_prediction[:, node]
                ax.plot(*forecast.T, color='tab:blue', linewidth=1.1,
                        linestyle='--', alpha=0.28, zorder=3)

        palette = plt.get_cmap('tab10')
        for column, node in enumerate(selected):
            color = palette(column % 10)
            observed = history_array[:, node]
            measured = all_future_valid[:, node]
            past = np.where(observed[:, None], all_history[:, node], np.nan)
            truth = np.where(measured[:, None], all_target[:, node], np.nan)
            forecast = all_prediction[:, node]
            vehicle_id = int(ids[node])
            label = f'N{node} · ID {vehicle_id}'
            anchor = past[observed][-1]
            ax.plot(*past.T, color='#2764ab', linewidth=1.8, marker='o',
                    markersize=2, markerfacecolor='white')
            ax.plot(*truth.T, color='#208346', linewidth=2.0)
            ax.plot(*forecast.T, color='#db7816', linewidth=2.0, linestyle='--')
            ax.scatter(*anchor, edgecolors='#2764ab', facecolors='white', marker='o', s=40, zorder=5)
            ax.scatter(*truth[measured][0], color='#208346', marker='o', s=22, zorder=5)
            ax.scatter(*forecast[0], color='#db7816', marker='^', s=30, zorder=5)
            ax.scatter(*truth[measured][-1], color='#156233', marker='D', s=45, zorder=5)
            ax.scatter(*forecast[-1], color='#ac5308', marker='*', s=85, zorder=5)
            if args.show_candidates and candidates is not None:
                for component in range(candidates.shape[-2]):
                    path = candidates[:, node, component]
                    probability = probabilities[node, component]
                    ax.plot(*path.T, color='#9b62ae', alpha=0.4, linewidth=1, linestyle='-.')
                    ax.annotate(f'N{node} 候选{component + 1} {probability:.0%}',
                                path[-1], fontsize=7, color='#754286')
            ax.annotate(f'N{node}', anchor, xytext=(5, 5), textcoords='offset points', fontsize=8, color=color)

            _, node_ade, node_fde = trajectory_metrics(
                selected_prediction[:, :, column:column + 1], target[:, :, column:column + 1],
                selected_future_valid[:, :, column:column + 1])
            print(f'  {label} | history {observed.sum()} | observed future {measured.sum()}'
                  f' | ADE {meters(float(node_ade))} | FDE {meters(float(node_fde))}')
            if args.focus_agent is not None:
                print(f'  Predicted endpoint: {forecast[-1].tolist()} m')
                if measured[-1]:
                    print(f'  Ground truth endpoint: {truth[-1].tolist()} m')

        legend = [
            Line2D([0], [0], color='#2764ab', marker='o', markerfacecolor='white', label='历史轨迹／最后观测点'),
            Line2D([0], [0], color='#208346', linewidth=2, marker='o', label='真实未来／真实起点'),
            Line2D([0], [0], color='#db7816', linestyle='--', marker='^', label='预测未来／预测起点'),
            Line2D([0], [0], color='#156233', marker='D', linestyle='None', label='真实终点'),
            Line2D([0], [0], color='#ac5308', marker='*', linestyle='None', label='预测终点'),
        ]
        if args.show_candidates and candidates is not None:
            legend.append(Line2D([0], [0], color='#9b62ae', linestyle='-.', label='全部候选轨迹及置信度'))
        if args.panorama:
            legend.extend([
                Line2D([0], [0], color='0.72', linewidth=1.1, label='Lane-route guide'),
                Line2D([0], [0], color='0.55', linewidth=1.0, label='Other observed vehicles'),
                Line2D([0], [0], color='tab:blue', linewidth=1.1, linestyle='--',
                       label='Other vehicle predictions'),
            ])
        ax.legend(handles=legend, loc='best', fontsize=8)
        summary = (f'所选车辆 · ADE {meters(float(ade))} · FDE {meters(float(fde))}'
                   if selected else '所选车辆没有有效的未来真值')
        title = f'SinD {args.split} · 样本 {index} · 最后观测帧 {anchor_frame}'
        if args.panorama:
            title += ' · intersection panorama'
        ax.set_title(f'{title}\n{summary}')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_aspect('equal', adjustable='datalim')
        ax.grid(True, alpha=0.25)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
    finally:
        plt.close(fig)
    print(f'  {summary}\n  Saved: {output}', flush=True)
    return True


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8-sig') as stream:
        raw_config = yaml.safe_load(stream)
    if 'coordinate_scale_m' not in raw_config:
        runpy.run_module('legacy.tools.visualize_sind_trajectories', run_name='__main__')
        return
    plt.switch_backend('Agg')
    plt.rcParams['font.sans-serif'] = [
        'Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    config = load_config(args.config)
    if args.decode_mode:
        config['decode_mode'] = args.decode_mode
    requested = torch.device(args.device or config.get('device', 'cpu'))
    device = requested
    if requested.type == 'cuda' and not torch.cuda.is_available():
        print(f'CUDA unavailable for {requested}; using CPU.')
        device = torch.device('cpu')
    checkpoint = Path(args.checkpoint or config['Load_Model_Path'])
    if not checkpoint.is_file():
        raise SystemExit(f'Checkpoint not found: {checkpoint}')
    model = load_inference_model([checkpoint], config, device)
    dataset, samples = load_split(config, args.split, args.config)
    count = len(dataset)
    if not args.all_samples and not 0 <= args.sample_index < count:
        raise SystemExit(f'--sample-index {args.sample_index} out of range. {args.split} contains {count} samples.')
    history_steps = config['sl'] // config['dwn_smple']
    print(f'{args.split} contains {count} samples. Device: {device}. Main checkpoint: {checkpoint}.', flush=True)
    indices = range(count) if args.all_samples else (args.sample_index,)
    saved = 0
    for index in indices:
        if args.all_samples:
            directory = args.output or Path('outputs') / f'sind_{args.split.lower()}_{args.selection}'
            output = directory / f'sample_{index}.png'
        else:
            output = args.output or Path('outputs') / f'sind_{args.split.lower()}_{index:05d}.png'
        print(f'Sample {index}', flush=True)
        anchor = dataset.Fr[index][history_steps - 1]
        if draw_sample(model, samples[index], dataset.ID[index], anchor, index, args, config, device, output):
            saved += 1
        else:
            message = f'Sample {index} has no selected agent with both observed history and future ground truth.'
            if not args.all_samples:
                raise SystemExit(message)
            print(f'  Skipped: {message}')
    if args.all_samples:
        print(f'Saved {saved}/{count} sample plots.', flush=True)
        if not saved:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
