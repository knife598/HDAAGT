"""Generate one representative trajectory plot for each recording in a merged CSV."""
import argparse
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/config_sind_gmm_full.yaml')
    parser.add_argument('--checkpoint')
    parser.add_argument('--split', choices=('Train', 'Test', 'Validation'), default='Test')
    parser.add_argument('--device')
    parser.add_argument('--max-agents', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/per_scene'))
    parser.add_argument('--show-candidates', action='store_true')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8-sig') as stream:
        raw = yaml.safe_load(stream)
    if 'coordinate_scale_m' not in raw:
        runpy.run_module('legacy.tools.visualize_per_scene', run_name='__main__')
        return

    from utilz.config import load_config
    from utilz.checkpoint import load_inference_model
    from visualize_sind_trajectories import draw_sample, load_split, plt

    config = load_config(args.config)
    requested = args.device or config['device']
    device = torch.device(requested if torch.cuda.is_available() else 'cpu')
    model = load_inference_model([args.checkpoint or config['Load_Model_Path']], config, device)
    dataset, samples = load_split(config, args.split, args.config)
    metadata_path = Path(config['detection_path']).with_suffix('.meta.json')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    recordings = metadata.get('recordings', [])
    if not recordings:
        raise ValueError('per-recording plots require recordings in the merged CSV metadata')
    args.selection, args.agents, args.focus_agent, args.panorama = 'moving', None, None, False
    plt.switch_backend('Agg')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    history_steps = config['sl'] // config['dwn_smple']
    selected = {}
    for index, frames in enumerate(dataset.Fr):
        anchor = frames[history_steps - 1]
        for recording in recordings:
            if int(recording['frame_start']) <= anchor <= int(recording['frame_end']):
                name = recording['name']
                points = dataset.Target[index]
                valid = dataset.Target_valid[index]
                travel = ((points[1:] - points[:-1]).norm(dim=-1)
                          * (valid[1:] & valid[:-1])).sum().item()
                if name not in selected or travel > selected[name][0]:
                    selected[name] = (travel, index, anchor)
                break
    for name, (_, index, anchor) in selected.items():
        safe_name = ''.join(char if char.isalnum() or char in '-_' else '_' for char in name)
        output = args.output_dir / f'{safe_name}.png'
        draw_sample(model, samples[index], dataset.ID[index], anchor,
                    index, args, config, device, output)
    print(f'Saved plots for {len(selected)} recordings to {args.output_dir}')


if __name__ == '__main__':
    main()
