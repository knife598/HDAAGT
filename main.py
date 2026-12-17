"""Train or evaluate HDAAGT using continuous meter coordinates."""
import argparse
import datetime
from functools import partial
import math
from pathlib import Path
import random
import runpy

import yaml

import numpy as np
import torch

from models.HDAAGT import HDAAGT
from test import test_ablations, test_model
from train import log_saved_training_history, train_model
from utilz.checkpoint import configure_inference, load_checkpoint, load_inference_model, save_checkpoint
from utilz.config import INFERENCE_MODULES, load_config
from utilz.losses import build_criterion, describe
from utilz.signal_clock import SignalClockDataset
from utilz.utils import Scenes, Scene_Process, DataLoader_Scene, load_data, savelog


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', default='configs/config_sind_gmm_full.yaml')
    parser.add_argument('--csv', help='Use this CSV for this run without reading or saving scene caches')
    parser.add_argument('--checkpoint', action='append', help='Evaluate weights; repeat to average predictions')
    parser.add_argument('--noise-std-m', type=float,
                        help='Also evaluate historical XY with Gaussian noise of this standard deviation in meters')
    parser.add_argument('--ablate', nargs='?', const='all', action='append',
                        choices=('all', *INFERENCE_MODULES),
                        help='Evaluate with one module disabled at a time; omit the name to compare all modules')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8-sig') as stream:
        raw_config = yaml.safe_load(stream)
    if 'coordinate_scale_m' not in raw_config:
        print('Using the legacy jwj pipeline for this historical configuration.')
        runpy.run_module('legacy.main', run_name='__main__')
        return
    config = load_config(args.config)
    if args.csv:
        config['detection_path'] = args.csv
    if args.checkpoint and (config['Train'] or not config['Test']):
        parser.error('--checkpoint requires Train: false and Test: true')
    if args.ablate and (config['Train'] or not config['Test']):
        parser.error('--ablate requires Train: false and Test: true')
    if args.noise_std_m is not None:
        if not math.isfinite(args.noise_std_m) or args.noise_std_m <= 0:
            parser.error('--noise-std-m requires a finite, positive standard deviation')
        if config['Train'] or not config['Test'] or config['dwn_smple'] != 1:
            parser.error('--noise-std-m requires evaluation-only mode with every history frame available')
    config['device'] = str(torch.device(config['device'] if torch.cuda.is_available() else 'cpu'))
    config['ct'] = datetime.datetime.now().strftime('%m-%d-%H-%M-%S')
    modules = config.setdefault('inference_modules', {})
    set_seed(int(config['seed']))
    cache_dir = config.get('cache_dir', 'Pickled')
    savelog('Continuous meter model on %s; %d input channels'
            % (config['device'], config['input_size']), config['ct'])
    savelog('Prediction backbone: %s; output: %s'
            % (config.get('prediction_mode', 'absolute'),
               config.get('output_mode', 'regression')), config['ct'])
    savelog('History: %.3f s, future: %.3f s, sample interval: %.3f s'
            % (config['sl'] / config['frame_rate_hz'],
               config['future'] / config['frame_rate_hz'],
               config['dwn_smple'] / config['frame_rate_hz']), config['ct'])
    if modules:
        savelog('Inference modules: ' + ', '.join(f'{name}={str(enabled).lower()}'
                                                  for name, enabled in modules.items()), config['ct'])

    # Keep scene caches on the host and transfer only the current batch.
    data_config = dict(config, device='cpu')
    datasets = [Scenes(data_config), Scenes(data_config), Scenes(data_config)]
    table = None
    if args.csv or config['generate_data']:
        table = load_data(config)
        savelog('Loaded %d observations from %s' % (len(table), config['detection_path']), config['ct'])
        datasets = Scene_Process(*datasets, table, data_config)
        if not args.csv:
            for dataset, name in zip(datasets, ('Train', 'Test', 'Validation')):
                dataset.save_class(cache_dir, name)
    else:
        for dataset, name in zip(datasets, ('Train', 'Test', 'Validation')):
            dataset.load_class(cache_dir, name)
    savelog('Samples: train=%d, test=%d, validation=%d' % tuple(map(len, datasets)), config['ct'])
    train_data, test_data, val_data = datasets
    if config['Test'] and ('queue_green_profile' in config or 'queue_red_guard_margin_s' in config):
        observed = table if table is not None else load_data(config)
        history_steps = config['sl'] // config['dwn_smple']
        margin = config.get('queue_red_guard_margin_s')
        red_margin = int(np.ceil(margin * config['frame_rate_hz'])) if margin is not None else None
        test_data = SignalClockDataset(test_data, observed, history_steps, red_margin)
    train_loader, test_loader, val_loader = DataLoader_Scene(
        train_data, test_data, val_data, config['batch_size'])

    log_history = partial(log_saved_training_history, log_id=config['ct'])
    if args.checkpoint:
        model = load_inference_model(args.checkpoint, config, config['device'], on_loaded=log_history)
    else:
        model = HDAAGT(config).to(config['device'])
        if config['Load_Model']:
            path = config['Load_Model_Path']
            checkpoint = load_checkpoint(path, model, config, config['device'])
            if config['Test'] and not config['Train']:
                log_history(path, checkpoint)
            del checkpoint
    criterion = build_criterion(config)
    savelog(describe(config), config['ct'])

    if config['Train']:
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['learning_rate']))
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(config['schd_stepzise']), gamma=float(config['gamma']))
        history = train_model(model, optimizer, criterion, scheduler, train_loader, val_loader, config)
        save_path = Path(config['best_model_path'])
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(save_path, model, config, history)
        savelog('Saved epoch %d with validation ADE %.3f m / FDE %.3f m to %s'
                % (history['best_epoch'], history['best_val_ade'], history['best_val_fde'], save_path),
                config['ct'])
    if config['Test']:
        if not args.checkpoint:
            on_loaded = None if config['Train'] else log_history
            model = configure_inference(model, config, on_loaded=on_loaded)
        if args.ablate:
            names = INFERENCE_MODULES if 'all' in args.ablate else tuple(dict.fromkeys(args.ablate))
            test_ablations(model, test_loader, config, names)
        else:
            test_model(model, test_loader, config)
        if args.noise_std_m is not None:
            test_model(model, test_loader, config, noise_std_m=args.noise_std_m)


if __name__ == '__main__':
    main()
