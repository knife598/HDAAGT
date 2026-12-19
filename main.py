"""main.py —— 入口：读 config → 数据（缓存或重建）→ 训练 → 测试

当前主线：特征 → MLP → 车体系残差 + 匀速(CV)基线；无 encoder / 图注意力 / 起步门控。
"""
import argparse
import datetime
import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import yaml

from utilz.utils import savelog, count_parameters, DataLoader_Scene
from utilz.rawcsv import load_traffic_csv
from utilz.dataset import Scene_Process
from utilz.scenes import Scenes
from utilz.metrics import describe as describe_loss
from train import train_model
from test import test_model
from models.HDAAGT import HDAAGT
from models.motion import feature_dim


def set_seed(seed=42):
    """固定随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the main script with a config file.")
    parser.add_argument("-c", "--config", type=str, default='configs/sind2.yaml',
                        help="Path to the config.yaml file")
    args = parser.parse_args()
    torch.cuda.empty_cache()

    with open(args.config) as file:
        config = yaml.safe_load(file)

    cwd = os.getcwd()
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    ct = datetime.datetime.now().strftime("%m-%d-%H-%M")

    # 由其它字段派生的配置
    config['NFeatures'] = len(config['Columns_to_keep'])
    config['output_size'] = len(config['xy_indx'])
    config['device'] = device
    config['ct'] = ct

    savelog(f"Total  # of GPUs {torch.cuda.device_count()}", ct)
    savelog(f"Using {device} device", ct)
    savelog(f"Model description: {config.get('description', '')}", ct)

    set_seed(int(config.get('seed', 42)))
    savelog(f"Random seed = {config.get('seed', 42)}", ct)

    if config.get('verbal', False):
        for k, v in config.items():
            savelog(f"{k} = {v}", ct)

    # ---------------- 数据 ----------------
    Scenetr, Scenetst, Sceneval = Scenes(config), Scenes(config), Scenes(config)
    savelog(f'Starting at:  {datetime.datetime.now().strftime("%H-%M-%S")}', ct)

    if not config['generate_data']:
        savelog("Loading data ...", ct)
        Scenetr.load_class('Pickled', 'Train')
        Scenetst.load_class('Pickled', 'Test')
        Sceneval.load_class('Pickled', 'Validation')
    else:
        savelog("Loading CSV file ...", ct)
        Traffic_data = load_traffic_csv(config)
        Scene_Process(Scenetr, Scenetst, Sceneval, Traffic_data, config)
        Scenetr.save_class('Pickled', 'Train')
        Scenetst.save_class('Pickled', 'Test')
        Sceneval.save_class('Pickled', 'Validation')
    savelog(f"Train size: {len(Scenetr)}, Test size: {len(Scenetst)}, "
            f"Validation size: {len(Sceneval)}", ct)

    train_loader, test_loader, val_loader = DataLoader_Scene(
        Scenetr, Scenetst, Sceneval, config['batch_size'])

    # ---------------- 模型 ----------------
    model = HDAAGT(config).to(device)
    _m = model.motion
    savelog("[model] 特征 %d 维 → 残差 %d 步，基线=%s（拟合 %d 步），残差上限 %.2f m"
            % (feature_dim(config), _m.future_steps, _m.motion_baseline,
               _m.velocity_fit_steps, _m.residual_scale_m), ct)
    savelog("[loss] " + describe_loss(config), ct)

    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
    scheduler = StepLR(optimizer, step_size=config['schd_stepzise'], gamma=config['gamma'])

    if config['Load_Model']:
        savelog("Loading model from the checkpoint", ct)
        ckpt = torch.load(config['Load_Model_Path'], map_location=device)
        if isinstance(ckpt, dict) and 'model' in ckpt:
            ckpt = ckpt['model']
        model.load_state_dict(ckpt)
    else:
        savelog("Creating model from scratch", ct)

    log_code = (f"Learning rate: {config['learning_rate']}, "
                f"Hidden size: {config['hidden_size']}, Batch size: {config['batch_size']}")

    # ---------------- 训练 ----------------
    if config['Train']:
        savelog(f"The number of learnable parameter is {count_parameters(model=model)} !", ct)
        print(log_code)
        hist = train_model(model, optimizer, scheduler,
                           train_loader, val_loader, config)
        savelog(f"{log_code} with best val loss {hist['best_val_loss']:.4f}, "
                f"val ADE {hist['best_val_ade']:.4f}（第 {hist['best_epoch']} 轮）", ct)
        torch.save(hist['best_state'], os.path.join(cwd, 'Pickled', f'best_trained_model{ct}.pth'))
        torch.save(hist, os.path.join(cwd, 'Pickled', f'epoch_losses{ct}.pt'))
        savelog(f"Training finished for {ct}!", ct)

    # ---------------- 测试 ----------------
    if config['Test']:
        ADE, FDE = test_model(model, test_loader, config)
        savelog(f"Average Displacement Error: {ADE}, Final Displacement Error: {FDE}", ct)
