# -*- coding: utf-8 -*-
"""utilz/utils.py —— 日志 / DataLoader / 参数统计 等小工具

数据容器在 utilz/scenes.py，数据构建在 utilz/dataset.py。
"""
import os

from torch.utils.data import DataLoader


def savelog(log, ct):
    """打印到控制台，并追加写入 logs/log-{ct}.txt。"""
    print(log)
    folder = os.path.join(os.getcwd(), 'logs')
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f'log-{ct}.txt'), 'a') as f:
        f.write('\n' + log)


def count_parameters(model):
    """统计可训练参数量（requires_grad=True 才计入）。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def DataLoader_Scene(datasettr, datasettst, datasetval, batch_size):
    """训练集 shuffle；测试/验证不打乱（评测按分子分母累加，顺序不影响结果）。"""
    train_loader = DataLoader(datasettr, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(datasettst, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(datasetval, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, val_loader
