# -*- coding: utf-8 -*-
"""utilz/dataset.py —— 标准列表格 → 三份 Scenes（切块 + 时间块划分 + 屏蔽已见车）

数据流：
    DataFrame(Frame, ID, Xreal, Yreal, Zone, Tr1, Tr2, ...)
      → 逐帧收集（每帧补零到 Nnodes）→ 每 block 帧堆成一个 scenelet
      → ConsistensyCheck 按车辆 ID 对齐成槽位
      → Scenes.Slide_ 切 sn 个窗口样本
      → chronological_disjoint 划分下：后面的 split 屏蔽前面 split 见过的车
"""
import torch

from utilz.utils import savelog


def ConsistensyCheck(Scene, IDs, Nnodes):
    """把 scenelet 内各帧的车辆对齐到同一槽位（按 ID 升序取前 Nnodes 个）。

    Scene : [F, n_max, C] 每帧已补零到 Nnodes（多出来的丢弃）；IDs : 每帧的车辆 ID（长 n_k）
    返回 (SortedScene [F, Nnodes, C], slot_ids [<=Nnodes])。
    """
    globlist = torch.cat(IDs, dim=0).unique()            # 升序去重（torch.unique 返回排序结果）
    slot_ids = globlist[:Nnodes]
    F = Scene.size(0)
    C = Scene.size(-1)
    out = torch.zeros(F, Nnodes, C, dtype=Scene.dtype, device=Scene.device)
    for k, ids in enumerate(IDs):
        if ids.numel() == 0:
            continue
        pos = torch.searchsorted(globlist, ids)          # 每个 ID 在 globlist 里的位置
        keep = pos < Nnodes
        out[k, pos[keep]] = Scene[k, :ids.numel()][keep]
    return out, slot_ids


def Scene_Process(Scenetr, Scenetst, Sceneval, Traffic_data, config):
    """把表格切块 → 三份 Scenes。返回 (Scenetr, Scenetst, Sceneval)。

    split_mode:
      chronological_disjoint  按时间块顺序：前 train_ratio 训练、接着 val_ratio 验证、最后测试；
                              并把后面 split 里「前面 split 见过的车」的 target 屏蔽（掩码式泄漏）
      random                  按 block 随机打乱切分（旧行为）
    """
    Nnodes = int(config['Nnodes'])
    NFeatures = int(config['NFeatures'])
    sl = int(config['sl'])
    future = int(config['future'])
    sw = int(config['sw'])
    sn = int(config['sn'])
    Columns_to_keep = config['Columns_to_keep']
    ct = config['ct']

    train_ratio = float(config.get('train_ratio', 0.70))
    val_ratio = float(config.get('val_ratio', 0.15))
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError('train_ratio/val_ratio 必须为正且和小于 1，当前 %r / %r'
                         % (train_ratio, val_ratio))

    # block 长度 = sl + future + (sn-1)*sw（Slide_ 最后一个窗口正好用完最后 1 帧）
    block = sl + future + (sn - 1) * sw
    frame_min = int(Traffic_data['Frame'].min())
    frame_max = int(Traffic_data['Frame'].max())
    # 主循环跑 fr in range(frame_min, frame_max)，共 frame_max-frame_min 帧
    nblocks = int((frame_max - frame_min) // block)
    if nblocks < 3:
        raise ValueError('至少需要 3 个 block 才能切出 train/val/test，当前 %d' % nblocks)
    ntrain = max(1, int(train_ratio * nblocks))
    nval = max(1, int(val_ratio * nblocks))
    ntest = nblocks - ntrain - nval
    if ntest < 1:
        raise ValueError('划分后测试集为空（nblocks=%d）' % nblocks)

    split_mode = str(config.get('split_mode', 'random')).strip()
    if split_mode == 'chronological_disjoint':
        order = list(range(nblocks))
        savelog('Chronological splitting (train / validation / test in time order)', ct)
    else:
        order = torch.randperm(nblocks).tolist()
        savelog('Randomly splitting the data', ct)

    # 0=train, 1=test, 2=validation
    split_of = torch.empty(nblocks, dtype=torch.long)
    for rank, b in enumerate(order):
        split_of[b] = 0 if rank < ntrain else (2 if rank < ntrain + nval else 1)
    savelog('Blocks: total=%d train=%d val=%d test=%d block_len=%d'
            % (nblocks, ntrain, nval, ntest, block), ct)

    data = torch.tensor(Traffic_data.values, dtype=torch.float32)
    pos = 0
    frames = []
    ids = []
    processed = 0
    for fr in range(frame_min, frame_max):
        pos0 = pos
        while pos < data.size(0) and int(data[pos, 0]) == fr:
            pos += 1
        rows = data[pos0:pos, Columns_to_keep][:Nnodes]
        ids.append(data[pos0:pos, 1][:Nnodes])
        # 每帧补零到 Nnodes（单次 cat，不再逐行补）
        if rows.size(0) < Nnodes:
            rows = torch.cat((rows, torch.zeros(Nnodes - rows.size(0), NFeatures)), dim=0)
        frames.append(rows)
        if len(frames) % block == 0:
            b = (fr - frame_min + 1) // block - 1
            Scene = torch.stack(frames, dim=0)
            Scene, slot_ids = ConsistensyCheck(Scene, ids, Nnodes)
            split = int(split_of[b])
            if split == 0:
                Scenetr.Slide_(Scene, slot_ids)
            elif split == 1:
                Scenetst.Slide_(Scene, slot_ids)
            else:
                Sceneval.Slide_(Scene, slot_ids)
            frames = []
            ids = []
            processed += 1
            if processed % 500 == 0 or processed == nblocks:
                savelog('Scene_Process: %d / %d blocks' % (processed, nblocks), ct)

    # 时间块划分：val/test 里把前面 split 出现过的车从 Target_Valid 剔掉
    if split_mode == 'chronological_disjoint':
        seen = set()
        for name, dataset in (('training', Scenetr), ('validation', Sceneval),
                              ('test', Scenetst)):
            observed = {float(agent) for ids in dataset.ID for agent in ids.tolist()}
            dataset.mask_previously_observed_agents(seen)
            seen.update(observed)
            savelog('%s size after masking previously-observed agents: %d'
                    % (name, len(dataset)), ct)
        savelog('After masking previously-observed agents: train=%d, validation=%d, test=%d'
                % (len(Scenetr), len(Sceneval), len(Scenetst)), ct)
    return Scenetr, Scenetst, Sceneval
