# -*- coding: utf-8 -*-
"""utilz/scenes.py —— 数据集容器 Scenes（CPU 张量缓存 + 滑窗采样）

一条样本 = (Scene [SL,N,F], Target [T,N,F], Input_Valid [SL,N], Target_Valid [T,N])。
当前模型没有图注意力 → 不再存邻接矩阵（旧版 Adj_Mat_Scene 已删）。
"""
import os

import torch
from torch.utils.data import Dataset


class Scenes(Dataset):
    def __init__(self, config):
        self.Nnodes = int(config['Nnodes'])
        self.NFeatures = int(config['NFeatures'])
        self.sl = int(config['sl'])
        self.sw = int(config['sw'])
        self.sn = int(config['sn'])
        self.future = int(config['future'])
        self.dwn_smple = int(config['dwn_smple'])
        self.xyidx = config['xy_indx']
        self.config = config
        self.px_per_m = float(config.get('px_per_m', 1.0))

        self.ID = []            # 每条样本的槽位车辆 ID（[Nnodes]），时间块划分时屏蔽已见车要用
        self.Scene = torch.empty(0, self.sl // self.dwn_smple, self.Nnodes, self.NFeatures,
                                 dtype=torch.float32)
        self.Target = torch.empty(0, self.future // self.dwn_smple, self.Nnodes, self.NFeatures,
                                  dtype=torch.float32)
        self.Input_Valid = torch.empty(0, self.sl // self.dwn_smple, self.Nnodes,
                                       dtype=torch.bool)
        self.Target_Valid = torch.empty(0, self.future // self.dwn_smple, self.Nnodes,
                                        dtype=torch.bool)
        # 大数据集：addnew 逐条 torch.cat 是 O(S²)（8 万样本要复制几十 TB），
        # 改成先攒列表，save / len / getitem 时一次性 cat。
        self._pending = {'scene': [], 'target': [], 'iv': [], 'tv': []}

    def _flush(self):
        p = self._pending
        if not p['scene']:
            return
        self.Scene = torch.cat([self.Scene] + p['scene'], dim=0)
        self.Target = torch.cat([self.Target] + p['target'], dim=0)
        self.Input_Valid = torch.cat([self.Input_Valid] + p['iv'], dim=0)
        self.Target_Valid = torch.cat([self.Target_Valid] + p['tv'], dim=0)
        for k in p:
            p[k] = []

    def addnew(self, Scene, Target, ID, input_valid, target_valid):
        self._pending['scene'].append(Scene.unsqueeze(0))
        self._pending['target'].append(Target.unsqueeze(0))
        self._pending['iv'].append(input_valid.unsqueeze(0).to(torch.bool))
        self._pending['tv'].append(target_valid.unsqueeze(0).to(torch.bool))
        self.ID.append(ID)

    def Slide_(self, fullscene, IDs):
        """把一个 scenelet（[F, N, C]）切成 sn 个窗口样本。

        fullscene : [F, N, C] 米制场景；IDs : 槽位→车辆 ID [<=Nnodes]
        """
        if fullscene.dim() != 3:
            raise RuntimeError('[Slide_] fullscene 应为 3 维 (帧, 槽位, 通道)，实际 %d 维'
                               % fullscene.dim())
        fullscene = self._to_meter(fullscene)
        for j in range(0, self.sn * self.sw, self.sw):
            final_indx = j + self.sl + self.future
            start_indx = j + self.sl
            scene = fullscene[j: j + self.sl: self.dwn_smple]
            target = fullscene[start_indx: final_indx: self.dwn_smple]
            input_valid = self._occupancy(scene)      # [SL, N] bool
            target_valid = self._occupancy(target)    # [T,  N] bool
            self.addnew(scene, target, IDs[:self.Nnodes], input_valid, target_valid)

    def _occupancy(self, x):
        """[帧, 槽位, 通道] → [帧, 槽位] bool：xy 两轴不同时为 0 即该帧该槽位有车。"""
        keep = x[..., self.xyidx[0]] != 0
        for i in self.xyidx[1:]:
            keep = keep | (x[..., i] != 0)
        return keep

    def _to_meter(self, x):
        """xy 两列从「格」换算成「米」（px_per_m=1.0 时 no-op）。"""
        s = float(self.px_per_m)
        if s == 1.0:
            return x
        x = x.clone()
        for i in self.xyidx:
            x[..., i] = x[..., i] * s
        return x

    # ---------------- 时间块划分的「屏蔽已见车」 ----------------
    def mask_previously_observed_agents(self, seen):
        """把前面 split 出现过（seen）的车从本 dataset 的 Target_Valid 里剔掉；
        某条样本的 target 全空则丢弃（连同一行 Scene/Target/掩码/ID）。"""
        self._flush()
        if not seen:
            return
        for row, ids in enumerate(self.ID):
            unseen = torch.tensor([float(agent) not in seen for agent in ids.tolist()],
                                  dtype=torch.bool, device=self.Target_Valid.device)
            self.Target_Valid[row, :, :len(ids)] &= unseen
        keep = self.Target_Valid.any(dim=(1, 2)).nonzero(as_tuple=True)[0]
        for name in ('Scene', 'Target', 'Input_Valid', 'Target_Valid'):
            setattr(self, name, getattr(self, name).index_select(0, keep))
        keep_rows = keep.tolist()
        self.ID = [self.ID[row] for row in keep_rows]

    # ---------------- 硬盘存取 ----------------
    def save_class(self, path, cmnt):
        self._flush()
        folder = os.path.join(path, cmnt)
        if not os.path.isdir(folder):
            os.makedirs(folder)
        else:
            for fn in os.listdir(folder):
                os.remove(os.path.join(folder, fn))
        for name in ('Scene', 'Target', 'Input_Valid', 'Target_Valid', 'ID'):
            torch.save(getattr(self, name), os.path.join(folder, name + '.pt'))

    def load_class(self, path, cmnt):
        self._pending = {'scene': [], 'target': [], 'iv': [], 'tv': []}
        folder = os.path.join(path, cmnt)
        for name in ('Scene', 'Target', 'Input_Valid', 'Target_Valid', 'ID'):
            setattr(self, name, torch.load(os.path.join(folder, name + '.pt'),
                                           map_location='cpu', weights_only=True))

    def __len__(self):
        self._flush()
        return self.Scene.size(0)

    def __getitem__(self, idx):
        self._flush()
        return (self.Scene[idx], self.Target[idx],
                self.Input_Valid[idx], self.Target_Valid[idx])
