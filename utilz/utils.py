# This file will generate dataset for Scene centric models
from torch.utils.data import Dataset, DataLoader
import os
import torch
import pandas as pd
import numpy as np
import yaml
import re
from shapely.geometry import Point, Polygon

# 特征 / 通道布局 / 解码 的唯一出处（本文件只保留"调用"，实现都在 utilz/ 下）
from utilz.features import build_features
from utilz.layout import validate as validate_layout
from utilz.decode import find_topk_selected_words as _find_topk_impl

class Scenes(Dataset): # 数据集容器
    def __init__(self, config): 
        self.Nnodes = config['Nnodes']
        self.NFeatures = config['NFeatures'] # initial number of features which the Vx, Vy and heading are added
        self.input_size = config['input_size'] # fullscene shape
        self.NZones = config['NZones']
        self.sl = config['sl']
        self.shift = config['sw']
        self.sw = config['sw']
        self.sn = config['sn']
        self.future = config['future']
        self.device = config.get('data_device', 'cpu')  # 数据在 CPU 上缓存，训练时再按 batch 搬到 GPU
        self.framelen = 2*self.sl # number of frames used for training
        self.prohibitedZones = [200, 100] # These are the zones that are not allowed to be in the scene, such as parking lots and sidewalks, etc. This zones will be ignored
        self.xyidx = config['xy_indx']
        self.Centre = config['Centre']
        self.dwn_smple = config['dwn_smple']
        self.config = config  # 特征工程 / 布局自检都要读配置（use_xxx、NZones、Centre…）
        self.output_mode = config.get('output_mode', 'grid')
        self.valid_idx = config.get('valid_index', None)
        self.adj_scale = float(config.get('adj_scale', 10.0))
        self.eyemat = torch.eye(self.Nnodes, self.Nnodes, device=self.device)
        self.epsilon = -1e-16
        self.ID = [] # We keep the track of the object IDs
        self.Fr = [] # Same as ID but for the frame number
        self.Zones = []
        self.NUsers = [] # Number of users in each scene, this helps decreasing the preprocessings

        data_dtype = torch.float if self.output_mode in ('regression', 'gmm') else torch.long
        self.Scene = torch.empty(0, self.sl//self.dwn_smple, self.Nnodes, self.input_size, dtype=data_dtype, device=self.device) #[Sampeles, Sequence Length, Nnodes, NFeatures], Scene is the input to the model
        self.Adj_Mat_Scene = torch.empty(0, self.sl//self.dwn_smple, self.Nnodes, self.Nnodes, device=self.device) #[Sampeles, Sequence Length, Nnodes, Nnodes], Adjacency matrix for the Scene
        self.Target = torch.empty(0, self.future//self.dwn_smple, self.Nnodes, self.input_size, device=self.device, dtype=data_dtype) #[Sampeles, Sequence Length, Nnodes, NFeatures], Target is the output of the model
        self.GridToMeters = torch.empty(0, 4, device=self.device) # 每样本的 grid->meter 仿射 [scale_x, offset_x, scale_y, offset_y]
        self.Valid = torch.empty(0, self.future//self.dwn_smple, self.Nnodes, device=self.device, dtype=torch.float) # 每样本未来窗空槽掩码 [SL_f, N]
        # 数据生成阶段用 list 缓存，finalize() 时一次性 cat，避免 O(n^2) 拷贝
        self._finalized = False
        self._scene_buf = []
        self._adj_buf = []
        self._target_buf = []
        self._g2m_buf = []
        self._valid_buf = []
        # 创建空张量容器Scene、Adj_Mat_Scene和Target，分别用于存储场景数据、场景的邻接矩阵和目标数据。它们的形状为[Sampeles, Sequence Length, Nnodes, NFeatures]，并且使用long类型和指定的设备(device)进行初始化。
        # torch.empty(0, ...)：创建一个在第一个维度为 0 的空张量，后续用 torch.cat 追加时，初始空张量不会造成问题

    def addnew(self, Scene, Target, Zones, ID, Fr, NObjs, grid_to_m=None):
        if grid_to_m is None:
            grid_to_m = torch.tensor([1.0, 0.0, 1.0, 0.0], device=self.device)
        elif not torch.is_tensor(grid_to_m):
            grid_to_m = torch.tensor(grid_to_m, dtype=torch.float, device=self.device)
        # 空槽掩码：米制下用 Valid 列，网格下退回 x==0
        mask_idx = self.valid_idx if self.output_mode in ('regression', 'gmm') else self.xyidx[0]
        valid = (Target[:, :, mask_idx] != 0).to(torch.float).to(self.device)
        adj = self.Adjacency(Scene, Zones[:self.sl:self.dwn_smple], NObjs)

        if self._finalized:
            # 已 finalize（addnoise/augmentation 等阶段）：回退为逐样本 cat
            self.Scene = torch.cat((self.Scene, Scene.unsqueeze(0)), dim=0)
            self.Adj_Mat_Scene = torch.cat((self.Adj_Mat_Scene, adj.unsqueeze(0)), dim=0)
            self.Target = torch.cat((self.Target, Target.unsqueeze(0)), dim=0)
            self.GridToMeters = torch.cat((self.GridToMeters, grid_to_m.reshape(1, 4).to(self.device)), dim=0)
            self.Valid = torch.cat((self.Valid, valid.unsqueeze(0)), dim=0)
        else:
            self._scene_buf.append(Scene.unsqueeze(0))
            self._adj_buf.append(adj.unsqueeze(0))
            self._target_buf.append(Target.unsqueeze(0))
            self._g2m_buf.append(grid_to_m.reshape(1, 4).to(self.device))
            self._valid_buf.append(valid.unsqueeze(0))

        self.Zones.append(Zones)
        self.ID.append(ID)
        self.Fr.append(Fr)
        self.NUsers.append(NObjs)

    def finalize(self):
        """把 addnew 缓存的 list 一次性 cat 成最终张量。"""
        if self._finalized:
            return
        if self._scene_buf:
            self.Scene = torch.cat(self._scene_buf, dim=0)
            self.Adj_Mat_Scene = torch.cat(self._adj_buf, dim=0)
            self.Target = torch.cat(self._target_buf, dim=0)
            self.GridToMeters = torch.cat(self._g2m_buf, dim=0)
            self.Valid = torch.cat(self._valid_buf, dim=0)
        self._scene_buf = []
        self._adj_buf = []
        self._target_buf = []
        self._g2m_buf = []
        self._valid_buf = []
        self._finalized = True
        
    def Slide_(self, fullscene, Zones, IDs, Fr, NObjs, grid_to_m=None):
        # 滑窗采样 + 特征衍生
        fullscene= self.ExtractFeatures(fullscene) # Extract more features from the fullscene
        # 通道数自检：账本（features.REGISTRY → layout.resolve）与实际产出必须一致
        validate_layout(self.config, fullscene.size(-1))
        for j in range(0, self.sn*self.sw, self.sw):
            final_indx = j + self.sl + self.future
            start_indx = j + self.sl
            scene = fullscene[j : j+ self.sl: self.dwn_smple]
            # 米制下 x==0 是合法坐标，空帧统计改用 Valid 列
            empty_idx = self.valid_idx if self.output_mode in ('regression', 'gmm') else self.xyidx[0]
            no_show_frames = (scene[:,:,empty_idx] == 0).sum(dim=0) # The number of empty frames for each agent
            # scene[:,:,0] 取BBx列，统计每辆车在15帧中"无车"的帧数
            no_show_frames = (no_show_frames < self.sl//2//self.dwn_smple).view(1, self.Nnodes, 1) # At least the vehicle must be half of the sequence, unless we ignore the scene
            # 如果某辆车超过一半帧数在画面外（BBx==0），标记为不可靠
            target = fullscene[start_indx : final_indx:self.dwn_smple] * no_show_frames
            scene = scene* no_show_frames
            # 不可靠的车辆 → 全0
            self.addnew(scene, target, 
                        Zones[j : final_indx: self.dwn_smple], IDs[j:final_indx: self.dwn_smple],
                        Fr[j:final_indx: self.dwn_smple], NObjs, grid_to_m)
            # 调用addnew，把滑窗得到的 (scene, target, zones, ids, fr) 组成一条样本，追加到数据集中
        

    def augmentation(self, num): # 数据增强（打乱顺序） it works with permuting the order of the users in the scene  "num" times
        len = self.Scene.size(0)
        extenstion = torch.arange(self.NUsers, self.Nnodes, device=self.device)
        for i in range(num):
            # Now we need to permute the rows of the Scene and the Target based on the order
            for n in range(len):
                order0 = torch.randperm(self.NUsers,device=self.device)
                # 随机排列实际车辆的序号
                order = torch.cat((order0, extenstion), dim=0)
                # 后面接上空位
                newscene = self.Scene[n] # 按新顺序重排
                zones = [z[order0] for z in self.Zones[n]]
                newtarget = self.Target[n]
                newscene = newscene[:,order]
                newtarget = newtarget[:,order]
                self.addnew(newscene, newtarget, zones, [], self.Fr[n], self.NUsers[n],
                            self.GridToMeters[n])
        
    def addnoise(self, multiply, mx, ratio): # 数据增强（加噪声） this adds noise "multiply" times to the scene and the target, it works by mx amplitude and probability of ratio
        self.finalize()
        ss = self.Scene.size()
        ts = self.Target.size()
        init_scene = self.Scene.clone()
        init_Adj_Mat_Scene = self.Adj_Mat_Scene.clone()
        init_Target = self.Target.clone()
        init_GridToMeters = self.GridToMeters.clone()
        init_Valid = self.Valid.clone()
        mask = torch.zeros_like(init_scene)
        mask[:,:,:, self.xyidx] = 1
        if self.output_mode in ('regression', 'gmm'):
            # 米制连续噪声：只加在真车 x/y 上，Valid 列不动
            occ = (init_scene[:,:,:, self.valid_idx] != 0).to(init_scene.dtype).unsqueeze(-1)
            mask = mask * occ
        else:
            mask = mask * (init_scene != 0)

        trmask = torch.zeros_like(init_Target)
        trmask[:,:,:, self.xyidx] = 1
        trmask = trmask * (init_Target!= 0)

        for i in range(multiply):
            if self.output_mode in ('regression', 'gmm'):
                noise = torch.randn(ss, device=self.device) * mx
            else:
                noise = torch.randint(0, mx, ss, device=self.device)
            rand = torch.rand(ss, device=self.device) > ratio
            noisy_scene = init_scene + noise * rand * mask
            if self.output_mode not in ('regression', 'gmm'):
                # 噪声只加到 x/y 离散坐标上；必须夹回 [0,1023]，否则边缘车辆会被推出
                # 1024 类位置 embedding 的范围，触发 indexSelect 越界
                noisy_scene[:,:,:, self.xyidx] = noisy_scene[:,:,:, self.xyidx].clamp(0, 1023)
            self.Scene = torch.cat((self.Scene, noisy_scene), dim=0)
            self.Adj_Mat_Scene = torch.cat((self.Adj_Mat_Scene, init_Adj_Mat_Scene), dim=0)
            self.Target = torch.cat((self.Target, init_Target), dim=0) # For now let's not add noise to the target; noisy_tar
            self.GridToMeters = torch.cat((self.GridToMeters, init_GridToMeters), dim=0)
            self.Valid = torch.cat((self.Valid, init_Valid), dim=0)



    def ExtractFeatures(self, fullscene): # 特征工程（通道由 utilz/features.py 决定）
        """返回 (T, N, 7 + Σ启用组通道数)。

        默认 = 7 原始 + 8 base + 7 kinematics = 22；config 打开 use_road_state 再 +8 = 30。
        新增/删除特征请改 utilz/features.py 的 REGISTRY（含通道数），这里不用动。
        """
        return build_features(fullscene, self.config)


    def Adjacency(self, Scene, Zone, NObjs): # 计算车辆之间的空间关系矩阵 Create the adjacency matrix for the Scene agents, the values are the normalized inverse of the distance between the agents
        # 每两辆车之间的距离用一个 0~1 之间的值表示，值越大表示关系越紧密
        Adj_mat = torch.zeros(Scene.size(0), self.Nnodes, self.Nnodes, device=self.device) + self.epsilon
        # 初始化邻接矩阵

        Kmat0 = ((Zone[:, :NObjs]!=200) & (Zone[:, :NObjs]!=100)).float()
        # 找出哪些车辆不在禁区内
        Kmat = torch.mul(Kmat0.unsqueeze(2), Kmat0.unsqueeze(1)) 

        diff = Scene[:, :NObjs, self.xyidx].unsqueeze(2) - Scene[:, :NObjs, self.xyidx].unsqueeze(1)
        # 计算每两辆车之间的坐标差向量

        # Invsqr_dist = torch.sum(diff**2, dim=3).pow(-1).tanh().pow(0.5)
        dist_scale = self.adj_scale if self.output_mode in ('regression', 'gmm') else 1024.0
        Invsqr_dist = torch.sum((diff/dist_scale)**2, dim=3).sqrt() # 计算归一化距离
        Invsqr_dist = torch.exp(-Invsqr_dist)
        Adj_mat[:, :NObjs, :NObjs] = torch.mul(Invsqr_dist, Kmat)
        # torch.mul：逐元素相乘——>都在正常区域则正常计算邻接值，至少一个在禁区（Kmat=0）则屏蔽
        return Adj_mat


    def load_class(self, path, cmnt): # 硬盘存取 It usually takes time preparing the dataset, so it's better to save it and load it later
        self.Scene = torch.load(os.path.join(path, cmnt, 'Scene.pt'), weights_only=True).to(self.device)
        self.Zones = torch.load(os.path.join(path, cmnt, 'Zones.pt'), weights_only=True)
        self.ID = torch.load(os.path.join(path, cmnt, 'ID.pt'), weights_only=True)
        self.Fr = torch.load(os.path.join(path, cmnt, 'Fr.pt'), weights_only=True)
        self.Adj_Mat_Scene = torch.load(os.path.join(path, cmnt, 'Adj_Mat_Scene.pt'), weights_only=True).to(self.device)
        self.NUsers = torch.load(os.path.join(path, cmnt, 'NUsers.pt'), weights_only=True)
        self.Target = torch.load(os.path.join(path, cmnt, 'Target.pt'), weights_only=True).to(self.device) # 修复：与 Scene/Adj_Mat_Scene 一致，加载后搬到目标设备
        g2m_path = os.path.join(path, cmnt, 'GridToMeters.pt')
        if os.path.exists(g2m_path):
            self.GridToMeters = torch.load(g2m_path, weights_only=True).to(self.device)
        else: # 旧 Pickled 没有仿射信息，退化为恒等（只有 px、无米制换算）
            self.GridToMeters = torch.tensor([1.0, 0.0, 1.0, 0.0], device=self.device).repeat(self.Scene.size(0), 1)
        valid_path = os.path.join(path, cmnt, 'Valid.pt')
        if os.path.exists(valid_path):
            self.Valid = torch.load(valid_path, weights_only=True).to(self.device)
        else: # 旧 Pickled 没有掩码，退回 x==0
            mask_idx = self.valid_idx if self.output_mode in ('regression', 'gmm') else self.xyidx[0]
            self.Valid = (self.Target[:, :, mask_idx] != 0).to(torch.float).to(self.device)

    def save_class(self, path, cmnt): # 硬盘存取 
        self.finalize()
        if not os.path.exists(os.path.join(path, cmnt)): # Create the directory if it doesn't exist
            os.makedirs(os.path.join(path, cmnt))
        else:
            #remove the existing files
            for file in os.listdir(os.path.join(path, cmnt)):
                os.remove(os.path.join(path, cmnt, file))
        torch.save(self.Scene, os.path.join(path, cmnt, 'Scene.pt'))
        torch.save(self.Zones, os.path.join(path, cmnt, 'Zones.pt'))
        torch.save(self.ID, os.path.join(path, cmnt, 'ID.pt'))
        torch.save(self.Fr, os.path.join(path, cmnt, 'Fr.pt'))
        torch.save(self.Adj_Mat_Scene, os.path.join(path, cmnt, 'Adj_Mat_Scene.pt'))
        torch.save(self.NUsers, os.path.join(path, cmnt, 'NUsers.pt'))
        torch.save(self.Target, os.path.join(path, cmnt,  'Target.pt'))
        torch.save(self.GridToMeters, os.path.join(path, cmnt, 'GridToMeters.pt'))
        torch.save(self.Valid, os.path.join(path, cmnt, 'Valid.pt'))

    def __len__(self):
        self.finalize()
        return self.Scene.size(0)
    
    def __getitem__(self, idx):
        self.finalize()
        return self.Scene[idx], self.Target[idx], self.Adj_Mat_Scene[idx], self.GridToMeters[idx], self.Valid[idx]
    
    

def load_grid_to_m_map(config):
    """读合并后的 .meta.json，返回按 frame_start 排序的 [(start, end, [sx,ox,sy,oy]), ...]。"""
    import json
    meta_path = config.get('metric_meta_path') or \
        os.path.splitext(config['detection_path'])[0] + '.meta.json'
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, encoding='utf-8') as f:
        meta = json.load(f)
    recs = meta.get('recordings')
    if recs:
        out = []
        for r in recs:
            if 'x_grid_to_m' not in r or 'y_grid_to_m' not in r:
                continue
            out.append((
                int(r['frame_start']), int(r['frame_end']),
                [float(r['x_grid_to_m'][0]), float(r['x_grid_to_m'][1]),
                 float(r['y_grid_to_m'][0]), float(r['y_grid_to_m'][1])],
            ))
        out.sort(key=lambda item: item[0])
        return out or None
    # 单段录制（converter 的 meta.json）：x_grid_to_m 在顶层，整份 CSV 用同一套仿射
    if 'x_grid_to_m' in meta and 'y_grid_to_m' in meta:
        return [(0, 10**18, [
            float(meta['x_grid_to_m'][0]), float(meta['x_grid_to_m'][1]),
            float(meta['y_grid_to_m'][0]), float(meta['y_grid_to_m'][1]),
        ])]
    return None


def find_grid_to_m(recordings, frame):
    if not recordings:
        return None
    for start, end, g2m in recordings:
        if start <= frame <= end:
            return g2m
    return None


def Scene_Process(Scenetr, Scenetst, Sceneval, Traffic_data, config):
# 把 CSV 数据切分成训练/测试/验证三个数据集
# Scenetr：训练集容器，Scenetst：测试集容器，Sceneval：验证集容器
    Nnodes = config['Nnodes']
    NFeatures = config['NFeatures']
    pickle_dir = config.get('pickle_dir', 'Pickled')
    sl = config['sl']
    future = config['future']
    sw = config['sw']
    sn = config['sn']
    Columns_to_keep = config['Columns_to_keep']
    aux_columns_to_keep = config.get('aux_columns_to_keep', [])
    keep_all = list(Columns_to_keep) + list(aux_columns_to_keep)
    NSelected = len(keep_all)
    append_valid = bool(config.get('append_valid', False))
    Seed = not config['generate_data']
    ct = config['ct']
    device = config.get('data_device', 'cpu')
    Nusers = config['Nusers']
    grid_to_m_map = load_grid_to_m_map(config)  # 多段合并时的逐段仿射；单段/无 meta 时为 None
    
    scenelet_len = sl + future + sn*sw # Maximum number of frames in a scenelet
    scenelets = int((max(Traffic_data['Frame']) - min(Traffic_data['Frame']) + 1) // scenelet_len)
    train_ratio = float(config.get('train_ratio', 0.8))
    val_ratio = float(config.get('val_ratio', 0.1))
    test_ratio = float(config.get('test_ratio', 0.1))
    train_size = int(train_ratio * scenelets)
    val_size = int(val_ratio * scenelets)
    test_size = scenelets - train_size - val_size
    savelog(f"Train size: {train_size}, Test size: {test_size}, Validation size: {val_size} ", ct)
    if Seed: # generate_data = false → 加载之前的索引（可复现）
        savelog("Using seed for random split", ct)
        indices = torch.load(os.path.join(os.getcwd(), pickle_dir, f'indices.pt'))
    else: # generate_data = true → 随机生成新索引
        savelog("Randomly splitting the data", ct)
        indices = torch.randperm(scenelets) # To avoid data leakage, seed selects between the scenelet_len frames, so sliding window does not affect it
        

    Traffic_data = torch.tensor(Traffic_data.values, dtype=torch.float, device=device)
    DFindx, DFindxtmp = 0, 0 # We sweep through the first frame to the last frame
    IDs = []
    Zones = []
    Fr = []
    Scene = []
    scenelet_done = 0
    max_frame = int(max(Traffic_data[:, 0]))
    for fr in range(int(min(Traffic_data[:,0])), max_frame + 1): # 遍历每一帧（含最后一帧）
        DFindxtmp = DFindx # 记录当前帧的起始位置
        rows = torch.empty(0, NSelected, device=device) # Nnodes and NFeatures are predefined fixed values
        while DFindx < Traffic_data.size(0) and Traffic_data[DFindx, 0] == fr:
            DFindx += 1 # 帧号在 CSV 的第 0 列-跳过所有属于当前帧的行

        rows = Traffic_data[DFindxtmp:DFindx, keep_all] # We only keep the columns that we need
        # 提取当前帧所有车辆的保留列（原始列 + aux 列）
        ids_frame = Traffic_data[DFindxtmp:DFindx, 1]
        zones_frame = Traffic_data[DFindxtmp:DFindx, 11]

        # 单帧车辆数超过 Nusers 时截断到前 Nusers 辆，保证各帧 shape 一致（密集路口会出现）
        if rows.size(0) > Nusers:
            rows = rows[:Nusers]
            ids_frame = ids_frame[:Nusers]
            zones_frame = zones_frame[:Nusers]

        Fr.append(fr)  # 记录帧号 We keep the track of the frame number
        IDs.append(ids_frame) # 记录车辆 ID
        Zones.append(zones_frame) # 记录区域
        n_real = rows.size(0)  # 补零之前的真实车辆数
        if rows.size(0) < Nusers:  # 一次性补零到 Nusers，避免逐行 cat
            pad = torch.zeros(Nusers - rows.size(0), NSelected, device=device)
            rows = torch.cat((rows, pad), dim=0)
        if append_valid:
            # 不在 CSV 里加列：现场生成 Valid（真车=1，补零=0），插到 raw 块末尾
            valid = torch.zeros(rows.size(0), 1, device=device)
            valid[:n_real] = 1.0
            n_raw_csv = len(Columns_to_keep)
            rows = torch.cat((rows[:, :n_raw_csv], valid, rows[:, n_raw_csv:]), dim=1)

        Scene.append(rows) # 把当前帧存入缓冲区
        if len(Scene) % scenelet_len == 0: # # 累计满帧 → 开始处理-This only happens after each scenelet_len frames
            Scene = torch.stack(Scene, dim=0).to(device=device)
            # [100 个 [32, 24] 张量] → [100, 32, 24]
            empty_idx = config['valid_index'] if config.get('output_mode') in ('regression', 'gmm') else config['xy_indx'][0]
            if not (Scene[:, :, empty_idx] != 0).any():
                # 空 scenelet（这 100 帧里没有任何车辆）：直接丢弃，不生成全零样本
                Scene = []; Fr = []; IDs = []; Zones = []
                continue

            trORtst = checktstvstr(fr, indices, scenelet_len, train_size, val_size, test_size) # Find if the Scene belongs to train, test, or validation
            # 根据帧号判断当前场景属于训练集、测试集还是验证集

            n_cols = NSelected + (1 if append_valid else 0)
            Scene, Zones, IDs, NObjs = ConsistensyCheck(Scene, Zones, IDs, Nnodes, n_cols) # Now we sort the agents to be on the same row in the whole Scene
            # 联动下方函数ConsistensyCheck，对齐车辆 ID → 同一车在不同帧排在同一行
            grid_to_m = find_grid_to_m(grid_to_m_map, fr)
            if trORtst == 0: # train
                Scenetr.Slide_(Scene, Zones, IDs, Fr, NObjs, grid_to_m)
            elif trORtst == 1: # validation
                Sceneval.Slide_(Scene, Zones, IDs, Fr, NObjs, grid_to_m)
            else: # test
                Scenetst.Slide_(Scene, Zones, IDs, Fr, NObjs, grid_to_m)
            scenelet_done += 1
            if scenelet_done % 200 == 0:
                savelog(f"  scenelet {scenelet_done}/{scenelets} processed (frame {fr}/{max_frame})", ct)

            Scene = []
            Fr = []
            IDs = []
            Zones = []
            # 清空缓冲区，准备下一组 100 帧

    del Traffic_data  # 释放整表 tensor，降低 finalize 时的内存峰值
    Scenetr.finalize()
    Scenetst.finalize()
    Sceneval.finalize()
    os.makedirs(os.path.join(os.getcwd(), pickle_dir), exist_ok=True)
    torch.save(indices, os.path.join(os.getcwd(), pickle_dir, f'indices.pt'))
    return Scenetr, Scenetst, Sceneval

def ConsistensyCheck(Scene, Zones, IDs, Nnodes, n_cols): # 车辆 ID 对齐-Makes sure that the rows related to the same ID are in the same order in the  whole lists
    globlist = torch.cat(IDs, dim=0).unique() # Base list to compare the rest of the lists
    # cat → 合并所有帧的ID → unique → 去重 → [车A, 车B, 车C]
    len_globlist = max(len(globlist), Nnodes)
    device = Scene.device
    SortedScene = []
    SortedZones = []
    SortedIDs = []

    for k, ids in enumerate(IDs): # 遍历每一帧-IDs are spread over the frames, we need to sort them frame by frame
        Sc = torch.zeros(len_globlist, n_cols, device=device) # tmp Scene which will be sorted
        Zonelist = 200*torch.ones(len_globlist, device=device) # 默认 Zone=200（禁区）-Zone 200 is the default zone that meant to be ignored
        _, indices = torch.where(ids.unsqueeze(1)==globlist) 
        Sc[indices] = Scene[k, :len(indices)] # 把原始帧中每辆车的特征放到正确的行-Swap the rows based on the indices
        Zonelist[indices] = Zones[k] # Zone 也同步重排-Swap the zones based on the indices
        SortedZones.append(Zonelist[:Nnodes]) # Sort the Zones based on the indxlist
        SortedScene.append(Sc[:Nnodes]) # 丢弃超出的车辆-We dump the rest of the agents that are over Nnodes
    SortedIDs = globlist.repeat(k, 1) # Sort the IDs based on the indxlist
    SortedScene = torch.stack(SortedScene, dim= 0).to(device=device)
    SortedZones = torch.stack(SortedZones, dim=0).to(device=device)
    return SortedScene, SortedZones, SortedIDs, len(globlist)



def checktstvstr(fr, indices, scenelet_len, train_size, val_size, test_size):
    scenelet_idx = fr // scenelet_len
    indx = 0
    for indx, i in enumerate(indices): # 遍历随机排列的索引
        if i == scenelet_idx: # 找到当前帧属于第几个 scenelet（0-based，无 off-by-one）
            break
    if indx < train_size: # 前 80% → 训练
        return 0
    elif indx < train_size + val_size: # 接着 10% → 验证
        return 1
    else: # 最后 10% → 测试
        return 2

def DataLoader_Scene(datasettr, datasettst, datasetval, batch_size):
    train_loader = DataLoader(datasettr, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(datasettst, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(datasetval, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, val_loader
# 三个 Scenes 实例（训练/测试/验证）包装成 PyTorch 的 DataLoader，让模型可以批量读取数据
# batch_size：从 config 读取，默认 128	每次取出 128 个样本
# shuffle False：不打乱数据


def _looks_numeric_line(line):
    parts = [p.strip() for p in line.split(',')]
    if not parts:
        return False
    for p in parts:
        try:
            float(p)
        except ValueError:
            return False
    return True


def loadcsv(frmpath, Header, trjpath = None):
    # 自动识别表头：转换器/拼接器输出无表头，旧 fisheye-big.csv 带表头，两种都要能读
    with open(frmpath, newline='', encoding='utf-8-sig') as f:
        first_line = f.readline()
    has_header = not _looks_numeric_line(first_line)
    df = pd.read_csv(frmpath, dtype=np.float32, header=0 if has_header else None)
    df.columns = Header
    if trjpath is not None:
        with open(trjpath, newline='', encoding='utf-8-sig') as f:
            trj_first = f.readline()
        trj = pd.read_csv(trjpath, dtype=np.float32, header=0 if not _looks_numeric_line(trj_first) else None)
        return df, trj
    return df
# dtype=float：把所有列读成浮点数。这是为了后续能直接转成 PyTorch 张量
# df.columns = Header：CSV 文件本身没有列名，这里手动指定。


def savelog(log, ct): # appends the log to the existing log file while keeping the old logs
    # if the log file does not exist, create one
    print(log) # 先打印到控制台
    if not os.path.exists(os.path.join(os.getcwd(),'logs')): # 如果 logs/ 目录不存在，就创建它
        os.mkdir(os.path.join(os.getcwd(),'logs'))
    with open(os.path.join(os.getcwd(),'logs', f'log-{ct}.txt'), 'a') as file:
        file.write('\n' + log) # 追加写入到 logs/log-{时间戳}.txt
        file.close()


def Zoneconf(path = '/utilz/ZoneConf.yaml'): # 解析区域配置
    ZoneConf = []
    with open(path) as file:
        ZonesYML = yaml.load(file, Loader=yaml.FullLoader)
        #convert the string values to float-解析 YAML 文件，得到字典
        for _, v in ZonesYML.items():
            lst = []
            for _, p  in v.items():    
                for x in p[0]:
                    b = re.split(r'[,()]',p[0][x])
                    lst.append((float(b[1]), float(b[2])))
            ZoneConf.append(lst)
    return ZoneConf
# 把configs/ZoneConf.yaml 中的区域多边形顶点坐标，从字符串解析为 Python 浮点数元组


def zonefinder(BB, Zones):
    B, Nnodes,_ = BB.size()
    BB = BB.reshape(-1,2).cpu()
    PredZone = torch.zeros(B*Nnodes, device=BB.device)
    for n , bb in enumerate(BB.int()): # 遍历每个坐标点
        for i, zone in enumerate(Zones): # 遍历每个区域
            Poly = Polygon(zone)
            if Poly.contains(Point(bb[0], bb[1])): # 判断点是否在多边形内
                PredZone[n] = i+1 # 记录区域编号（从1开始）
                break
        
    
    return PredZone.reshape(B, Nnodes)


def Find_topk_selected_words (Pred_target, Target, mode=None, k=5, ignore_classes=None): # 评估函数-连接模型输出和评估指标的关键函数
# Pred_target：模型输出的 logits（未 softmax）
# Target：真实坐标值
# 解码方式与指标口径全部在 utilz/decode.py；mode 不填 = 'topk5'，与改造前逐位一致
    return _find_topk_impl(Pred_target, Target, mode=mode or 'topk5', k=k,
                           ignore_classes=ignore_classes)


def count_parameters(model): # 统计参数数量
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
# main.py 中，被调用于训练前打印模型参数量


def load_model(model, weight_path, ct): # 加载模型权重-从 .pth 文件加载模型权重
        savelog("Loading model from the checkpoint", ct)
        savelog('=> Loading checkpoint', ct)
        checkpoint = torch.load(weight_path) # 加载权重文件
        model.load_state_dict(checkpoint['state_dict'])
        return model

def Scene_Process_plotting(Scenetst, Traffic_data, config): # 可视化版数据预处理
# 与 Scene_Process 功能类似，但只处理测试集，且不使用滑窗重叠——每个 scenelet 只取一个样本
    Nnodes = config['Nnodes']
    NFeatures = config['NFeatures']
    sl = config['sl']
    future = config['future']
    Columns_to_keep = config['Columns_to_keep']
    aux_columns_to_keep = config.get('aux_columns_to_keep', [])
    keep_all = list(Columns_to_keep) + list(aux_columns_to_keep)
    NSelected = len(keep_all)

    device = config.get('data_device', 'cpu')
    Nusers = config['Nusers']
    dwn_smple = config['dwn_smple']
    scenelet_len = sl + future # Maximum number of frames in a scenelet
    # scenelet_len = 10*60 # 60 seconds * 10 frames per second
    Traffic_data = torch.tensor(Traffic_data.values, dtype=torch.float, device=device)
    DFindx, DFindxtmp = 0, 0 # We sweep through the first frame to the last frame
    IDs = []
    Zones = []
    Fr = []
    Scene = []
    for fr in range(int(min(Traffic_data[:,0])), int(max(Traffic_data[:,0]))):
        DFindxtmp = DFindx
        rows = torch.empty(0, NSelected, device=device) # Nnodes and NFeatures are predefined fixed values
        while Traffic_data[DFindx,0] == fr:
            DFindx += 1

        rows = Traffic_data[DFindxtmp:DFindx, keep_all] # We only keep the columns that we need
        Fr.append(fr)  # We keep the track of the frame number
        IDs.append(Traffic_data[DFindxtmp:DFindx, 1])
        Zones.append(Traffic_data[DFindxtmp:DFindx, 11])
        if rows.size(0) < Nusers:
            pad = torch.zeros(Nusers - rows.size(0), NSelected, device=device)
            rows = torch.cat((rows, pad), dim=0)

        Scene.append(rows)
        if len(Scene) % scenelet_len == 0: # This only happens after each scenelet_len frames
            Scenex = torch.stack(Scene, dim=0).to(device=device)
            Scenex, Zonesx, IDsx, NObjs = ConsistensyCheck(Scenex, Zones, IDs, Nnodes, NSelected)
            Scenex= Scenetst.ExtractFeatures(Scenex) # Now we sort the agents to be on the same row in the whole Scene
            Scenetst.addnew(Scenex[:sl:dwn_smple], Scenex[sl::dwn_smple], Zonesx, IDsx, Fr, NObjs) # We add the scenelet to the dataset
            Scene = Scene[sl:] # We pass the second half frames
            Fr = Fr[sl:] # We pass the second half frames
            IDs = IDs[sl:]
            Zones = Zones[sl:]
    Scenetst.finalize()
    return Scenetst



if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
