# This file will generate dataset for Scene centric models
from torch.utils.data import Dataset, DataLoader
import os
import torch
import pandas as pd

# 特征 / 通道布局 / 解码 的唯一出处（本文件只保留"调用"，实现都在 utilz/ 下）
from utilz.features import build_features
from utilz.layout import validate as validate_layout

class Scenes(Dataset): # 数据集容器
    def __init__(self, config): 
        self.Nnodes = config['Nnodes']
        self.NFeatures = config['NFeatures'] # initial number of features which the Vx, Vy and heading are added
        self.input_size = config['input_size'] # fullscene shape
        self.sl = config['sl']
        self.shift = config['sw']
        self.sw = config['sw']
        self.sn = config['sn']
        self.future = config['future']
        self.device = config['device']
        self.framelen = 2*self.sl # number of frames used for training
        self.prohibitedZones = [200, 100] # These are the zones that are not allowed to be in the scene, such as parking lots and sidewalks, etc. This zones will be ignored
        self.xyidx = config['xy_indx']
        self.dwn_smple = config['dwn_smple']
        self.config = config  # 特征工程 / 布局自检都要读配置（use_xxx 等）
        self.px_per_m = float(config.get('px_per_m', config.get('coord_scale', 0.15)))
        self.input_grid_size = int(config.get('input_grid_size', 1024))
        # 【P2】eye 只 48×48，但保持与数据同设备（CPU）可避免任何隐式跨设备运算
        self.eyemat = torch.eye(self.Nnodes, self.Nnodes, device=torch.device('cpu'))
        self.epsilon = -1e-16
        self.ID = [] # We keep the track of the object IDs
        self.Fr = [] # Same as ID but for the frame number
        self.Zones = []
        self.NUsers = [] # Number of users in each scene, this helps decreasing the preprocessings

        # 【P2】数据容器固定在 CPU 上。
        # 原来用 device=self.device（= cuda:2），而 dwn_smple=1 后每个样本的时间维翻倍，
        # 5 倍数据增强累积下来要几十 GB 显存，会直接 OOM（实测 15.14 GiB 分配失败）。
        # DataLoader 会在训练时把每个 batch 搬到 GPU（train.py 里已有 .to(config['device'])），
        # 所以数据留在 CPU 不影响训练速度，只把常驻显存从数十 GB 降到 0。
        self.data_device = torch.device('cpu')
        self.Scene = torch.empty(0, self.sl//self.dwn_smple, self.Nnodes, self.input_size, dtype=torch.float32, device=self.data_device) #[Sampeles, Sequence Length, Nnodes, NFeatures], Scene is the input to the model
        self.Adj_Mat_Scene = torch.empty(0, self.sl//self.dwn_smple, self.Nnodes, self.Nnodes, dtype=torch.float32, device=self.data_device) #[Sampeles, Sequence Length, Nnodes, Nnodes], Adjacency matrix for the Scene
        self.Target = torch.empty(0, self.future//self.dwn_smple, self.Nnodes, self.input_size, device=self.data_device, dtype=torch.float32) #[Sampeles, Sequence Length, Nnodes, NFeatures], Target is the output of the model
        # 【重构】两份占用掩码（不再靠把数据乘 0 来表达"空"）
        self.Input_Valid = torch.empty(0, self.sl//self.dwn_smple, self.Nnodes, dtype=torch.bool, device=self.data_device)
        self.Target_Valid = torch.empty(0, self.future//self.dwn_smple, self.Nnodes, dtype=torch.bool, device=self.data_device)

    def addnew(self, Scene, Target, Zones, ID, Fr, NObjs, input_valid=None, target_valid=None):
        self.Scene = torch.cat((self.Scene, Scene.unsqueeze(0)), dim=0)
        self.Adj_Mat_Scene = torch.cat((self.Adj_Mat_Scene, self.Adjacency(Scene, Zones[:self.sl:self.dwn_smple], NObjs).unsqueeze(0)), dim=0)
        self.Zones.append(Zones) 
        self.ID.append(ID)
        self.Fr.append(Fr)
        self.NUsers.append(NObjs)
        self.Target = torch.cat((self.Target, Target.unsqueeze(0)), dim=0)
        if input_valid is None:
            input_valid = self._occupancy(Scene)
        if target_valid is None:
            target_valid = self._occupancy(Target)
        self.Input_Valid = torch.cat((self.Input_Valid, input_valid.unsqueeze(0).to(self.data_device)), dim=0)
        self.Target_Valid = torch.cat((self.Target_Valid, target_valid.unsqueeze(0).to(self.data_device)), dim=0)
        
    def Slide_(self, fullscene, Zones, IDs, Fr, NObjs):
        # 形状断言：数据管线任何一环错位都在这里立刻暴露，而不是几步之后变成难懂的 IndexError
        if fullscene.dim() != 3:
            raise RuntimeError(
                "[Slide_] 输入应是 3 维 (帧, 槽位, 通道)，实际 %d 维 %s；"
                "多半是上游用了 x[..., [0,1]] 这类高级索引把通道维拆成了两维"
                % (fullscene.dim(), tuple(fullscene.shape)))
        # 滑窗采样；坐标在进缓存前**一次性**换算成米（此后全程米，不再有任何单位换算）
        fullscene = self._to_meter(fullscene)
        if fullscene.dim() != 3:
            raise RuntimeError("[Slide_._to_meter] 输出维度从 3 变成 %d：%s"
                               % (fullscene.dim(), tuple(fullscene.shape)))
        fullscene= self.ExtractFeatures(fullscene) # Extract more features from the fullscene
        # 通道数自检：账本（features.REGISTRY → layout.resolve）与实际产出必须一致
        validate_layout(self.config, fullscene.size(-1))
        for j in range(0, self.sn*self.sw, self.sw):
            final_indx = j + self.sl + self.future
            start_indx = j + self.sl
            scene = fullscene[j : j+ self.sl: self.dwn_smple]
            if scene.dim() != 3:
                raise RuntimeError(
                    "[Slide_] 滑窗切出的 scene 应是 3 维 (帧, 槽位, 通道)，实际 %d 维 %s；"
                    "fullscene 形状 %s，j=%d sl=%d future=%d dwn_smple=%d sw=%d sn=%d"
                    % (scene.dim(), tuple(scene.shape), tuple(fullscene.shape),
                       j, self.sl, self.future, self.dwn_smple, self.sw, self.sn))
            target = fullscene[start_indx : final_indx : self.dwn_smple]
            # 【重构】不再用 _invisible 把整行乘 0。
            # 原做法一旦某槽位空帧数达阈值就永久销毁该行，把真实填充率
            # 从 ~28%(13.5 车/48 槽位) 压到 5.8%，丢掉了绝大部分训练信号。
            # 改成"数据不动、另出两份占用掩码"：注意力用 input_valid，损失用 target_valid。
            input_valid = self._occupancy(scene)      # [SL, N] bool
            target_valid = self._occupancy(target)    # [T,  N] bool
            self.addnew(scene, target,
                        Zones[j : final_indx: self.dwn_smple], IDs[j:final_indx: self.dwn_smple],
                        Fr[j:final_indx: self.dwn_smple], NObjs,
                        input_valid=input_valid, target_valid=target_valid)
            # 调用addnew，把滑窗得到的 (scene, target, zones, ids, fr) 组成一条样本，追加到数据集中

    def _occupancy(self, x):
        """[帧, 槽位] 的 bool 掩码：xy 两轴不同时为 0 即视为该帧有车。"""
        keep = x[..., self.xyidx[0]] != 0
        for _i in self.xyidx[1:]:
            keep = keep | (x[..., _i] != 0)
        return keep

    # ---------------- 米制改造新增的两个数据层工具 ----------------
    def _to_meter(self, x):
        """把 xy 两列从「格」换算成「米」。

        每一步都是"乘一次"，且只在这里乘：之后 Slide_ / addnew / 缓存 / 模型 / 损失 / 解码
        全部是米，所以**不可能**出现"某处混了格、某处混了米"的问题。
        px_per_m = 1.0 时是 no-op（数据本身已经是米）。
        """
        s = float(self.px_per_m)
        if s == 1.0:
            return x
        x = x.clone()
        # 必须逐列赋值：x[..., [0,1]] 是"高级索引"，会把 (F,2) 当成新的一维塞回去，
        # 形状变成 (..., F, 2)，后面所有切片全错位（这是米制第一版真实的 bug）。
        for i in self.xyidx:
            x[..., i] = x[..., i] * s
        return x

    def _invisible(self, scene):
        """[1, Nnodes, 1] 的 0/1 掩码：某槽位"看得见的帧数 < 一半"时置 0（与原版同一判据）。

        原版 `no_show_frames = (scene[:,:,xyidx[0]] == 0).sum(dim=0)`：
        scene 恒为 3 维 (帧, 槽位, 通道)，取通道用**一个**下标 `scene[:, :, c]`。
        这里只在原版基础上把判据从"x 为 0"改成"xy 两轴同时为 0"（米制坐标是浮点，
        空槽补零行两轴恒为 0；真车坐标不可能两轴同时恰好为 0）。
        """
        zero = scene[..., self.xyidx[0]] == 0
        for i in self.xyidx[1:]:
            zero = zero & (scene[..., i] == 0)
        no_show_frames = zero.sum(dim=0)
        # scene 是 (帧, 槽位, 通道)：槽位是 size(1)（size(2) 是通道数，写反会变成 [1,7,1]）
        no_show_frames = (no_show_frames < self.sl//2//self.dwn_smple).view(1, scene.size(1), 1)
        return no_show_frames

    def augmentation(self, num): # 数据增强（打乱顺序） it works with permuting the order of the users in the scene  "num" times
        len = self.Scene.size(0)
        extenstion = torch.arange(self.NUsers, self.Nnodes, device=self.data_device)
        for i in range(num):
            # Now we need to permute the rows of the Scene and the Target based on the order
            for n in range(len):
                order0 = torch.randperm(self.NUsers, device=self.data_device)
                # 随机排列实际车辆的序号
                order = torch.cat((order0, extenstion), dim=0)
                # 后面接上空位
                newscene = self.Scene[n] # 按新顺序重排
                zones = [z[order0] for z in self.Zones[n]]
                newtarget = self.Target[n]
                newscene = newscene[:,order]
                newtarget = newtarget[:,order]
                # 【重构】掩码直接从重排后的数据现算（比按同一 order 重排更稳，
                # 因为重排后"哪一帧有车"的分布本来就跟着数据走）
                self.addnew(newscene, newtarget, zones, [], self.Fr[n], self.NUsers[n])
        
    def addnoise(self, multiply, mx, ratio): # 数据增强（加噪声） this adds noise "multiply" times to the scene, it works by mx amplitude and probability of ratio
        """给训练集坐标加噪声（只加 Scene，不加 Target：与原版一致）。

        mx 仍按「像素格」语义给出（config 的 noise_amp=3），这里乘 px_per_m 折算成米
        ⇒ 与改造前扰动量级一致（3 格 = 0.45 m）。噪声改成连续均匀分布，
        因为米制坐标是浮点，再用 randint(0,1) 会退化成"只加 0~0.15 m"。
        """
        ss = self.Scene.size()
        init_scene = self.Scene.clone()
        init_Adj_Mat_Scene = self.Adj_Mat_Scene.clone()
        init_Target = self.Target.clone()
        mask = torch.zeros_like(init_scene)
        for i in self.xyidx:                    # 逐列赋值，不用 x[..., [0,1]]（会多扩一维）
            mask[:, :, :, i] = 1
        mask = mask * (init_scene!= 0)
        amp = max(1e-6, float(mx) * self.px_per_m)               # 米

        for i in range(multiply):
            # 【P2】噪声张量必须与 init_scene 同设备（CPU），否则会 device mismatch
            #
            # ⚠ 噪声必须是零均值。原实现用 torch.rand(...)*amp，取值 [0, amp) 只增不减，
            #   于是每辆车都凭空多出一段朝 +x/+y 的匀速漂移：
            #     单轴期望偏移 = amp/2 × (1−ratio) = 0.45/2 × 0.5 = 0.1125 m/帧
            #     合成每帧位移偏移 ≈ 0.199 m/步（≈7.2 km/h）
            #   运动分支正是从这段被污染的历史拟合速度，再外推 30 步 ⇒ 位置偏 5.96 m。
            #   实测后果：训练集第 1 轮 ADE 3.910 m，而验证集（不加噪）只有 0.998 m，
            #   同一份代码、同一个损失，差距全部来自这个单边偏置。
            #   改成 [−amp, +amp) 的对称均匀噪声后期望为 0，只增加方差、不引入漂移。
            noise = (torch.rand(ss, device=self.data_device) - 0.5) * 2.0 * amp
            rand = torch.rand(ss, device=self.data_device) > ratio
            noisy_scene = init_scene + noise * rand * mask
            self.Scene = torch.cat((self.Scene, noisy_scene), dim=0)
            self.Adj_Mat_Scene = torch.cat((self.Adj_Mat_Scene, init_Adj_Mat_Scene), dim=0)
            self.Target = torch.cat((self.Target, init_Target), dim=0) # 目标不加噪；如需加，从 noisy_scene 重算
            # 【重构】掩码同步复制（加噪不改变"有没有车"，只是坐标扰动）
            self.Input_Valid = torch.cat((self.Input_Valid, self.Input_Valid[:init_scene.size(0)]), dim=0)
            self.Target_Valid = torch.cat((self.Target_Valid, self.Target_Valid[:init_scene.size(0)]), dim=0)



    def ExtractFeatures(self, fullscene): # 特征工程（通道由 utilz/features.py 决定）
        """返回 (T, N, NFeatures + Σ启用组通道数)。

        米制第一版：派生特征注册表为空 ⇒ 原样返回 7 列（BBx,BBy,Zone,Tr1..Tr4，单位米）。
        以后要加特征请改 utilz/features.py 的 REGISTRY（含通道数），这里不用动。
        """
        return build_features(fullscene, self.config)


    def Adjacency(self, Scene, Zone, NObjs): # 计算车辆之间的空间关系矩阵 Create the adjacency matrix for the Scene agents, the values are the normalized inverse of the distance between the agents
        # 每两辆车之间的距离用一个 0~1 之间的值表示，值越大表示关系越紧密
        # 【P2】与数据容器保持一致放 CPU —— 这个函数为每个样本、每帧新建一个 Nnodes×Nnodes
        # 的矩阵，放 GPU 会在数据增强阶段吃掉大量显存（且结果最终要 cat 进 CPU 容器）。
        Adj_mat = torch.zeros(Scene.size(0), self.Nnodes, self.Nnodes, device=self.data_device) + self.epsilon
        # 初始化邻接矩阵

        Kmat0 = ((Zone[:, :NObjs]!=200) & (Zone[:, :NObjs]!=100)).float()
        # 找出哪些车辆不在禁区内
        Kmat = torch.mul(Kmat0.unsqueeze(2), Kmat0.unsqueeze(1)) 

        xy = Scene[:, :NObjs, self.xyidx]        # 取出 xy 两列（这里多出的那一维正是我们要的）
        diff = xy.unsqueeze(2) - xy.unsqueeze(1)
        # 计算每两辆车之间的坐标差向量（单位：米）

        # Invsqr_dist = torch.sum(diff**2, dim=3).pow(-1).tanh().pow(0.5)
        # 【P3】邻接归一化尺度必须用"场景的米制跨度"。
        # 原来 px_per_m=0.15 时 px_per_m*input_grid_size = 153.6 m，恰好≈场景宽度；
        # 改用 Xreal/Yreal 后 px_per_m=1.0，该式会变成 1024，所有距离被压成 ~0，
        # 邻接矩阵退化为全 1（所有车都"紧贴"在一起），DAAG 的图注意力就失去意义。
        # 优先读 adjacency_scale_m；缺省时退回旧式，保持向后兼容。
        scale = float(self.config.get('adjacency_scale_m', 0.0) or 0.0)
        if scale <= 0:
            scale = max(1e-6, self.px_per_m * self.input_grid_size)  # 归一化尺度：整幅图像的米数（原版=1024 格）
        Invsqr_dist = torch.sum((diff/scale)**2, dim=3).sqrt() # 计算归一化距离
        Invsqr_dist = torch.exp(-Invsqr_dist)
        Adj_mat[:, :NObjs, :NObjs] = torch.mul(Invsqr_dist, Kmat)
        # torch.mul：逐元素相乘——>都在正常区域则正常计算邻接值，至少一个在禁区（Kmat=0）则屏蔽
        return Adj_mat


    def load_class(self, path, cmnt): # 硬盘存取 It usually takes time preparing the dataset, so it's better to save it and load it later
        # 【P2】一律加载到 CPU：数据常驻 GPU 会在 dwn_smple=1 时把显存吃光。
        # 训练时 train.py 会把每个 batch 搬到 config['device']，与这里的存放位置无关。
        self.Scene = torch.load(os.path.join(path, cmnt, 'Scene.pt'), map_location='cpu', weights_only=True)
        self.Zones = torch.load(os.path.join(path, cmnt, 'Zones.pt'), map_location='cpu', weights_only=True)
        self.ID = torch.load(os.path.join(path, cmnt, 'ID.pt'), map_location='cpu', weights_only=True)
        self.Fr = torch.load(os.path.join(path, cmnt, 'Fr.pt'), map_location='cpu', weights_only=True)
        self.Adj_Mat_Scene = torch.load(os.path.join(path, cmnt, 'Adj_Mat_Scene.pt'), map_location='cpu', weights_only=True)
        self.NUsers = torch.load(os.path.join(path, cmnt, 'NUsers.pt'), map_location='cpu', weights_only=True)
        self.Target = torch.load(os.path.join(path, cmnt, 'Target.pt'), map_location='cpu', weights_only=True)
        # 【重构】两份掩码；旧缓存没有这两个文件时按坐标现算，保证向后兼容
        _iv = os.path.join(path, cmnt, 'Input_Valid.pt')
        _tv = os.path.join(path, cmnt, 'Target_Valid.pt')
        self.Input_Valid = (torch.load(_iv, map_location='cpu', weights_only=True)
                            if os.path.isfile(_iv) else self._occupancy_batch(self.Scene))
        self.Target_Valid = (torch.load(_tv, map_location='cpu', weights_only=True)
                             if os.path.isfile(_tv) else self._occupancy_batch(self.Target))

    def _occupancy_batch(self, X):
        """[B, 帧, 槽位, 通道] → [B, 帧, 槽位] bool。"""
        keep = X[..., self.xyidx[0]] != 0
        for _i in self.xyidx[1:]:
            keep = keep | (X[..., _i] != 0)
        return keep

    def save_class(self, path, cmnt): # 硬盘存取 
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
        # 【重构】两份掩码一并落盘
        torch.save(self.Input_Valid, os.path.join(path, cmnt, 'Input_Valid.pt'))
        torch.save(self.Target_Valid, os.path.join(path, cmnt, 'Target_Valid.pt'))

    def __len__(self):
        return self.Scene.size(0)
    
    def __getitem__(self, idx):
        # 【重构】把两份掩码一起给出，供 prep_model_input 使用
        return (self.Scene[idx], self.Target[idx], self.Adj_Mat_Scene[idx],
                self.Input_Valid[idx], self.Target_Valid[idx])
    
    

def Scene_Process(Scenetr, Scenetst, Sceneval, Traffic_data, config):
# 把 CSV 数据切分成训练/测试/验证三个数据集
# Scenetr：训练集容器，Scenetst：测试集容器，Sceneval：验证集容器
    Nnodes = config['Nnodes']
    NFeatures = config['NFeatures']
    sl = config['sl']
    future = config['future']
    sw = config['sw']
    sn = config['sn']
    Columns_to_keep = config['Columns_to_keep']
    Seed = not config['generate_data']
    ct = config['ct']
    # 【P2】数据构建全程在 CPU：这个函数会逐帧 stack 出整个 scenelet，
    # 用 GPU 会把显存吃光（曾出现 15.14 GiB 分配失败）。训练时 batch 才搬到 GPU。
    device = torch.device('cpu')
    Nusers = Nnodes                       # 每帧至少补齐到这个车辆数（原为独立键 Nusers，恒等于 Nnodes）
    
    scenelet_len = sl + future + sn*sw # Maximum number of frames in a scenelet
    scenelets = int((max(Traffic_data['Frame']) - min(Traffic_data['Frame']) + 1) // scenelet_len)
    # 【重构】原来是 0.9/0.1 划分 ⇒ val_size 恒为 0，验证集根本不存在，
    # 导致早停只能看训练集 loss（那是错的）。改成 70/15/15，与同学版一致。
    train_ratio = float(config.get('train_ratio', 0.70))
    val_ratio = float(config.get('val_ratio', 0.15))
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError('train_ratio/val_ratio 必须为正且和小于 1，当前 %r / %r'
                         % (train_ratio, val_ratio))
    if scenelets < 3:
        raise ValueError('至少需要 3 个 scenelet 才能切出 train/val/test，当前 %d' % scenelets)
    train_size = max(1, int(train_ratio * scenelets))
    val_size = max(1, int(val_ratio * scenelets))
    test_size = scenelets - train_size - val_size
    if test_size < 1:
        raise ValueError('划分后测试集为空（scenelets=%d）' % scenelets)
    savelog(f"Train size: {train_size}, Validation size: {val_size}, Test size: {test_size} "
            f"(ratio {train_ratio}/{val_ratio}/{1-train_ratio-val_ratio:.2f})", ct)
    if Seed: # generate_data = false → 加载之前的索引（可复现）
        savelog("Using seed for random split", ct)
        indices = torch.load(os.path.join(os.getcwd(),'Pickled',f'indices.pt'))
    else: # generate_data = true → 随机生成新索引
        savelog("Randomly splitting the data", ct)
        indices = torch.randperm(scenelets) # To avoid data leakage, seed selects between the scenelet_len frames, so sliding window does not affect it
        

    Traffic_data = torch.tensor(Traffic_data.values, dtype=torch.float32, device=device)
    DFindx, DFindxtmp = 0, 0 # We sweep through the first frame to the last frame
    IDs = []
    Zones = []
    Fr = []
    Scene = []
    for fr in range(int(min(Traffic_data[:,0])), int(max(Traffic_data[:,0]))): # 遍历每一帧
        DFindxtmp = DFindx # 记录当前帧的起始位置
        rows = torch.empty(0, NFeatures, dtype=torch.float32, device=device) # Nnodes and NFeatures are predefined fixed values
        while Traffic_data[DFindx,0] == fr:
            DFindx += 1 # 帧号在 CSV 的第 0 列-跳过所有属于当前帧的行

        rows = Traffic_data[DFindxtmp:DFindx, Columns_to_keep] # We only keep the columns that we need
        # 提取当前帧所有车辆的 7 个保留列
        Fr.append(fr)  # 记录帧号 We keep the track of the frame number
        IDs.append(Traffic_data[DFindxtmp:DFindx, 1]) # 记录车辆 ID
        Zones.append(Traffic_data[DFindxtmp:DFindx, 11]) # 记录区域
        while rows.size()[0] < Nusers:  # # 如果当前帧车辆数 < 32-This is to make sure that rows is [Nnodes, NFeatures]
            rows = torch.cat((rows, torch.zeros(1, NFeatures, device=device)), dim=0)
            # 用全 0 行填充，直到凑满 32 行

        Scene.append(rows) # 把当前帧存入缓冲区
        if len(Scene) % scenelet_len == 0: # # 累计满帧 → 开始处理-This only happens after each scenelet_len frames
            trORtst = checktstvstr(fr, indices, scenelet_len, train_size, test_size) # Find if the Scene belongs to train, test, or validation
            # 根据帧号判断当前场景属于训练集、测试集还是验证集

            Scene = torch.stack(Scene, dim=0).to(device=device)
            # [100 个 [32, 24] 张量] → [100, 32, 24]

            Scene, Zones, IDs, NObjs = ConsistensyCheck(Scene, Zones, IDs, Nnodes, NFeatures) # Now we sort the agents to be on the same row in the whole Scene
            # 联动下方函数ConsistensyCheck，对齐车辆 ID → 同一车在不同帧排在同一行
            if trORtst == 1: # test
                Scenetst.Slide_(Scene, Zones, IDs, Fr, NObjs)
            if trORtst == 0: # train
                Scenetr.Slide_(Scene, Zones, IDs, Fr, NObjs)
            elif trORtst == 2: # validation
                Sceneval.Slide_(Scene, Zones, IDs, Fr, NObjs)

            Scene = []
            Fr = []
            IDs = []
            Zones = []
            # 清空缓冲区，准备下一组 100 帧

    torch.save(indices, os.path.join(os.getcwd(),'Pickled',f'indices.pt'))
    return Scenetr, Scenetst, Sceneval

def ConsistensyCheck(Scene, Zones, IDs, Nnodes, NFeatures): # 车辆 ID 对齐-Makes sure that the rows related to the same ID are in the same order in the  whole lists
    globlist = torch.cat(IDs, dim=0).unique() # Base list to compare the rest of the lists
    # cat → 合并所有帧的ID → unique → 去重 → [车A, 车B, 车C]
    len_globlist = max(len(globlist), Nnodes)
    device = Scene.device
    SortedScene = []
    SortedZones = []
    SortedIDs = []

    for k, ids in enumerate(IDs): # 遍历每一帧-IDs are spread over the frames, we need to sort them frame by frame
        Sc = torch.zeros(len_globlist, NFeatures, dtype=Scene.dtype, device=device) # tmp Scene which will be sorted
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



def checktstvstr(fr, indices, scenelet_len, train_size, test_size):
    for indx , i in enumerate(indices): # 遍历随机排列的索引
        if i == fr//scenelet_len-1: # 找到当前帧属于第几个 scenelet
            break
    if indx <= train_size: # 前 90% → 训练
        return 0 # train
    elif indx > train_size and indx <= train_size + test_size: # 接着 5% → 测试
        return 1 # test
    else: # 最后 5% → 验证
        return 2 # validation

def DataLoader_Scene(datasettr, datasettst, datasetval, batch_size):
    # 【修复】训练集必须 shuffle。
    # 原来 shuffle=False：数据只在 addnoise/augmentation 阶段被打乱一次，之后每个 epoch
    # 都以完全相同的顺序喂入 —— 于是同一批加噪副本连成整块、batch 内样本高度相关，
    # 梯度方向严重偏置。实测表现为 val loss 第 1 轮就达到最优、之后持续劣化。
    # 测试/验证保持 shuffle=False：评测结果需要可复现，且指标是跨 batch 累加分子分母，
    # 顺序不影响结果。
    train_loader = DataLoader(datasettr, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(datasettst, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(datasetval, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, val_loader
# 三个 Scenes 实例（训练/测试/验证）包装成 PyTorch 的 DataLoader，让模型可以批量读取数据
# batch_size：从 config 读取，默认 128	每次取出 128 个样本
# shuffle False：不打乱数据


def loadcsv(frmpath, Header, trjpath = None):
    """读 CSV 并按 Header 命名列。

    【修复】只读取前 len(Header) 列。
    有些数据集（如 SinD_v2_full_merged.csv）在 14 个标准列之后还追加了派生特征列，
    直接 pd.read_csv 会读出 24 列，再 df.columns = Header(14 个) 就抛
    "Length mismatch: Expected axis has 24 elements, new values have 14 elements"。
    用 usecols 限定列数既解决命名不一致，也省掉读入无用列的内存
    （1,490 万行 × 10 列约 1.2 GB）。
    """
    n_col = len(Header)
    df = pd.read_csv(frmpath, dtype=float, usecols=range(n_col))  # 只读前 n_col 列
    df.columns = Header
    if trjpath is not None:
        trj = pd.read_csv(trjpath, dtype =float)
        return df, trj
    return df
# dtype=float：把所有列读成浮点数。这是为了后续能直接转成 PyTorch 张量
# df.columns = Header：CSV 文件本身没有列名，这里手动指定。


def load_model(path):
    """从磁盘加载完整模型对象（torch.load）。

    注意：main.py 的 `if config['Load_Model']` 分支调用的是 torch.load + load_state_dict，
    并不经过本函数；这里保留它只是为了让 utilz.utils 的几个小工具保持完整可 import。
    """
    return torch.load(path)


def count_parameters(model):
    """统计"可训练"参数量（requires_grad=True 才计入），main.py 打印参数量用的就是它。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def savelog(log, ct): # appends the log to the existing log file while keeping the old logs
    # if the log file does not exist, create one
    print(log) # 先打印到控制台
    if not os.path.exists(os.path.join(os.getcwd(),'logs')): # 如果 logs/ 目录不存在，就创建它
        os.mkdir(os.path.join(os.getcwd(),'logs'))
    with open(os.path.join(os.getcwd(),'logs', f'log-{ct}.txt'), 'a') as file:
        file.write('\n' + log) # 追加写入到 logs/log-{时间戳}.txt
        file.close()


if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
