
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.modules import *
from models.motion import MotionResidualHead

# 第一层 ==================================
# 说明：早前尝试过"运动历史编码器"（把最近 K 帧相对位移编码后与位置嵌入相加），
# 因位置表示随后进入 DAAG 的 exp(score)（modules.py 里 score 近似随输入范数平方增长）
# 而两次在训练中途梯度爆炸成 NaN，已整体删除，改用输入特征通道（utilz/features.py）。
# 第二层
# 处理车辆的位置坐标（BBx、BBy）
# 用 DAAG 建模车辆间空间交互，用时序卷积捕捉时间运动模式
class Positional_Encoding_Layer(nn.Module):
    def __init__(self, hidden_size, num_att_heads, xy_indx, pos_embedding_dim,pos_embedding_dict_size, nnodes, sl, dropout=0.2, px_per_m=0.15, index_grid_size=1024,
                 coord_origin_m=None, coord_scale_m=None, coord_mlp=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.xy_indx = xy_indx
        # 米制：Scene 里坐标已经是**米**。
        # px_per_m / index_grid_size 只在 coord_mlp=False 的旧 Embedding 回退分支里用到，
        # 当前主线 coord_mlp=True，这两个值不参与计算。
        self.px_per_m = float(px_per_m)
        self.index_grid_size = int(index_grid_size)

        # ---------------- P2：坐标编码方式 ----------------
        # coord_mlp=False（默认）：原做法 —— 米 → 整数行号 → Embedding 查表。
        #   缺点：坐标被量化到 0.15 m（信息损失），且 1024 行词表会被 clamp 截断。
        # coord_mlp=True：直接对连续米坐标做 (x - origin) / scale 归一化，再过一个小 MLP。
        #   好处：无损、无截断、参数量更少（1024*128*2 = 262144 → 2*192+... 约 5 万）。
        # 归一化用固定常数（不是可学习的）——保持与同学版一致，避免额外自由度。
        self.coord_mlp = bool(coord_mlp)
        if self.coord_mlp:
            origin = coord_origin_m if coord_origin_m is not None else [0.0] * len(xy_indx)
            scale = coord_scale_m if coord_scale_m else 1.0
            self.register_buffer('coord_origin',
                                 torch.as_tensor(origin, dtype=torch.float32))
            self.register_buffer('coord_scale',
                                 torch.as_tensor(
                                     scale if isinstance(scale, (list, tuple))
                                     else [float(scale)] * len(xy_indx),
                                     dtype=torch.float32))
            d = 2 * hidden_size
            self.coord_encoder = nn.Sequential(
                nn.Linear(len(xy_indx), d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
                # ★ 末尾必须有 LayerNorm：输出直接进 DAAG_Layer，而 DAAG 里有 exp(score)。
                #   score ≈ ‖q‖·‖k‖ 平方增长，若这里不把范数压到 O(1)，
                #   exp 会溢出 → 梯度 nan → 训练报废（实测 sanitize 9737 次）。
                #   文件头部"运动历史编码器"那段注释记录的正是同一个坑。
                nn.LayerNorm(d),
            )
        else:
            # Embeddings of the positional features 坐标 Embedding 列表
            self.Postional_embeddings = nn.ModuleList() # nn.ModuleList：专门管理多个子模块的列表
            for i in range(len(xy_indx)):
                self.Postional_embeddings.append(nn.Embedding(pos_embedding_dict_size[i], pos_embedding_dim[i], padding_idx=0))
            # nn.Embedding：将离散整数映射为稠密向量，两个embedding层，对应BBX与BBy

        # Temporal Convolution and Positional Attention layers 时间卷积层和位置注意力层
        self.TemporalConv = TemporalConv(2*hidden_size, sl)
        # 时序卷积层-TemporalConv 定义在 modules.py。输入 [B*32, 15, 256]，三个并行的 Conv1d 在不同时间分辨率下提取运动模式，三路相加后输出 [B*32, 15, 256]
        self.Position_Att = nn.MultiheadAttention(embed_dim= 3*hidden_size, num_heads=num_att_heads, batch_first=True)
        # 时间维度自注意力：每个时间步看到所有时间步
        self.Pos_FF = FeedForwardNetwork(d_model= 3*hidden_size, out_dim=3*hidden_size)
        # FFN层，调用自modules.py，对每个时间步独立做非线性变换，捕捉特征之间的复杂关系
        self.Position_Rezero = nn.Parameter(torch.zeros(3*hidden_size))
        # 控制自注意力残差的权重。初始为 0 → 注意力输出完全被忽略 → 只有原始信号通过。随着训练逐渐增大 → 注意力逐渐参与

        # The recent results showed that placing DAAG layer here is more efficient than putting it after the Encoder-实验证明，DAAG 放在 Embedding 之后、Encoder 之前，比放在 Encoder 之后效果更好
        # DAAG 图注意力层-定义在 modules.py，是模型的核心创新
        self.DAAG = DAAG_Layer(in_features=2*hidden_size, out_features=2*hidden_size, n_heads= num_att_heads, n_nodes = nnodes, concat=True)
        # 对于每个时间步的 32 辆车，DAAG 计算它们之间的注意力分数，考虑邻接矩阵中的距离信息，生成融合了周围车辆信息的节点表示
        
        # 位置嵌入本身恒等于 2*hidden_size（连续特征走 Traffic 分支，不占这里）
        if not self.coord_mlp:
            assert sum(pos_embedding_dim) == 2 * hidden_size, (
                '位置嵌入维度必须等于 2*hidden_size=%d，当前 sum(pos_embedding_dim)=%d'
                % (2 * hidden_size, sum(pos_embedding_dim)))


        self.dropout = nn.Dropout(dropout)

    def forward(self, Scene, Scene_mask, adj):
        B, SL, Nnodes, _ = Scene.size()

        # ---- P2：坐标编码 ----
        xy = Scene[:, :, :, list(self.xy_indx)].float()          # [B,SL,N,2] 米
        if self.coord_mlp:
            # 连续坐标直接归一化后过 MLP：无量化、无词表截断
            norm_xy = (xy - self.coord_origin.view(1, 1, 1, -1)) / self.coord_scale.view(1, 1, 1, -1)
            Pos_embd = self.coord_encoder(norm_xy)               # [B,SL,N,2H]
            # ★ 空槽显式置零：坐标 (0,0) 归一化后不是 0，过 MLP 会得到非零向量，
            #   不加这句会让空槽污染 DAAG 的图注意力。
            alive = ((xy[..., 0] != 0) | (xy[..., 1] != 0)).unsqueeze(-1).to(Pos_embd.dtype)
            Pos_embd = Pos_embd * alive
        else:
            # 原做法：米 → 行号 → Embedding
            positional_embedding = []
            for n, indx in enumerate(self.xy_indx):
                idx = torch.round(Scene[:,:,:,indx] / self.px_per_m).clamp_(0, self.index_grid_size - 1).long()
                positional_embedding.append(self.Postional_embeddings[n](idx))
            Pos_embd = torch.cat(positional_embedding, dim=-1)



        # DAAG layer
        Pos_embd = self.DAAG(Pos_embd, adj) 
        # 在 32 辆车之间做图注意力

        Pos_embd = Pos_embd.permute(0,2,1,3).reshape(B*Nnodes, SL, 2*self.hidden_size) 
        # 重塑形状 + 时序卷积-为什么合并 B 和 Nnodes？
        # 因为每个节点的时间序列是独立的，卷积操作可以在合并后的维度上进行，节省计算资源，同时保持每个节点的时间特征。
        # 后续的 TemporalConv 和 MultiheadAttention 都是在每辆车的时间序列上独立操作的。合并后，把 32 辆车当作独立的训练样本处理，batch size 从 B 变成 B×32


        # Leaky_Residual 
        Leaky_residual = self.TemporalConv(Pos_embd)  # 时序卷积
       # Leaky ：时序卷积的输出不是替代原始特征，而是泄漏到旁边
        Pos_embd= torch.cat((Pos_embd,Leaky_residual), dim=-1)

        # Positional Encoding + Attention 位置编码 + 自注意力
        Pos_embd = Pos_embd + positional_encoding(Pos_embd, 3*self.hidden_size)
        # positional_encoding() 定义在 modules.py
        Pos_embd_att = self.Position_Att(Pos_embd , Pos_embd , Pos_embd, need_weights=False, key_padding_mask = Scene_mask)[0] #key_padding_mask = src_mask
        # 三个输入都是 Pos_embd 自身，所以是自注意力——每个时间步关注其他所有时间步
        # Scene_mask 来自 modules.py 的 create_src_mask()，标记哪些时间步在该车辆上是空位，让注意力机制忽略它们


        Pos_embd = self.Position_Rezero*Pos_embd_att + Pos_embd
        # Rezero 残差：注意力输出 × 可学习系数 + 原始输入


        Pos_embd = self.dropout(Pos_embd)
        return Pos_embd, Leaky_residual
# =========================================

# 第三层 ==================================
class Traffic_Encoding_Layer(nn.Module):
    def __init__(self, hidden_size, num_att_heads, Traffic_indx, trf_embedding_dim, trf_embedding_dict_size, Num_linear_inputs, Linear_indx, dropout = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.Traffic_indx = Traffic_indx
        self.Linear_indx = Linear_indx

        self.Linear_Embedding_dim = 2*hidden_size - sum(trf_embedding_dim)

        # Embeddings of the Traffic features
        self.Traffic_embeddings = nn.ModuleList()
        for i in range(len(Traffic_indx)):
            self.Traffic_embeddings.append(nn.Embedding(trf_embedding_dict_size[i], trf_embedding_dim[i], padding_idx=0))
         # i = 0~4，对应5个特征：车辆所在区域+东、西、南、北四个方向的红绿灯
        
        # For the Linear features, we consider the followinng fully connected layers
        #
        # ⚠ Num_linear_inputs == 1 时不能加 LayerNorm：LayerNorm 在长度为 1 的最后一维上
        #   均值就是元素自身、方差为 0，输出恒等于 0，通道信息被彻底抹掉。
        #   本项目的米制极简布局（NFeatures=7、无派生特征）正好是这种情况：
        #   layout.resolve() 把 Zone 挪进线性分支，Linear_indx=[2]，Num_linear_inputs=1，
        #   于是 Zone（实测 0~9 十个取值、分布均匀）在网络里恒为 0，等于没有这个特征。
        #   单通道时直接跳过 LayerNorm，让取值原样进入 Linear。
        self.LE_LN1 = None if Num_linear_inputs <= 1 else nn.LayerNorm(Num_linear_inputs)
        self.Linear_Embedding1 = nn.Linear(Num_linear_inputs, self.Linear_Embedding_dim)
        self.LE_LN2 = nn.LayerNorm(self.Linear_Embedding_dim)
        self.Linear_Embedding2 = nn.Linear(self.Linear_Embedding_dim, self.Linear_Embedding_dim)
        self.LE_LN3 = nn.LayerNorm(self.Linear_Embedding_dim)
        self.Linear_Embedding3 = nn.Linear(self.Linear_Embedding_dim, self.Linear_Embedding_dim)
        # 3 层 MLP，每层结构：LayerNorm → Linear → LeakyReLU → Rezero 残差
        
        # Traffic Attention
        self.Traffic_Att = nn.MultiheadAttention(embed_dim= 3*hidden_size, num_heads=num_att_heads, batch_first=True)
        self.Traffic_FF = FeedForwardNetwork(d_model=3* hidden_size, out_dim=3* hidden_size)
        # FFN，来自modules.py
        self.LE_Rezero2 = nn.Parameter(torch.zeros(self.Linear_Embedding_dim))
        self.LE_Rezero3 = nn.Parameter(torch.zeros(self.Linear_Embedding_dim))

        self.Traffic_Rezero = nn.Parameter(torch.zeros(3*hidden_size)) # 可训练残差系数，初始全零
        self.dropout = nn.Dropout(dropout)

    def forward(self, Scene, Scene_mask, Leaky_residual):
        B, SL, Nnodes, _ = Scene.size()

        # Embedding the Traffic features
        Traffic_embedding = []
        for n, indx in enumerate(self.Traffic_indx):
            Traffic_embedding.append(self.Traffic_embeddings[n](Scene[:,:,:,indx].long()))
        Trf_embd = torch.cat(Traffic_embedding, dim=-1)
        # Linear Embedding 线性嵌入
        Lin_raw = Scene[:,:,:,self.Linear_indx]
        if self.LE_LN1 is not None:          # 单通道时 LE_LN1 为 None（会恒输出 0）
            Lin_raw = self.LE_LN1(Lin_raw)
        Lin_embd = Lin_raw
        Lin_embd1 = self.Linear_Embedding1(Lin_embd)
        Lin_embd2 = self.LE_Rezero2* self.Linear_Embedding2(F.leaky_relu(Lin_embd1)) + Lin_embd1
        Lin_embd = self.LE_Rezero3* self.Linear_Embedding3(F.leaky_relu(Lin_embd2)) + Lin_embd2

        Trf_embd = torch.cat((Trf_embd, Lin_embd), dim=-1).reshape(B*Nnodes, SL, 2*self.hidden_size)
        Trf_embd = torch.cat((Trf_embd, Leaky_residual), dim =-1)
        # 拼接+重塑-Leaky_residual 来自第一层的 TemporalConv 输出，它包含了：
        # 位置信息：通过 TemporalConv 从坐标中提取的运动模式
        # 速度信息：时间卷积捕捉的连续帧间变化

        
        # Traffic Attention
        Trf_embd = Trf_embd + positional_encoding(Trf_embd, 3*self.hidden_size)
        # 源自modules.py的positional_encoding() 生成 [15, 384] 的正余弦位置编码矩阵，广播加到 Trf_embd 上
        Trf_embd_att = self.Traffic_Att(Trf_embd, Trf_embd, Trf_embd, key_padding_mask = Scene_mask)[0] #key_padding_mask = src_mask
        # Q=K=V → 自注意力
        Trf_embd = self.dropout(self.Traffic_Rezero*Trf_embd_att + Trf_embd)
        # Rezero 残差：注意力贡献 × 可学习系数（初始0）+ 原始信号
        Trf_embd = self.Traffic_FF(Trf_embd)
        # 定义自FFN（modules.py）：对每个时间步独立做非线性变换，捕捉特征之间的复杂关系
        Trf_embd = self.dropout(Trf_embd)
        return Trf_embd
# =========================================

# 第三层 ==================================
class Mixed_Attention_Layer(nn.Module): # 任务：把前两层的输出融合起来
    def __init__(self, hidden_size, num_att_heads):
        super().__init__()
        self.Mixed_Att = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_att_heads, batch_first=True)
        self.Mixed_FF = FeedForwardNetwork(d_model=hidden_size, out_dim=hidden_size)
        self.Mixed_Rezero = nn.Parameter(torch.zeros(hidden_size)) # 注意力残差系数
        self.Mixed_Rezero2 = nn.Parameter(torch.zeros(hidden_size)) # FFN 残差系数
        self.dropout = nn.Dropout(0.15)
        
    def forward(self, Pos_embd, Traffic_embd, Scene_mask):
        # Pos_embd：第一层输出：位置+运动信息
        # Traffic_embd：第二层输出：交通+速度信息
        # Scene_mask：掩码，标记哪些时间步是空位
        # Cross Attention
        Att_mixed = self.Mixed_Att(Pos_embd, Traffic_embd, Traffic_embd, key_padding_mask = Scene_mask, need_weights=False)[0] #key_padding_mask = src_mask

        Mixed = self.Mixed_Rezero*Att_mixed + Pos_embd # 第一个残差连接
        Mixed_FF = self.Mixed_FF(Mixed) # FFN
        Mixed = Mixed + self.Mixed_Rezero2*Mixed_FF # 第二个残差连接
        Mixed = self.dropout(Mixed)
        return Mixed

class Encoder_DAAG(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config['hidden_size']
        num_heads = config['num_heads']
        self.xy_indx = config['xy_indx']
        self.Traffic_indx = config['Traffic_indx']
        # self.Linear_indx = [x for x in list(range(config['input_size'])) if x not in self.xy_indx + self.Traffic_indx]
        self.Linear_indx = config['Linear_indx']
        # 这六行把配置参数读到类里，供后续使用

        # 三个子层
        self.Positional_Encoding_Layer = Positional_Encoding_Layer(hidden_size=self.hidden_size, num_att_heads=num_heads,
                                                                xy_indx=self.xy_indx, pos_embedding_dim=config['pos_embedding_dim'],
                                                                pos_embedding_dict_size=config['pos_embedding_dict_size'],
                                                                nnodes=config['Nnodes'], sl=config['sl'] // config['dwn_smple'],
                                                                px_per_m=config.get('px_per_m', config.get('coord_scale', 0.15)),
                                                                index_grid_size=int(config.get('input_grid_size', 1024)),
                                                                coord_origin_m=config.get('coord_origin_m'),
                                                                coord_scale_m=config.get('coord_scale_m'),
                                                                coord_mlp=bool(config.get('coord_mlp', False)))
        self.Traffic_Encoding_Layer = Traffic_Encoding_Layer(hidden_size = self.hidden_size,
                                                             num_att_heads = num_heads, Traffic_indx = self.Traffic_indx, trf_embedding_dim = config['trf_embedding_dim'],
                                                             trf_embedding_dict_size = config['trf_embedding_dict_size'], Num_linear_inputs = len(self.Linear_indx),
                                                             Linear_indx = self.Linear_indx)
        self.Mixed_Att_Layer = Mixed_Attention_Layer(hidden_size = 3*self.hidden_size, num_att_heads = num_heads)


    def forward(self, Scene, Scene_mask, Adj_mat):
        Pos_embd, Leaky_Res = self.Positional_Encoding_Layer(Scene, Scene_mask, Adj_mat)
        # 第一层：位置编码
        Traffic_embd = self.Traffic_Encoding_Layer(Scene, Scene_mask, Leaky_Res)
        # 第二层：交通编码（接收第一层的 Leaky_Res）
        Mixed = self.Mixed_Att_Layer(Pos_embd, Traffic_embd, Scene_mask)
        # 第三层：交叉注意力融合
        return Mixed





class HDAAGT(nn.Module):
    """HDAAGT 主干 + 运动残差头。

    数据流：
        Scene [B,SL,N,F] ──encoder(DAAG+TempConv+Attn)──> [B*N,SL,3H]
                        └─ 主干只负责车辆间的交互与时序模式

        coords [B,SL,N,2] ──MotionResidualHead──> pred [B,T,N,2]
                        └─ 运动分支只负责这辆车会往哪走（车体系残差 + 匀速基线）

    两条支路在预测层面解耦：主干不直接输出坐标，运动头不依赖主干的隐状态，
    因此任一支路都可以单独替换/消融/单测。
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = int(config['hidden_size'])
        self.history_steps = int(config['sl']) // int(config['dwn_smple'])
        self.future_steps = int(config['future']) // int(config['dwn_smple'])
        self.encoder = Encoder_DAAG(config)
        self.motion = MotionResidualHead(config)

    def forward(self, scene, src_mask, adj_mat, baseline_inputs=None):
        """返回 {'pred': [B,T,N,2] 米, 'baseline', 'anchor', 'velocity', 'local_residual'}。

        baseline_inputs = (coords_m, input_valid)，均取自**未改动**的原始历史：
          coords_m    : [B, SL, N, 2] 米
          input_valid : [B, SL, N]    bool
        """
        if baseline_inputs is None:
            raise ValueError('必须传 baseline_inputs=(coords_m, input_valid)；'
                             '运动分支要用原始历史坐标算基线，不能用主干隐状态代替。')
        coords_m, input_valid = baseline_inputs[0], baseline_inputs[1]

        # 主干：DAAG 建模车辆间空间交互 + 时序卷积/注意力建模本车运动模式
        context = self.encoder(scene, src_mask, adj_mat)     # [B*N, SL, 3H]

        # 运动头：车体系残差 + 匀速基线；主干上下文作为附加输入参与融合
        return self.motion(coords_m, input_valid, encoder_context=context)




if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
