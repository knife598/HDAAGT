"""models/motion/head.py —— 运动残差预测头

耦合关系：
    features.py  →  本模块（特征 → 残差）
    kinematics.py →  本模块（车体系 ↔ 世界坐标）
本模块不关心数据从哪来，只保证 (coords, valid) → prediction。
"""
import torch
import torch.nn as nn

from .features import build_features, feature_dim
from .kinematics import (constant_acceleration_baseline, constant_velocity_baseline,
                         blend_baselines, to_local, to_world)


class MotionResidualHead(nn.Module):
    """历史轨迹 → 未来轨迹（米制），以匀速外推为基线、在车体系内预测残差。

    为什么在车体系内预测
    --------------------
    同一辆车无论朝东南西北开，"相对自身前进方向的偏移"分布是一样的，
    数据量因此被共享。在世界坐标里，四个方向各学一遍，样本被切成四份。

    为什么以匀速外推为基线
    ----------------------
    城市路口的车多数在匀速段，基线本身就能把误差压到 1~2 m 量级；
    网络只学"哪里会转弯/刹车"这个较小的修正量，末层零初始化 ⇒ 第 1 轮就等于基线。
    """

    def __init__(self, config):
        super().__init__()
        self.history_steps = int(config['sl']) // int(config['dwn_smple'])
        self.future_steps = int(config['future']) // int(config['dwn_smple'])
        self.samples_per_second = float(config.get('frame_rate_hz', 10.0)) / int(config['dwn_smple'])
        self.hidden_size = int(config['hidden_size'])
        self.velocity_fit_steps = config.get('velocity_fit_steps', 5)
        self.residual_scale_m = float(config.get('residual_scale_m', 5.0))
        self.origin = config.get('coord_origin_m')
        self.max_coord_m = config.get('max_coord_m', 1e4)

        # 主干上下文：DAAG/时序模块对"周围车辆与本车关系"的编码。
        # use_encoder_context=False 时完全不用主干（纯运动基线 + MLP），便于消融对比。
        self.use_encoder_context = bool(config.get('use_encoder_context', True))
        self.encoder_dim = int(config.get('encoder_context_dim', 3 * self.hidden_size))
        # 时间维池化：沿时间轴取最后 K 步做均值。
        #
        # 历史：这里曾实现过「可学习注意力 + 位置编码」（+60,929 参数）。
        # 实测两轮（cc13 注意力开 / cc14 关）的差异在验证集逐轮波动范围内，
        # 且关掉后 cc15 结果更好（0.6007 vs 0.6048），说明它没有收益。
        # 结论已固化，故整块删除，只保留零参数的固定窗口均值。
        self.context_mean_last_k = int(config.get('context_mean_last_k', 8))

        # ---------- 阶段 2：CV + CA 双基线 ----------
        # motion_baseline='cv_ca_blend' 时启用：基线 = (1−w)·CV + w·CA，
        # w 由网络预测并经时间衰减。='constant_velocity' 时完全退回旧行为。
        self.motion_baseline = str(config.get('motion_baseline', 'constant_velocity')).strip().lower()
        self.use_ca_baseline = self.motion_baseline in ('cv_ca_blend', 'cv_ca', 'ca_blend')
        # CA 二阶项的时间衰减尺度（采样步）。≤0 表示不衰减。
        self.accel_decay_steps = float(config.get('accel_decay_steps', 10.0))
        if self.accel_decay_steps <= 0:
            self.accel_decay_steps = 1e9        # 实际等于不衰减
        # 加速度拟合用的窗口（None = 与速度同窗）
        _as = config.get('accel_fit_steps')
        self.accel_fit_steps = None if _as is None else int(_as)

        # 网络输出：2T 个残差 +（启用 CA 时）1 个混合权重
        out_dim = 2 * self.future_steps + (1 if self.use_ca_baseline else 0)

        in_dim = feature_dim(self.history_steps)
        self.network = nn.Sequential(
            nn.Linear(in_dim, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, out_dim),
        )
        # 末层零初始化 ⇒ 训练第 1 轮 prediction 恰好等于基线
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        # 混合权重的 bias 单独给一个负值初值：sigmoid(-2)≈0.12，
        # 让模型从"基本信任匀速基线"出发，而不是一上来就五五开。
        if self.use_ca_baseline:
            with torch.no_grad():
                self.network[-1].bias[2 * self.future_steps] = -2.0

        if self.use_encoder_context:
            # 主干隐状态 [B*N, SL, E] → 每个槽位一个上下文向量 → 与运动特征拼接。
            # 时间维聚合：取最后 K 步做均值（零参数），见 _context_vector。
            self.context_proj = nn.Sequential(
                nn.LayerNorm(self.encoder_dim),
                nn.Linear(self.encoder_dim, in_dim),
                nn.SiLU(),
            )
            # 融合后重新过一层，让网络能利用"上下文 × 运动"的交互
            self.fusion = nn.Sequential(
                nn.Linear(2 * in_dim, in_dim),
                nn.SiLU(),
            )
        else:
            self.context_proj = None
            self.fusion = None

        offsets = torch.arange(1, self.future_steps + 1, dtype=torch.float32)
        # 近处修正小（保护起点锚定），远处修正大（长时程本来就更不确定）
        self.register_buffer('correction_scale',
                             self.residual_scale_m * (offsets / self.future_steps).pow(1.5))

    def _context_vector(self, features, encoder_context):
        """把主干隐状态 [B*N,SL,E] 沿时间维池化成每个槽位的上下文，并与运动特征融合。

        池化方式：取**最后 K 步**做均值（K = context_mean_last_k，默认 8），零参数。
        原始实现是 `mean(dim=2)`（全部 30 步等权），后来试过「可学习注意力 + 位置编码」，
        实测无收益（见 __init__ 里的说明），已删除。固定窗口均值介于两者之间：
        既比全时间均值更强调近端，又不引入额外参数。
        """
        if not self.use_encoder_context or encoder_context is None:
            return features
        B, N, C = features.shape
        SL = encoder_context.size(1)
        seq = encoder_context.reshape(B, N, SL, -1)                       # [B,N,SL,E]

        k = max(1, min(self.context_mean_last_k, SL))
        ctx = seq[:, :, -k:, :].mean(dim=2)                               # [B,N,E]

        ctx = self.context_proj(ctx)                                      # [B,N,C]
        return self.fusion(torch.cat((features, ctx), dim=-1))            # [B,N,C]

    def forward(self, coords, valid, encoder_context=None):
        """coords [B,SL,N,2] 米，valid [B,SL,N] bool → dict。

        encoder_context [B*N, SL, E] 可选，来自 HDAAGT 主干；None 时退化为纯运动模型。

        返回键：pred / baseline / anchor / velocity / local_residual
        `pred`          : [B,T,N,2] 世界坐标米（最终预测）
        `baseline`      : [B,T,N,2] 匀速外推
        `anchor`        : [B,N,2]   历史末帧位置
        `velocity`      : [B,N,2]   米/采样步
        `local_residual`: [B,T,N,2] 车体系内的残差（调试/消融用）
        """
        # build_features 的第 3/4 个返回值（anchor / velocity）在这里用不到 ——
        # 基线函数会重新算一份并作为 anchor2/velocity2 返回。用 _ 接掉。
        features, basis, _, _ = build_features(
            coords, valid, self.samples_per_second, self.origin)
        features = self._context_vector(features, encoder_context)

        raw = self.network(features)                                  # [B,N,2T(+1)]
        B, N = raw.size(0), raw.size(1)
        n_res = 2 * self.future_steps
        # 显式检查，避免切片/视图不匹配时给出难懂的 view 报错
        if raw.size(-1) not in (n_res, n_res + 1):
            raise RuntimeError(
                '[MotionResidualHead] 网络输出最后一维 %d，预期 %d 或 %d；'
                'use_ca_baseline=%s, future_steps=%d, raw.shape=%s'
                % (raw.size(-1), n_res, n_res + 1, self.use_ca_baseline,
                   self.future_steps, tuple(raw.shape)))
        # reshape 对非连续张量也安全
        residual_local = raw[..., :n_res].reshape(B, N, self.future_steps, 2)
        residual_local = residual_local * self.correction_scale.view(1, 1, -1, 1)

        # 无条件先算 CV 基线（两个分支都要用），避免重复调用。
        cv_base, anchor2, velocity2 = constant_velocity_baseline(
            coords, valid, self.future_steps, span=self.velocity_fit_steps,
            max_coord_m=self.max_coord_m,
            samples_per_second=self.samples_per_second)               # [B,T,N,2]

        if self.use_ca_baseline:
            # CV 与 CA 两条基线的混合权重由网络预测，并经时间衰减
            #（CA 的 ½at² 在远端发散，衰减让它在中远期自动退回匀速）
            # 注意返回个数不同：
            #   constant_velocity_baseline    → (baseline, anchor, velocity)          3 个
            #   constant_acceleration_baseline→ (baseline, anchor, velocity, accel)   4 个
            # anchor2 / velocity2 直接传进去复用，省掉一次 fit_velocity
            ca_base, _, _, accel = constant_acceleration_baseline(
                coords, valid, self.future_steps, span=self.velocity_fit_steps,
                max_coord_m=self.max_coord_m,
                samples_per_second=self.samples_per_second,
                accel_span=self.accel_fit_steps,
                accel_decay_steps=self.accel_decay_steps,
                anchor=anchor2, velocity=velocity2)
            # raw 形状是 [B,N,61]，最后一维才是输出通道。
            # 曾经写成 raw[:, 2*future_steps]（在 dim=1 上索引 60），
            # 而 dim=1 是 N（这里 6），直接 IndexError。
            w_agent = torch.sigmoid(raw[..., -1])                      # [B,N] ∈ (0,1)
            offs = torch.arange(1, self.future_steps + 1,
                                device=coords.device, dtype=coords.dtype).view(1, -1, 1)
            w_t = w_agent.unsqueeze(1) * torch.exp(-offs / self.accel_decay_steps)  # [B,T,N]
            baseline = blend_baselines(cv_base, ca_base, w_t)
        else:
            baseline = cv_base
            accel = None

        # 基线转车体系 → 加残差 → 转回世界坐标
        baseline_local = to_local(baseline, basis)                     # [B,T,N,2]
        pred_local = baseline_local + residual_local.transpose(1, 2)   # [B,T,N,2]
        prediction = to_world(pred_local, basis)

        # 最终预测也要钳位。
        # 原来 max_coord_m 只作用在 constant_velocity_baseline 内部（钳的是 baseline），
        # 残差加上去之后没有任何约束 ⇒ 一条跑偏的基线 + 正的残差可以再次越界。
        if self.max_coord_m is not None:
            prediction = prediction.clamp(-float(self.max_coord_m), float(self.max_coord_m))

        # 整段无历史的槽位输出 0（与 target_valid 的语义一致，不会污染指标）
        has_hist = valid.any(dim=1).view(B, 1, N, 1)
        prediction = torch.where(has_hist, prediction, torch.zeros_like(prediction))

        return {'pred': prediction, 'baseline': baseline,
                'anchor': anchor2, 'velocity': velocity2,
                'accel': accel,
                'baseline_weight': (torch.sigmoid(raw[..., -1])
                                    if self.use_ca_baseline else None),
                'local_residual': residual_local.transpose(1, 2)}
