"""models/motion/head.py —— 运动残差预测头

当前主线（SinD_v2 / 对齐同学 dev-wwy 的 motion_aligned）：
    特征（features.build_features） → MLP → 车体系残差 → 加到匀速外推基线上
    pred = to_world( to_local(CV基线) + residual )，残差上限 = residual_scale·(t/T)^1.5
    末层零初始化 ⇒ 第 1 轮预测恰好等于 CV 基线

旧版里的 CV+CA 混合、damped_arc、起步门控、encoder 上下文融合都是可选实验分支，已删。
"""
import torch
import torch.nn as nn

from .features import build_features, feature_dim
from .kinematics import constant_velocity_baseline, to_local, to_world


class MotionResidualHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.history_steps = int(config['sl']) // int(config['dwn_smple'])
        self.future_steps = int(config['future']) // int(config['dwn_smple'])
        self.samples_per_second = float(config.get('frame_rate_hz', 10.0)) / int(config['dwn_smple'])
        self.hidden_size = int(config['hidden_size'])
        self.velocity_fit_steps = config.get('velocity_fit_steps', 5)
        self.residual_scale_m = float(config.get('residual_scale_m', 5.0))
        self.max_coord_m = config.get('max_coord_m', 1e4)

        in_dim = feature_dim(config)
        self.in_dim = in_dim
        self.network = nn.Sequential(
            nn.Linear(in_dim, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, 2 * self.future_steps),
        )
        # 末层零初始化 ⇒ 第 1 轮预测恰好等于 CV 基线
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

        offsets = torch.arange(1, self.future_steps + 1, dtype=torch.float32)
        # 近处修正小（保护起点锚定），远处修正大（长时程本来就更不确定）
        self.register_buffer('correction_scale',
                             self.residual_scale_m * (offsets / self.future_steps).pow(1.5))

    def forward(self, coords, valid, scene):
        """coords [B,SL,N,2] 米；valid [B,SL,N] bool；scene [B,SL,N,C] → dict。"""
        features, basis, _, _ = build_features(coords, valid, scene, self.config)
        raw = self.network(features)                                  # [B,N,2T]
        B, N = raw.size(0), raw.size(1)
        residual_local = (raw.reshape(B, N, self.future_steps, 2)
                          * self.correction_scale.view(1, 1, -1, 1))
        # ↑ [B,N,T,2] 车体系残差；transpose 成 [B,T,N,2] 再与基线相加

        baseline, anchor, velocity = constant_velocity_baseline(
            coords, valid, self.future_steps, span=self.velocity_fit_steps,
            max_coord_m=self.max_coord_m,
            samples_per_second=self.samples_per_second)

        baseline_local = to_local(baseline, basis)                    # [B,T,N,2]
        pred_local = baseline_local + residual_local.transpose(1, 2)
        prediction = to_world(pred_local, basis)

        if self.max_coord_m is not None:
            prediction = prediction.clamp(-float(self.max_coord_m), float(self.max_coord_m))

        # 整段无历史的槽位输出 0（与 target_valid 的语义一致）
        has_hist = valid.any(dim=1).view(B, 1, N, 1)
        prediction = torch.where(has_hist, prediction, torch.zeros_like(prediction))

        return {'pred': prediction, 'baseline': baseline,
                'anchor': anchor, 'velocity': velocity,
                'local_residual': residual_local.transpose(1, 2)}
