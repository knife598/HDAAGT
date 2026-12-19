"""models/motion/head.py —— 运动残差预测头

特征（features.build_features） → MLP → 车体系残差 → 加到基线（CV 或 CV+CA 混合）
    pred = to_world( to_local(baseline) + residual )，残差上限 = residual_scale·(t/T)^1.5
    末层零初始化 ⇒ 第 1 轮预测恰好等于基线

motion_baseline 选项（默认 constant_velocity，与之前结果一致）：
    constant_velocity   只用 CV（匀速）基线
    cv_ca_blend         baseline = (1−w_t)·CV + w_t·CA，w 由网络额外输出 1 个通道经
                        sigmoid 并乘时间衰减 exp(−t/accel_decay_steps)
    CA 二阶项由 accel_fit_steps（拟合窗，None=同速度窗）与 accel_decay_steps 控制
旧版里的 damped_arc / 起步门控 / encoder 上下文融合已删。
"""
import torch
import torch.nn as nn

from .features import build_features, feature_dim
from .kinematics import (blend_baselines, constant_acceleration_baseline,
                         constant_velocity_baseline, to_local, to_world)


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

        # ---------- CV / CA 基线 ----------
        self.motion_baseline = str(config.get('motion_baseline', 'constant_velocity')).strip().lower()
        self.use_ca_baseline = self.motion_baseline in ('cv_ca_blend', 'cv_ca', 'ca_blend')
        self.accel_decay_steps = float(config.get('accel_decay_steps', 10.0))
        if self.accel_decay_steps <= 0:
            self.accel_decay_steps = 1e9            # ≤0 表示不衰减
        _as = config.get('accel_fit_steps')
        self.accel_fit_steps = None if _as is None else int(_as)

        in_dim = feature_dim(config)
        self.in_dim = in_dim
        # 网络输出：2T 个残差 +（启用 CA 时）1 个混合权重
        out_dim = 2 * self.future_steps + (1 if self.use_ca_baseline else 0)
        self.network = nn.Sequential(
            nn.Linear(in_dim, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size), nn.SiLU(),
            nn.Linear(self.hidden_size, out_dim),
        )
        # 末层零初始化 ⇒ 第 1 轮预测恰好等于基线
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        if self.use_ca_baseline:
            # 混合权重 bias 初值 −2：sigmoid(−2)≈0.12，让模型从"基本信任 CV"出发
            with torch.no_grad():
                self.network[-1].bias[2 * self.future_steps] = -2.0

        offsets = torch.arange(1, self.future_steps + 1, dtype=torch.float32)
        # 近处修正小（保护起点锚定），远处修正大（长时程本来就更不确定）
        self.register_buffer('correction_scale',
                             self.residual_scale_m * (offsets / self.future_steps).pow(1.5))

    def forward(self, coords, valid, scene):
        """coords [B,SL,N,2] 米；valid [B,SL,N] bool；scene [B,SL,N,C] → dict。"""
        features, basis, _, _ = build_features(coords, valid, scene, self.config)
        raw = self.network(features)                                  # [B,N,2T(+1)]
        B, N = raw.size(0), raw.size(1)
        n_res = 2 * self.future_steps
        if raw.size(-1) not in (n_res, n_res + 1):
            raise RuntimeError('[MotionResidualHead] 网络输出最后一维 %d，预期 %d 或 %d'
                               % (raw.size(-1), n_res, n_res + 1))
        residual_local = (raw[..., :n_res].reshape(B, N, self.future_steps, 2)
                          * self.correction_scale.view(1, 1, -1, 1))
        # ↑ [B,N,T,2] 车体系残差；transpose 成 [B,T,N,2] 再与基线相加

        cv_base, anchor, velocity = constant_velocity_baseline(
            coords, valid, self.future_steps, span=self.velocity_fit_steps,
            max_coord_m=self.max_coord_m,
            samples_per_second=self.samples_per_second)

        if self.use_ca_baseline:
            ca_base, _, _, accel = constant_acceleration_baseline(
                coords, valid, self.future_steps, span=self.velocity_fit_steps,
                max_coord_m=self.max_coord_m,
                samples_per_second=self.samples_per_second,
                accel_span=self.accel_fit_steps,
                accel_decay_steps=self.accel_decay_steps,
                anchor=anchor, velocity=velocity)
            w_agent = torch.sigmoid(raw[..., -1])                      # [B,N] ∈ (0,1)
            offs = torch.arange(1, self.future_steps + 1,
                                device=coords.device, dtype=coords.dtype).view(1, -1, 1)
            w_t = w_agent.unsqueeze(1) * torch.exp(-offs / self.accel_decay_steps)  # [B,T,N]
            baseline = blend_baselines(cv_base, ca_base, w_t)
        else:
            baseline = cv_base
            accel = None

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
                'accel': accel,
                'baseline_weight': (torch.sigmoid(raw[..., -1])
                                    if self.use_ca_baseline else None),
                'local_residual': residual_local.transpose(1, 2)}
