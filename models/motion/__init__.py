"""models/motion —— 运动建模包

分层
----
kinematics.py  纯数学：速度拟合、匀速基线、车体系正逆变换（无 nn、无 config）
features.py    历史轨迹 + 场景 → 运动特征（无 nn）
head.py        特征 → 残差 → 世界坐标预测（唯一的 nn.Module）

对外只暴露 MotionResidualHead，其余按需从子模块 import。
"""
from .head import MotionResidualHead
from .kinematics import (constant_velocity_baseline, fit_velocity,
                         last_valid_step, heading_basis, to_local, to_world,
                         take_at)
from .features import build_features, feature_dim

__all__ = [
    'MotionResidualHead',
    'constant_velocity_baseline', 'fit_velocity', 'last_valid_step',
    'heading_basis', 'to_local', 'to_world', 'take_at',
    'build_features', 'feature_dim',
]
