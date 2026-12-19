"""models/HDAAGT.py —— 模型入口

当前主线（SinD_v2，对齐同学 dev-wwy 的 motion_aligned）不再用原来的
Encoder_DAAG（DAAG 图注意力 / 时序卷积 / 交通嵌入 / 混合注意力）。
编码器那部分能力由 motion/features.py 的 271 维手工特征（速度窗/局部位移/
位置相位/全局运动/观测掩码/交通 one-hot）替代，所以这里只是薄薄一层包装，
把场景里的原始历史坐标交给 MotionResidualHead。
"""
import torch.nn as nn

from models.motion import MotionResidualHead


class HDAAGT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.motion = MotionResidualHead(config)

    def forward(self, scene, baseline_inputs=None):
        """scene: [B,SL,N,C] 场景；baseline_inputs=(coords_m [B,SL,N,2], valid [B,SL,N])。

        返回 {'pred','baseline','anchor','velocity','local_residual'}（米制）。
        """
        if baseline_inputs is None:
            raise ValueError('必须传 baseline_inputs=(coords_m, input_valid)')
        coords_m, input_valid = baseline_inputs
        return self.motion(coords_m, input_valid, scene)
