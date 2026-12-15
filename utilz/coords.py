"""utilz/coords.py —— 坐标单位与真车判据（全项目唯一的一处坐标语义定义）

当前实现是「连续米坐标回归」，不再是分类。因此这里只保留三件仍然需要的东西：

    px_per_m(config)   数据层换算率：CSV 的坐标一格等于几米。
                       SinD 原始 CSV 给的是像素格（0.15 m/格）；
                       本项目的 Fisheye-sinD.csv 直接给 Xreal/Yreal 米坐标 ⇒ 1.0
    valid_mask(...)    真车判据：xy 不同时为 0
    describe(config)   一行摘要，写进日志

历史说明
--------
早期版本走的是「米制 CE-Pos」：输出 1024 类 softmax，第 k 类代表一个米坐标
（class_centre / pos_class），靠 softmax 的有界性保证数值稳定。
现在改成直接回归米坐标，输出层不再是分类，因此：
    · class_centre / pos_class / pos_class_positions 已删除；
    · encode_index（输入侧 Embedding 行号）已删除，坐标改为连续 MLP 编码。

数值稳定性由另外三处保证，不依赖 softmax：
    ① 匀速外推基线兜底（网络只学残差，量级受 residual_scale_m 限制）
    ② DAAG 里 exp(score) 已 clamp(max=20)
    ③ 损失用 ADE + 0.5·FDE，距离项梯度是单位向量，量级恒为 1
"""
import torch


def px_per_m(config):
    """数据层换算率：1 个坐标单位等于几米。配置里写 px_per_m。

    · 「CSV 是像素格」的数据集（如原始 SinD）：0.15
    · 本身就是米制（Xreal/Yreal）：1.0
    """
    v = config.get('px_per_m', config.get('coord_scale', 0.15))
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError("px_per_m 必须是数字，当前 = %r" % (v,))
    if v <= 0:
        raise ValueError("px_per_m 必须 > 0，当前 = %r" % (v,))
    return v


def pos_classes(config):
    """每轴类数。仅用于日志/可视化里的"类间距"刻度，回归路径不再使用分类。"""
    return int(config.get('pos_classes', 1024))


def pos_range(config):
    """类中心覆盖的米制量程。同上，仅作刻度参考。"""
    return float(config.get('pos_range', 300.0))


def class_step(config):
    """类中心的间距（米/类）。= pos_range / pos_classes，默认 300/1024 ≈ 0.293 m。

    注意：回归路径（当前主线）不使用任何"类"的概念，
    这个值仅用于日志摘要与可视化脚本的参考刻度。
    """
    return pos_range(config) / max(1, pos_classes(config))


def valid_mask(target_m, config):
    """真车掩码：坐标全 0 = 空槽（与 create_src_mask / 原版 loss 同一判据）。

    已知边界（未修，记录在此）：原点恰好在 (0,0) 的车会被误判为空槽。
    SinD 坐标范围是 X∈[-28.6, 29.4]、Y∈[-26.5, 64.3]，原点附近确实可能有车，
    但数据里空槽被显式补成 0、真实车坐标极少恰好双 0，实测未出现误判。
    需要严格时请直接使用 Pickled 里的 Input_Valid / Target_Valid。
    """
    return (target_m[..., 0] != 0) | (target_m[..., 1] != 0)


def describe(config):
    """一行摘要，写进日志。"""
    K, R, s = pos_classes(config), pos_range(config), class_step(config)
    return ("坐标：1 单位 = %.3f m；连续回归输出（参考刻度 %d 类 / ±%.0f m，类间距 %.3f m）"
            % (px_per_m(config), K, R / 2.0, s))
