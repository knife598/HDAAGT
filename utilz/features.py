"""
utilz/features.py —— 特征工程的唯一出口（注册表 + 按注册顺序拼接）

米制改造后这里**故意是空的**。
--------------------------------
改造前有 15 个派生通道（dx/dy/heading/xc/yc/Rc/xc²/yc²/ax/ay/vx3/vy3/turn_sin/
turn_cos/dspeed）。实测它们只带来约 10% 的优化，却带来一堆麻烦：
    · 量级失控（dx 实测 ±744 周、ax ±247），逼得后面再加 LayerNorm 去兜
    · 与坐标 Embedding 的信息重复（dx 就是前后两帧的 x 差）
    · 一旦是像素单位，就和米制的输出头单位不一致，模型内部要处理两套量纲
按既定决策：**全部删掉，等米制骨架稳定后再按需注册**。

以后要加特征，只需：
    1. 在下面写一个 build_xxx(fs, cfg) -> (T, N, n)
    2. REGISTRY 里登记一行（名字, 函数, 通道数）
    3. config 里写 use_xxx: true
模型、main.py、train.py 都不用动（input_size / Linear_indx 由 layout.py 数出来）。
"""

import torch


# 注册表：名字 -> (构造函数, 通道数)。顺序 = 通道顺序，只会追加在末尾。
# 构造函数签名统一为 fn(fs, cfg) -> (T, N, n)，例如：
#     def build_kinematics(fs, cfg): ...;  return torch.cat([ax, ay], dim=2)
#     REGISTRY['kinematics'] = (build_kinematics, 2)
REGISTRY = {}

DEFAULT_ON = {}


def is_enabled(name, cfg):
    return bool(cfg.get('use_' + name, DEFAULT_ON.get(name, False)))


def enabled_groups(cfg):
    return [g for g in REGISTRY if is_enabled(g, cfg)]


def n_derived(cfg):
    return sum(REGISTRY[g][1] for g in enabled_groups(cfg))


def build_features(fs, cfg):
    """按注册顺序拼接：原始列 + 各启用组。返回 (T, N, NFeatures + Σn)。"""
    out = [fs]
    for name in enabled_groups(cfg):
        fn, n = REGISTRY[name]
        ch = fn(fs, cfg)
        if ch.size(-1) != n:
            raise RuntimeError("特征组 '%s' 声明 %d 个通道，实际返回 %d 个（请同步修改 REGISTRY）"
                               % (name, n, ch.size(-1)))
        out.append(ch)
    if len(out) == 1:
        return fs
    return torch.cat(out, dim=2)
