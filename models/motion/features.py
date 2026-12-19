"""models/motion/features.py —— 历史轨迹 → 运动特征（一条流水线，全部米制）

只有一个出口 build_features(coords, valid, scene, config)：
    coords [B,SL,N,2] 米（世界坐标） / valid [B,SL,N] bool / scene [B,SL,N,C]
    返回 (features [B,N,C_total], basis, anchor [B,N,2], velocity [B,N,2])

特征构成（SL=30 时共 271 维）：
  基础运动 147：朝向2 + 速度1 + 局部位移 2·SL + 三档速度6 + 逐帧差分 2(SL-1)
                + 位置相位12 + 运动学7 + 时间隙1
  补充特征 124：全局运动 64（锚点归一化坐标2 + 远端速度2 + 相对位移60）
                + 观测掩码 SL（valid 逐帧展开）
                + 交通 one-hot 30（Zone 12 + Tr1 9 + Tr2 9）
（旧版里 Lane/Cls/首车/信号 这些通道在 SinD 数据里不存在或全为常量，已删。）

速度单位与窗口对齐同学 dev-wwy 的 aligned_features：三档 span = 2 / 5 / 11，
特征里的速度都是 m/s（×fps 之后再 /8）。
"""
import torch
import torch.nn.functional as F

from .kinematics import fit_velocity, last_valid_step, heading_basis, take_at

# 速度归一化尺度（m/s）
SPEED_SCALE = 8.0
# 局部位移归一化尺度（m）
DISPLACEMENT_SCALE = 6.0
# 位置相位多尺度（m）
SPATIAL_SCALES_M = (5.0, 12.0, 25.0)


def _kinematics_7(local, valid, last_step, samples_per_second):
    """从车体系历史位移算 7 维运动学量（取锚点处的值）。

    local [B,N,SL,2] / valid [B,N,SL] / last_step [B,N] → [B,N,7]
    分量：ax, ay, vx3, vy3, turn_sin, turn_cos, dspeed。全部只向后看（因果）。
    注意 local 的时间维没有按锚点对齐，所以"锚点处取值"要与 last_step 索引。
    """
    B, N, SL, _ = local.shape
    dt = 1.0 / max(1e-6, float(samples_per_second))
    dtp = local.dtype
    has_hist = last_step >= 0
    last = last_step.clamp(0, SL - 1)

    local_bn = local.reshape(B * N, SL, 2)
    valid_bn = valid.reshape(B * N, SL)

    def at(step):
        gi = step.clamp(0, SL - 1).reshape(B * N, 1, 1).expand(-1, 1, 2)
        return local_bn.gather(1, gi).reshape(B, N, 2)

    def vmask_at(step):
        gi = step.clamp(0, SL - 1).reshape(B * N, 1)
        return valid_bn.gather(1, gi).reshape(B, N).bool()

    # 一阶速度 / 加速度（需相邻/连续三帧有效）
    p_last = at(last)
    p_prev = at(last - 1)
    adj_last = vmask_at(last) & vmask_at(last - 1)
    v_now = (p_last - p_prev) * adj_last.unsqueeze(-1)

    p_prev2 = at(last - 2)
    adj_p = vmask_at(last - 1) & vmask_at(last - 2)
    triple = adj_last & adj_p
    a_now = (v_now / dt) - ((p_prev - p_prev2) * adj_p.unsqueeze(-1) / dt)
    a_now = a_now * triple.unsqueeze(-1)
    ax, ay = a_now[..., 0], a_now[..., 1]

    # 3 步差分速度（抗单帧噪声）
    k3 = 3
    p_k3 = at(last - k3)
    ok3 = vmask_at(last) & vmask_at(last - k3)
    v3 = (p_last - p_k3) / (k3 * dt) * ok3.unsqueeze(-1)
    vx3, vy3 = v3[..., 0], v3[..., 1]

    # 转向：当前位移 vs 3 步前位移
    p_k3p = at(last - k3 - 1)
    ok_turn = vmask_at(last - k3) & vmask_at(last - k3 - 1) & ok3
    past = (p_k3 - p_k3p) * ok_turn.unsqueeze(-1)
    cross = v_now[..., 0] * past[..., 1] - v_now[..., 1] * past[..., 0]
    dot = v_now[..., 0] * past[..., 0] + v_now[..., 1] * past[..., 1]
    nrm = torch.sqrt(cross ** 2 + dot ** 2) + 1e-6
    turn_sin = cross / nrm * ok_turn.to(dtp)
    turn_cos = dot / nrm * ok_turn.to(dtp)

    s_now = torch.linalg.vector_norm(v_now, dim=-1)
    s_past = torch.linalg.vector_norm(past, dim=-1)
    dspeed = ((s_now - s_past) / (s_now + s_past + 1e-6)) * ok_turn.to(dtp)

    gate = has_hist.to(dtp)
    return torch.stack((ax, ay, vx3, vy3, turn_sin, turn_cos, dspeed), dim=-1) * gate.unsqueeze(-1)


def _one_hot(values, size, dtype):
    """[B,N] 离散值 → [B,N,size] one-hot；先 clamp 防越界。"""
    return F.one_hot(values.long().clamp(0, size - 1), num_classes=size).to(dtype)


def build_features(coords, valid, scene, config):
    """历史轨迹 + 场景 → 全部运动特征。

    coords : [B, SL, N, 2] 米（原始世界坐标）
    valid  : [B, SL, N] bool（该帧该槽位有车）
    scene  : [B, SL, N, C] 场景（第 2/3/4 通道分别是 Zone/Tr1/Tr2）
    config : 需要 frame_rate_hz / dwn_smple / future / coord_origin_m / coord_scale_m
             / zone_vocab_size / tr1_vocab_size / tr2_vocab_size
    返回 (features [B,N,C_total], basis, anchor [B,N,2], velocity [B,N,2])
    """
    if coords.dim() != 4 or coords.size(-1) != 2:
        raise ValueError('coords 应为 [B, SL, N, 2]，实际 %s' % (tuple(coords.shape),))
    B, SL, N, _ = coords.shape
    if valid.shape != (B, SL, N):
        raise ValueError('valid 形状 %s 与 coords 前三维不符' % (tuple(valid.shape),))
    if scene.shape[:3] != (B, SL, N):
        raise ValueError('scene 形状 %s 与 coords 前三维不符' % (tuple(scene.shape),))

    fps = float(config['frame_rate_hz']) / int(config['dwn_smple'])
    future_steps = int(config['future']) // int(config['dwn_smple'])
    dtype = coords.dtype
    device = coords.device

    last_step = last_valid_step(valid)
    has_hist = last_step >= 0

    # ================= 基础运动 147 维 =================
    anchor = take_at(coords, last_step)
    anchor = torch.where(has_hist.unsqueeze(-1), anchor, torch.zeros_like(anchor))
    motion = torch.where(valid.unsqueeze(-1), coords - anchor[:, None],
                         torch.zeros_like(coords))                   # [B,SL,N,2]

    # 三档速度（span = 2 / 5 / 11，同同学 aligned_features）
    short_v = fit_velocity(motion, valid, last_step, span=max(1, min(2, SL - 1)),
                           samples_per_second=fps)
    mid_v = fit_velocity(motion, valid, last_step, span=max(1, min(5, SL - 1)),
                         samples_per_second=fps)
    long_v = fit_velocity(motion, valid, last_step, span=max(1, min(11, SL - 1)),
                          samples_per_second=fps)

    unit, lateral = heading_basis(short_v, long_v, fps)
    basis = (unit, lateral)
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2]

    # 世界 → 车体系：local = motion @ b（输出 ...j，对世界轴 k 求和）
    local = torch.einsum('bsnk,bnkj->bnsj', motion, b)               # [B,N,SL,2]

    adjacent = (valid[:, 1:] & valid[:, :-1]).transpose(1, 2)        # [B,N,SL-1]
    steps = local.diff(dim=2) * adjacent.unsqueeze(-1)               # [B,N,SL-1,2]

    kin = _kinematics_7(local, valid.transpose(1, 2), last_step, fps)  # [B,N,7]

    # 速度三档转车体系，并换成 m/s（×fps）再 /8
    vels = torch.stack((short_v, mid_v, long_v), dim=2) * fps        # [B,N,3,2] m/s
    vels_local = torch.einsum('bnsk,bnkj->bnsj', vels, b)            # [B,N,3,2]
    speed = torch.linalg.vector_norm(short_v, dim=-1, keepdim=True) * fps  # [B,N,1] m/s

    # 位置相位：锚点的绝对位置按多尺度（5/12/25 m）做 sin/cos
    origin = config.get('coord_origin_m')
    origin = (torch.zeros(2, dtype=dtype, device=device) if origin is None else
              torch.as_tensor(origin, dtype=dtype, device=device))
    rel = (anchor - origin).unsqueeze(2)                             # [B,N,1,2]
    scales = torch.tensor(SPATIAL_SCALES_M, dtype=dtype, device=device).view(1, 1, -1, 1)
    phase = (rel / scales).flatten(2)                                # [B,N,6]
    phase_emb = torch.cat((phase.sin(), phase.cos()), dim=-1)        # [B,N,12]

    gap = (SL - 1 - last_step.unsqueeze(-1)).to(dtype) / float(SL)   # [B,N,1]

    base = torch.cat((
        unit,                                                        # 2
        speed / SPEED_SCALE,                                         # 1
        (local / DISPLACEMENT_SCALE).flatten(2),                     # 2*SL
        (vels_local / SPEED_SCALE).flatten(2),                       # 6
        (steps / DISPLACEMENT_SCALE).flatten(2),                     # 2*(SL-1)
        phase_emb,                                                   # 12
        kin,                                                         # 7
        gap,                                                         # 1
    ), dim=-1)                                                       # 147

    # ================= 补充特征 124 维 =================
    # 全局运动 64：锚点归一化坐标 2 + 远端速度特征 2 + 相对位移（motion/10）60
    origin = config.get('coord_origin_m') or [0.0, 0.0]
    cscale = config.get('coord_scale_m') or [1.0, 1.0]
    origin = torch.as_tensor(origin, dtype=dtype, device=device).view(1, 1, 2)
    cscale = torch.as_tensor(cscale, dtype=dtype, device=device).view(1, 1, 2)
    coordinates = (anchor - origin) / cscale                         # [B,N,2]
    vf = short_v * ((future_steps - 1) / 20.0)                       # [B,N,2]
    global_motion = torch.cat((coordinates, vf,
                               (motion / 10.0).transpose(1, 2).flatten(2)), dim=-1)  # 64

    # 观测掩码 SL
    obs = valid.transpose(1, 2).to(dtype)                            # [B,N,SL]

    # 交通 one-hot 30：末帧（锚点帧）的 Zone/Tr1/Tr2（通道 2/3/4）
    C = scene.size(-1)
    gi = last_step.clamp_min(0).view(B, 1, N, 1).expand(B, 1, N, C)
    last = scene.gather(1, gi).squeeze(1)                            # [B,N,C]
    last = torch.where(has_hist.unsqueeze(-1), last, torch.zeros_like(last))

    zone_n = int(config.get('zone_vocab_size', 12))
    tr1_n = int(config.get('tr1_vocab_size', 9))
    tr2_n = int(config.get('tr2_vocab_size', 9))
    traffic = torch.cat((
        _one_hot(last[..., 2], zone_n, dtype),
        _one_hot(last[..., 3], tr1_n, dtype),
        _one_hot(last[..., 4], tr2_n, dtype),
    ), dim=-1)                                                       # 30

    extra = torch.cat((global_motion, obs, traffic), dim=-1)         # 64 + SL + one-hot

    features = torch.cat((base, extra), dim=-1)
    # 无历史的槽位整行归零，避免网络把"位置 0"当成一辆车
    features = features * has_hist.unsqueeze(-1).to(dtype)
    return features, basis, anchor, short_v


def feature_dim(config):
    """按 config 算出 build_features 输出的维度（单一事实来源）。

    SL = sl // dwn_smple；
    基础 147 = 2 + 1 + 2*SL + 6 + 2*(SL-1) + 12 + 7 + 1
    补充 = (4 + 2*SL) + SL + zone_vocab_size + tr1_vocab_size + tr2_vocab_size
    """
    SL = int(config['sl']) // int(config['dwn_smple'])
    base = 2 + 1 + 2 * SL + 6 + 2 * (SL - 1) + 12 + 7 + 1
    extra = (4 + 2 * SL) + SL + int(config.get('zone_vocab_size', 12)) \
        + int(config.get('tr1_vocab_size', 9)) + int(config.get('tr2_vocab_size', 9))
    return base + extra
