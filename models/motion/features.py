"""models/motion/features.py —— 历史轨迹 → 车体系运动特征

内聚原则：只做"从米制坐标造特征"，不含网络层、不预测。输出可直接对拍。
所有量都除以固定的物理常数做归一化，让不同数据集的量级一致。
"""
import torch

from .kinematics import (fit_velocity, last_valid_step, heading_basis, take_at)

# 速度归一化尺度（m/s）：城市车速上限约 20 m/s
SPEED_SCALE = 8.0
# 局部位移归一化尺度（m）
DISPLACEMENT_SCALE = 6.0
# 位置相位多尺度（m）：让网络同时感知"在路口的绝对位置"和"细粒度偏移"
SPATIAL_SCALES_M = (5.0, 12.0, 25.0)


def _kinematics_7(local, valid, last_step, samples_per_second):
    """从车体系历史位移算 7 维运动学量，取"锚点（该车最后一个有效帧）"处的值。

    local     : [B,N,SL,2]  车体系历史位移（相对锚点，无效帧已置零）
    valid     : [B,N,SL]    每帧是否有效
    last_step : [B,N]       该车的锚点帧下标（-1 表示整段无观测）
    返回      : [B,N,7]

    注意 local 的时间维**没有**按锚点对齐，每辆车的锚点位置不同，
    所以一切"锚点处取值"都必须用 last_step 索引，不能直接用 SL-1。

    所有差分都只向后看（t 依赖 t-1、t-3），保证因果性。
    """
    B, N, SL, _ = local.shape
    dt = 1.0 / max(1e-6, float(samples_per_second))
    dtp = local.dtype
    has_hist = last_step >= 0
    last = last_step.clamp(0, SL - 1)                                # [B,N]

    # local 是 [B,N,SL,2]；把 B*N 合并后用 gather 沿时间维取值最省事
    local_bn = local.reshape(B * N, SL, 2)
    valid_bn = valid.reshape(B * N, SL)

    def at(step):
        """取每辆车在指定帧的局部位移 → [B,N,2]。"""
        gi = step.clamp(0, SL - 1).reshape(B * N, 1, 1).expand(-1, 1, 2)
        return local_bn.gather(1, gi).reshape(B, N, 2)

    def vmask_at(step):
        """取每辆车在指定帧的有效性 → [B,N] bool。"""
        gi = step.clamp(0, SL - 1).reshape(B * N, 1)
        return valid_bn.gather(1, gi).reshape(B, N).bool()

    # --- 一阶速度：锚点与前驱的差分（相邻两帧都有效才算） ---
    p_last = at(last)                                                # [B,N,2]
    p_prev = at(last - 1)
    adj_last = vmask_at(last) & vmask_at(last - 1)
    v_now = (p_last - p_prev) * adj_last.unsqueeze(-1)               # [B,N,2]

    # --- 加速度：再往前一帧的差分，需三帧连续有效 ---
    p_prev2 = at(last - 2)
    adj_p = vmask_at(last - 1) & vmask_at(last - 2)
    triple = adj_last & adj_p
    a_now = (v_now / dt) - ((p_prev - p_prev2) * adj_p.unsqueeze(-1) / dt)
    a_now = a_now * triple.unsqueeze(-1)
    ax, ay = a_now[..., 0], a_now[..., 1]

    # --- 3 步差分速度（抗单帧噪声） ---
    k3 = 3
    p_k3 = at(last - k3)
    ok3 = vmask_at(last) & vmask_at(last - k3)
    v3 = (p_last - p_k3) / (k3 * dt) * ok3.unsqueeze(-1)             # [B,N,2]
    vx3, vy3 = v3[..., 0], v3[..., 1]

    # --- 转向：当前位移 vs 3 步前位移 ---
    p_k3p = at(last - k3 - 1)
    ok_turn = vmask_at(last - k3) & vmask_at(last - k3 - 1) & ok3
    past = (p_k3 - p_k3p) * ok_turn.unsqueeze(-1)                    # [B,N,2]
    cross = v_now[..., 0] * past[..., 1] - v_now[..., 1] * past[..., 0]
    dot = v_now[..., 0] * past[..., 0] + v_now[..., 1] * past[..., 1]
    nrm = torch.sqrt(cross ** 2 + dot ** 2) + 1e-6
    turn_sin = cross / nrm * ok_turn.to(dtp)
    turn_cos = dot / nrm * ok_turn.to(dtp)

    s_now = torch.linalg.vector_norm(v_now, dim=-1)
    s_past = torch.linalg.vector_norm(past, dim=-1)
    dspeed = ((s_now - s_past) / (s_now + s_past + 1e-6)) * ok_turn.to(dtp)

    # 整段无观测的车，全部运动学量归零
    gate = has_hist.to(dtp)
    return torch.stack((ax, ay, vx3, vy3, turn_sin, turn_cos, dspeed), dim=-1) * gate.unsqueeze(-1)


def build_features(coords, valid, samples_per_second, coord_origin=None):
    """把历史轨迹编码成运动特征。

    coords : [B, SL, N, 2] 米（**原始世界坐标**）
    valid  : [B, SL, N] bool
    返回 (features [B, N, C], basis, anchor [B,N,2], velocity [B,N,2])

    特征构成（全部在车体系内、按物理尺度归一化）：
      · 朝向单位向量               2 维
      · 速度大小 / SPEED_SCALE     1 维
      · 历史局部位移 / 6           2*SL 维
      · 三档速度（短/中/长窗）/ 8   6 维
      · 逐帧位移差分               2*(SL-1) 维
      · 位置相位 sin/cos           2*3*3 维
      · 距最后一帧的时间隙          1 维
    """
    if coords.dim() != 4 or coords.size(-1) != 2:
        raise ValueError('coords 应为 [B, SL, N, 2]，实际 %s' % (tuple(coords.shape),))
    B, SL, N, _ = coords.shape
    if valid.shape != (B, SL, N):
        raise ValueError('valid 形状 %s 与 coords 前三维不符' % (tuple(valid.shape),))

    last_step = last_valid_step(valid)                               # [B,N]
    has_hist = last_step >= 0

    # 锚点 = 每个槽位最后一个有效位置；无历史的槽位归零
    # （与 constant_velocity_baseline 共用同一实现，避免两份 gather 漂移）
    anchor = take_at(coords, last_step)                              # [B,N,2]
    anchor = torch.where(has_hist.unsqueeze(-1), anchor, torch.zeros_like(anchor))

    # 相对锚点的历史位移（无效帧归零，不贡献）
    motion = torch.where(valid.unsqueeze(-1), coords - anchor[:, None], 
                         torch.zeros_like(coords))                   # [B,SL,N,2]

    # 三档速度：短窗 / 中窗 / 长窗（全部有效帧）
    # 【修复】短窗原为 span=2（最多 3 个采样点）。若最近一帧有空洞，有效点常降到 1 个，
    # fit_velocity 会返回零速度 ⇒ heading_basis 退回长窗方向，朝向在相邻样本间来回跳。
    # 扩大到 span=4（最多 5 个点）后，只要最近 5 帧里有 2 帧有效就能给出稳定的短窗方向。
    short_span = max(3, min(4, SL - 1))
    mid_span = max(short_span + 1, SL // 2)
    fps = samples_per_second
    short_v = fit_velocity(motion, valid, last_step, span=short_span, samples_per_second=fps)
    mid_v = fit_velocity(motion, valid, last_step, span=mid_span, samples_per_second=fps)
    long_v = fit_velocity(motion, valid, last_step, span=None, samples_per_second=fps)

    unit, lateral = heading_basis(short_v, long_v, samples_per_second)
    basis = (unit, lateral)
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2]

    # 把历史位移转到车体系，同时把时间维挪到第 3 位： [B,SL,N,2] → [B,N,SL,2]
    #
    # ⚠ 下标必须和 kinematics.to_local 一致：输出 ...j，对 k（世界轴）求和。
    #   local_j = Σ_k motion_k · b[k, j] = (motion·unit, motion·lateral)
    #   曾经写成 'bsnk,bnkj->bnsk'（输出 ...k，对 j 求和），那等于乘 bᵀ = 逆旋转：
    #   形状完全相同（k、j 都是 2）所以不报错，但朝 ±y 的车方向会整体反 180°，
    #   而朝 ±x 的车恰好无差异 —— 导致 125/147 维特征落在与世界残差不同的坐标系里。
    #   用 to_local + transpose 写等价但更清楚，这里为了省一次拷贝直接用 einsum。
    local = torch.einsum('bsnk,bnkj->bnsj', motion, b)               # [B,N,SL,2]

    # 逐帧位移（相邻有效帧才有意义）
    adjacent = (valid[:, 1:] & valid[:, :-1]).transpose(1, 2)        # [B,N,SL-1]
    steps = local.diff(dim=2) * adjacent.unsqueeze(-1)               # [B,N,SL-1,2]

    # ---------------- 7 维运动学特征（全部在车体系内） ----------------
    # 与同学版 utilz/features.py:build_kinematics 同构，但改为只取"锚点附近"的值，
    # 因为这里每个槽位最终只需要一条定长向量。取最后几帧的滑动统计：
    #   ax, ay        : 最近一步的加速度（速度差分，需三帧连续有效）
    #   vx3, vy3      : 3 步中心差分速度（对单帧噪声不敏感）
    #   turn_sin/cos  : 当前朝向相对 3 步前朝向的旋转（sin/cos 编码，无角度跳变）
    #   dspeed        : 对称归一化的加/减速率 ∈ [-1,1]
    # 这些量在车体系里表达后，"同样的转向/加减速"在所有朝向下共享同一分布。
    kin = _kinematics_7(local, valid.transpose(1, 2), last_step, fps)   # [B,N,7]

    # 速度三档也转到车体系：vels [B,N,3,2] 的最后一维是 (x,y)，乘基向量 b [B,N,2,2]
    vels = torch.stack((short_v, mid_v, long_v), dim=2)              # [B,N,3,2]
    vels_local = torch.einsum('bnsk,bnkj->bnsj', vels, b)            # [B,N,3,2]
    speed = torch.linalg.vector_norm(short_v, dim=-1, keepdim=True)  # [B,N,1]

    # 位置相位：把锚点在场景中的绝对位置用多尺度编码（sin/cos 各 3 尺度 × 2 轴）
    origin = (torch.zeros(2, dtype=coords.dtype, device=coords.device)
              if coord_origin is None else
              torch.as_tensor(coord_origin, dtype=coords.dtype, device=coords.device))
    # 把锚点的绝对位置按多尺度做 sin/cos 编码：每个尺度对 x、y 各出一个标量
    # anchor  [B,N,2] → [B,N,1,2]；scales [3] → [1,1,3,1] → 广播成 [B,N,3,2]
    # 再 .flatten(2) 成 [B,N,6]，每个 (尺度, 轴) 组合一个标量
    rel = (anchor - origin).unsqueeze(2)                             # [B,N,1,2]
    scales = torch.tensor(SPATIAL_SCALES_M, dtype=coords.dtype,
                          device=coords.device).view(1, 1, -1, 1)    # [1,1,3,1]
    phase = (rel / scales).flatten(2)                                # [B,N,6]
    phase_emb = torch.cat((phase.sin(), phase.cos()), dim=-1)        # [B,N,12]

    # 距最后一帧的时间隙（归一化）：车"消失"多久了
    gap = (SL - 1 - last_step.unsqueeze(-1)).to(coords.dtype) / float(SL)   # [B,N,1]

    features = torch.cat((
        unit,                                                        # 2
        speed / SPEED_SCALE,                                         # 1
        (local / DISPLACEMENT_SCALE).flatten(2),                     # 2*SL
        (vels_local / SPEED_SCALE).flatten(2),                       # 6
        (steps / DISPLACEMENT_SCALE).flatten(2),                     # 2*(SL-1)
        phase_emb,                                                   # 12
        kin,                                                         # 7
        gap,                                                         # 1
    ), dim=-1)

    # 无历史的槽位整行归零，避免网络把"位置 0"当成一辆车
    features = features * has_hist.unsqueeze(-1).to(features.dtype)
    return features, basis, anchor, short_v


def feature_dim(history_steps):
    """按历史步数算出特征维度，供网络层构造时使用（单一事实来源）。

    必须与 build_features 里 torch.cat 的最后一维严格一致，改任何一段都要同步改这里：
        unit 2 + speed 1 + local(2*SL) + vels(3档×2=6) + steps(2*(SL-1))
        + phase_emb(3尺度×2轴×(sin,cos)=12) + 运动学7 + gap 1
    """
    return 2 + 1 + 2 * history_steps + 6 + 2 * (history_steps - 1) + 12 + 7 + 1
