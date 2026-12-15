"""models/motion/kinematics.py —— 纯数学：速度拟合、匀速基线、局部坐标系

内聚原则：本文件只有张量运算，不含 nn.Module、不读 config、不碰文件。
所有输入输出都是 [B, T, N, ...] 形状的米制张量，便于单独对拍。
"""
import torch

# 物理速度上限（m/s）：城市路口车速几乎不会超过此值。
# 除以实际采样率得到"每采样步"的上限，避免固定米数在不同 fps 下含义漂移：
# 原来写死 MAX_STEP_M=10，在 10 fps 下等于 360 km/h，任何病态拟合都会被放过。
MAX_SPEED_MPS = 25.0
# 拟合至少要几个有效点，太少会让 cov/var 数值病态。
MIN_FIT_POINTS = 2
# 中心化时间方差下限，挡住"两点重合"的退化情形。
MIN_TIME_VAR = 1e-3
# 速度低于此值视为静止，朝向退回长时间窗估计（避免噪声放大方向）。
STILL_SPEED_MPS = 0.35
# 方向向量最小模长，低于此值用默认朝向 (1,0)。
MIN_HEADING_M = 0.08
# 纵向加速度上限（m/s²）：普通车加减速很少超过 4（≈1.44 km/h/s）。
# 二次拟合对噪声的放大远高于一次拟合，没有上限会把抖动变成巨大的外推偏移。
MAX_ACCEL_MPS2 = 4.0
# 加速度拟合至少需要几个有效点：2 点能精确过任何二次曲线，毫无意义，至少要 3。
MIN_ACCEL_POINTS = 3


def last_valid_step(valid):
    """[B, SL, N] bool → [B, N] long，每辆车最后一个有效帧下标；整段无效则 -1。"""
    if valid.dim() != 3:
        raise ValueError('valid 应为 [B, SL, N]，实际 %s' % (tuple(valid.shape),))
    t = torch.arange(valid.size(1), device=valid.device).view(1, -1, 1)
    return torch.where(valid, t, torch.full_like(t, -1)).amax(dim=1)


def fit_velocity(coords, valid, anchor_step, span=None, samples_per_second=1.0):
    """最小二乘拟合"米/采样步"速度。

    coords               : [B, SL, N, 2] 米制坐标
    valid                : [B, SL, N] bool
    anchor_step          : [B, N] long，最后有效帧
    span                 : 只用最近 span 步（None=全部有效帧）
    samples_per_second   : 采样率，仅用于把"物理速度上限"换算成每步位移上限

    返回 [B, N, 2]。

    ⚠ 必须做中心化：斜率 = Σ(τ-τ̄)(p-p̄) / Σ(τ-τ̄)²。
      直接用 Στ·p / Στ² 只在 τ 恰好零均值时等价；当 keep 屏蔽掉部分帧后
      τ̄ 明显非零（例如只保留 t=0..8 时 τ̄≈2.5），斜率会被系统性扭曲 ——
      实测未中心化时把 2.0 m/step 算成 -18.47（连方向都反了），
      直接导致 ADE 从 1 量级劣化到 13~15 m。
    """
    if coords.dim() != 4 or coords.size(-1) != 2:
        raise ValueError('coords 应为 [B, SL, N, 2]，实际 %s' % (tuple(coords.shape),))
    B, SL, N, _ = coords.shape
    if valid.shape != (B, SL, N):
        raise ValueError('valid 形状 %s 与 coords 前三维不符'
                         % (tuple(valid.shape),))

    t = torch.arange(SL, device=coords.device).view(1, SL, 1)
    tau = (t - anchor_step.view(B, 1, N)).to(coords.dtype)          # [B,SL,N]

    keep = valid
    if span is not None:
        keep = keep & (tau >= -float(span))

    w = keep.to(coords.dtype)
    n_eff = w.sum(dim=1)                                             # [B,N]
    mean_tau = (tau * w).sum(dim=1) / n_eff.clamp_min(1.0)           # [B,N]
    cen = (tau - mean_tau.unsqueeze(1)) * w                           # [B,SL,N]

    cov = (cen.unsqueeze(-1) * coords).sum(dim=1)                    # [B,N,2]
    var = cen.square().sum(dim=1)                                    # [B,N]

    ok = (n_eff >= MIN_FIT_POINTS) & (var > MIN_TIME_VAR)
    denom = torch.where(ok, var, torch.ones_like(var)).unsqueeze(-1)
    vel = cov / denom

    # 物理上限：超限不是"融合失败"，先记下来后面统一处理
    fps = max(1e-6, float(samples_per_second))
    max_step_m = MAX_SPEED_MPS / fps
    too_fast = torch.linalg.vector_norm(vel, dim=-1) > max_step_m
    ok = ok & (~too_fast)

    # ---------------- 降级估计：首末两点法 ----------------
    # 短窗最小二乘在"最近几帧被遮挡/刚起步"时会失败（有效点不足或时间方差过小）。
    # 原实现直接置零 ⇒ 基线停在原地 ⇒ 中距车（5~15 m）误差恰好等于真实位移（实测 8 m）。
    # 这里改为：失败时退回"锚点 ↔ 该车最早有效帧"的直线速度 —— 中短距车早期一定有观测，
    # 两个点就足以给出正确的运动方向与量级。
    step_idx = torch.arange(SL, device=coords.device).view(1, SL, 1).expand(B, SL, N)
    first_step = torch.where(valid, step_idx, torch.full_like(step_idx, SL)).amin(dim=1)   # [B,N]
    has_two = (first_step < anchor_step) & (anchor_step >= 0)                  # [B,N]
    span_t = (anchor_step - first_step).clamp_min(1).to(coords.dtype)          # [B,N]

    idx_first = first_step.clamp(0, SL - 1).view(B, 1, N, 1).expand(B, 1, N, 2)
    p_first = coords.gather(1, idx_first).squeeze(1)                           # [B,N,2]
    idx_last = anchor_step.clamp(0, SL - 1).view(B, 1, N, 1).expand(B, 1, N, 2)
    p_last = coords.gather(1, idx_last).squeeze(1)                             # [B,N,2]
    vel_fallback = (p_last - p_first) / span_t.unsqueeze(-1)
    fallback_ok = has_two & (torch.linalg.vector_norm(vel_fallback, dim=-1) <= max_step_m)

    # 优先级：短窗最小二乘 > 首末两点 > 零速度
    use_fallback = (~ok) & fallback_ok
    vel = torch.where(ok.unsqueeze(-1), vel,
                      torch.where(use_fallback.unsqueeze(-1), vel_fallback,
                                  torch.zeros_like(vel)))
    return vel


def fit_acceleration(coords, valid, anchor_step, span=None,
                     samples_per_second=1.0, max_accel_mps2=MAX_ACCEL_MPS2):
    """最小二乘拟合"米/采样步²"纵向加速度。

    对中心化时间做**二次**最小二乘。模型：

        p(τ) ≈ A0 + v·c + β·c²,      c = τ − τ̄

    正规方程是 3×3：

        [ N   S1  S2 ] [A0]   [R0]
        [ S1  S2  S3 ] [ v] = [R1]      Si = Σw·c^i,  Ri = Σw·c^i·p
        [ S2  S3  S4 ] [ β]   [R2]

    ⚠ 不能先固定 A0 = p̄ 再解 2×2 —— 这是错的（踩过）：
      最小二乘的常数项是 A0 = (R0 − S1·v − S2·β)/N，它依赖 β；
      即使 c 已中心化（S1=0），S2 = Σc² ≠ 0 仍使 A0 与 β 耦合。
      错误做法会在 30 帧匀加速轨迹上把真实 a=0.02 算成 0.00887（偏差 56%）。
      这里用 Schur 补消去 A0，得到只含 v、β 的 2×2：

        m11 = S2 − S1²/N     m12 = S3 − S1·S2/N     m22 = S4 − S2²/N
        r1  = R1 − S1·R0/N   r2  = R2 − S2·R0/N
        β   = (r2·m11 − r1·m12) / (m11·m22 − m12²)
        a   = 2β
      已用 numpy 对拍：匀加速 a=0.02 精确还原，带掩码场景同样正确。

    返回 [B, N, 2]，单位 米/步²。
    """
    if coords.dim() != 4 or coords.size(-1) != 2:
        raise ValueError('coords 应为 [B, SL, N, 2]，实际 %s' % (tuple(coords.shape),))
    B, SL, N, _ = coords.shape

    t = torch.arange(SL, device=coords.device).view(1, SL, 1)
    tau = (t - anchor_step.view(B, 1, N)).to(coords.dtype)          # [B,SL,N]

    keep = valid
    if span is not None:
        keep = keep & (tau >= -float(span))

    w = keep.to(coords.dtype)
    n_eff = w.sum(dim=1)                                             # [B,N]
    mean_tau = (tau * w).sum(dim=1) / n_eff.clamp_min(1.0)           # [B,N]
    c = (tau - mean_tau.unsqueeze(1)) * w                             # [B,SL,N]  已乘权重

    def mom(k):
        """Σ w·c^k，返回 [B,N]。c 已经乘过一次 w，所以 k>=1 时直接 (c**k).sum()；
        k=0 时要用 n_eff（=Σw），不能用 SL。"""
        return n_eff if k == 0 else (c ** k).sum(dim=1)

    def r(k):
        """Σ w·c^k·p，返回 [B,N,2]。

        ⚠ k=0 时必须显式乘 w：R0 = Σ w·p。
          这里曾经写成 ck = ones_like(c) 导致 R0 = Σ p（把 w=0 的帧也算进去），
          在 span 截断/部分帧无效时会让正规方程右端失真，
          实测 span=5 时匀加速轨迹把 a=0.02 算成 0。
        """
        ck = w if k == 0 else c ** k
        return (ck.unsqueeze(-1) * coords).sum(dim=1)

    S1, S2, S3, S4 = mom(1), mom(2), mom(3), mom(4)
    R0, R1, R2 = r(0), r(1), r(2)
    Nn = n_eff.clamp_min(1.0)

    m11 = S2 - S1 * S1 / Nn
    m12 = S3 - S1 * S2 / Nn
    m22 = S4 - S2 * S2 / Nn
    r1 = R1 - (S1 / Nn).unsqueeze(-1) * R0
    r2 = R2 - (S2 / Nn).unsqueeze(-1) * R0

    det = m11 * m22 - m12 * m12                                      # [B,N]
    ok = (n_eff >= MIN_ACCEL_POINTS) & (det > MIN_TIME_VAR)
    det_safe = torch.where(ok, det, torch.ones_like(det))
    beta = (r2 * m11.unsqueeze(-1) - r1 * m12.unsqueeze(-1)) / det_safe.unsqueeze(-1)
    acc = 2.0 * beta                                                 # [B,N,2]

    # 物理上限：普通车纵向加速度很少超过 4 m/s²（≈1.44 km/h/s）
    fps = max(1e-6, float(samples_per_second))
    max_step2 = float(max_accel_mps2) / (fps * fps)                  # 米/步²
    too_big = torch.linalg.vector_norm(acc, dim=-1) > max_step2
    ok = ok & (~too_big)
    return torch.where(ok.unsqueeze(-1), acc, torch.zeros_like(acc))


def take_at(coords, step):
    """按 [B,N] 的时间下标，从 coords [B,SL,N,2] 取出对应帧 → [B,N,2]。

    统一入口：features.build_features 与 constant_velocity_baseline 都用它取 anchor，
    避免同一段 gather 表达式在两处各写一遍（一处改了另一处忘改）。
    """
    B, SL, N, C = coords.shape
    idx = step.clamp_min(0).view(B, 1, N, 1).expand(B, 1, N, C)
    return coords.gather(1, idx).squeeze(1)


def constant_velocity_baseline(coords, valid, future_steps, span=None,
                               anchor_step=None, max_coord_m=1e4,
                               samples_per_second=1.0):
    """匀速外推基线。

    返回 (baseline [B,T,N,2], anchor [B,N,2], velocity [B,N,2])。

    外推式：未来第 t 帧（t 从 0 起）
        baseline[t] = anchor + elapsed_t · velocity
        elapsed_t   = (t + 1) + gap
        gap         = (SL − 1) − anchor_step        ← 车在历史窗口里提前消失了几帧

    ⚠ gap 这一步是必需的，不是可选的。
      锚点是"该车最后一个有效帧"，它不一定是历史窗口的最后一帧（SL−1）：
      如果车在第 20 帧被遮挡、历史窗口到第 29 帧，anchor 在全局第 20 帧，
      而未来窗口仍从全局第 30 帧开始 —— 两者之间隔了 10 步。
      原实现直接写 anchor + (t+1)·v，等于把未来第 0 帧当成了 anchor 的下一帧，
      于是整条基线早退了 gap 个步长。以 v = 0.5 m/步、gap = 9 为例，
      基线的每一帧都会偏 4.5 m。
      这种情况只在"中途消失又重现（遮挡）"的车上有影响；一直可见的车 gap = 0，
      公式退化为 anchor + (t+1)·v，与旧行为完全一致。

    samples_per_second 只用于 fit_velocity 的物理速度上限。
    """
    if anchor_step is None:
        anchor_step = last_valid_step(valid)

    B, SL, N, _ = coords.shape
    anchor = take_at(coords, anchor_step)                            # [B,N,2]
    has_hist = (anchor_step >= 0).unsqueeze(-1)
    anchor = torch.where(has_hist, anchor, torch.zeros_like(anchor))

    velocity = fit_velocity(coords, valid, anchor_step, span=span,
                            samples_per_second=samples_per_second)   # [B,N,2]

    # 未来第 t 帧相对 anchor 的真实步数 = (t+1) + gap
    # gap 只在车提前消失时非零；anchor_step = SL-1 时 gap = 0，退化为旧行为
    gap = (SL - 1 - anchor_step).clamp_min(0).to(coords.dtype)                 # [B,N]
    offsets = torch.arange(1, future_steps + 1, device=coords.device,
                           dtype=coords.dtype).view(1, -1, 1)                  # [1,T,1]
    elapsed = offsets + gap.unsqueeze(1)                                       # [B,T,N]

    baseline = anchor.unsqueeze(1) + elapsed.unsqueeze(-1) * velocity.unsqueeze(1)
    # anchor   [B,1,N,2]
    # elapsed  [B,T,N,1]
    # velocity [B,1,N,2]   →  [B,T,N,2]
    if max_coord_m is not None:
        baseline = baseline.clamp(-float(max_coord_m), float(max_coord_m))
    return baseline, anchor, velocity


def constant_acceleration_baseline(coords, valid, future_steps, span=None,
                                   anchor_step=None, max_coord_m=1e4,
                                   samples_per_second=1.0,
                                   accel_span=None, accel_decay_steps=10.0,
                                   anchor=None, velocity=None):
    """匀加速外推（CA）基线，并对二阶项做时间衰减。

        p(t) = anchor + v·elapsed + ½·decay(elapsed)·a·elapsed²
        decay(e) = exp(−e / accel_decay_steps)        ← 时间衰减

    ⚠ 衰减不是可选项：半小时外推时 ½·a·t² 这一项随 t² 增长，
      a 偏 0.01 m/步² 在 t=30 处就是 4.5 米。衰减让二阶项在中远期自动退回匀速，
      这也是 IMM 类方法"多模型加权"思想的简化版——只不过这里用固定衰减而非似然。

    返回 (baseline [B,T,N,2], anchor [B,N,2], velocity [B,N,2], accel [B,N,2])。

    anchor / velocity 可从外部传入以复用：
      启用 CV+CA 混合时，constant_velocity_baseline 已经算过 anchor 和 velocity，
      这里再算一遍是纯浪费（fit_velocity 含 gather/amax/clamp，不便宜）。
      传入后结果与自动计算**逐位相同**（同一个函数、同样的输入）。
    """
    if anchor_step is None:
        anchor_step = last_valid_step(valid)

    B, SL, N, _ = coords.shape
    if anchor is None:
        anchor = take_at(coords, anchor_step)                        # [B,N,2]
        has_hist = (anchor_step >= 0).unsqueeze(-1)
        anchor = torch.where(has_hist, anchor, torch.zeros_like(anchor))

    if velocity is None:
        velocity = fit_velocity(coords, valid, anchor_step, span=span,
                                samples_per_second=samples_per_second)  # [B,N,2]
    accel = fit_acceleration(coords, valid, anchor_step,
                             span=accel_span if accel_span is not None else span,
                             samples_per_second=samples_per_second)  # [B,N,2]

    gap = (SL - 1 - anchor_step).clamp_min(0).to(coords.dtype)                  # [B,N]
    offsets = torch.arange(1, future_steps + 1, device=coords.device,
                           dtype=coords.dtype).view(1, -1, 1)                   # [1,T,1]
    elapsed = offsets + gap.unsqueeze(1)                                       # [B,T,N]

    # 二阶项的时间衰减（τ 越小退化越快；τ<=0 表示不衰减）
    if accel_decay_steps is not None and float(accel_decay_steps) > 0:
        decay = torch.exp(-elapsed / float(accel_decay_steps))                 # [B,T,N]
    else:
        decay = torch.ones_like(elapsed)

    second = 0.5 * decay.unsqueeze(-1) * elapsed.square().unsqueeze(-1) * accel.unsqueeze(1)
    baseline = anchor.unsqueeze(1) + elapsed.unsqueeze(-1) * velocity.unsqueeze(1) + second
    if max_coord_m is not None:
        baseline = baseline.clamp(-float(max_coord_m), float(max_coord_m))
    return baseline, anchor, velocity, accel


def blend_baselines(cv, ca, weight):
    """按权重混合两条基线：out = (1−w)·cv + w·ca。

    cv, ca : [B,T,N,2]
    weight : [B,T,N] 或 [B,N]，取值 [0,1]；w=0 完全退化为匀速基线。
    """
    if weight.dim() == 2:
        weight = weight.unsqueeze(1)
    w = weight.unsqueeze(-1)
    return (1.0 - w) * cv + w * ca


def heading_basis(short_vel, long_vel, samples_per_second=1.0):
    """由历史速度构造每条车的正交基 (along, lateral)。

    short_vel / long_vel : [B, N, 2] 米/采样步
    返回 (unit [B,N,2], lateral [B,N,2])，均为单位向量，右乘可把世界坐标转到车体系。

    速度低于 STILL_SPEED_MPS 时用长窗速度（静止车方向由噪声主导，短窗不可信）。
    """
    speed = torch.linalg.vector_norm(short_vel, dim=-1) * float(samples_per_second)
    pick = torch.where(speed.unsqueeze(-1) > STILL_SPEED_MPS, short_vel, long_vel)
    mag = torch.linalg.vector_norm(pick, dim=-1, keepdim=True)
    fallback = torch.tensor([1.0, 0.0], dtype=pick.dtype, device=pick.device)
    unit = torch.where(mag > MIN_HEADING_M, pick / mag.clamp_min(MIN_HEADING_M), fallback)
    lateral = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
    return unit, lateral


def to_local(world_xy, basis):
    """世界坐标 → 车体系。

    world_xy : [B, T, N, 2]，最后一维是世界 (x, y)
    basis    : (unit [B,N,2], lateral [B,N,2])，均为单位向量
    返回 [B, T, N, 2]，最后一维是 (沿车头, 垂直车头)

    数学：基矩阵 b 的列是 unit/lateral，则 local = world @ b，
          即 local_j = Σ_k world_k · b[k, j] = (x·unit, x·lateral)。
    """
    unit, lateral = basis
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2] 列为基向量
    return torch.einsum('btnk,bnkj->btnj', world_xy, b)


def to_world(local_xy, basis):
    """车体系 → 世界坐标（to_local 的严格逆）。

    local = world @ b  ⇒  world = local @ bᵀ
    """
    unit, lateral = basis
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2]
    return torch.einsum('btnj,bnkj->btnk', local_xy, b)
