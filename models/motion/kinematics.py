"""models/motion/kinematics.py —— 纯数学：速度/加速度拟合、CV 与 CA 基线、车体系变换

只有张量运算：不含 nn.Module、不读 config。所有张量都是米制。
基线选项：
  constant_velocity_baseline     CV 匀速外推（当前主线默认）
  constant_acceleration_baseline CA 匀加速外推（二阶项按 exp(−e/τ) 衰减）
  blend_baselines                CV / CA 按权重混合（motion_baseline='cv_ca_blend'）
"""
import torch

# 物理速度上限（m/s）：城市路口车速几乎不会超过此值。
MAX_SPEED_MPS = 25.0
# 速度最小二乘至少要几个有效点；太少会让 cov/var 数值病态。
MIN_FIT_POINTS = 2
# 中心化时间方差下限，挡住"时间几乎重合"的退化情形。
MIN_TIME_VAR = 1e-3
# 速度低于此值视为静止，朝向退回长窗速度（避免噪声放大方向）。
STILL_SPEED_MPS = 0.35
# 方向向量最小模长（m/s）：低于此值用默认朝向 (1,0)。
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
    返回 [B, N, 2]（米/采样步）。

    必须先中心化（Σ(τ−τ̄)(p−p̄)/Σ(τ−τ̄)²），否则掩码后 τ 非零均值会扭曲斜率。
    拟合失败（有效点太少 / 时间方差过小 / 超物理上限）时：
      退回「锚点 ↔ 该车最早有效帧」的首末两点速度；两点也不可用才给 0。
    """
    if coords.dim() != 4 or coords.size(-1) != 2:
        raise ValueError('coords 应为 [B, SL, N, 2]，实际 %s' % (tuple(coords.shape),))
    B, SL, N, _ = coords.shape
    if valid.shape != (B, SL, N):
        raise ValueError('valid 形状 %s 与 coords 前三维不符' % (tuple(valid.shape),))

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

    fps = max(1e-6, float(samples_per_second))
    max_step_m = MAX_SPEED_MPS / fps
    too_fast = torch.linalg.vector_norm(vel, dim=-1) > max_step_m
    ok = ok & (~too_fast)

    # ---------------- 降级估计：首末两点法 ----------------
    step_idx = torch.arange(SL, device=coords.device).view(1, SL, 1).expand(B, SL, N)
    first_step = torch.where(valid, step_idx, torch.full_like(step_idx, SL)).amin(dim=1)
    has_two = (first_step < anchor_step) & (anchor_step >= 0)
    span_t = (anchor_step - first_step).clamp_min(1).to(coords.dtype)

    idx_first = first_step.clamp(0, SL - 1).view(B, 1, N, 1).expand(B, 1, N, 2)
    p_first = coords.gather(1, idx_first).squeeze(1)
    idx_last = anchor_step.clamp(0, SL - 1).view(B, 1, N, 1).expand(B, 1, N, 2)
    p_last = coords.gather(1, idx_last).squeeze(1)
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

    对中心化时间做**二次**最小二乘：p(τ) ≈ A0 + v·c + β·c²，c = τ − τ̄。
    用 Schur 补消去 A0 后解 v、β 的 2×2（β 与 A0 是耦合的，不能先把 A0 固定成 p̄）：
        m11 = S2 − S1²/N   m12 = S3 − S1·S2/N   m22 = S4 − S2²/N
        β   = (r2·m11 − r1·m12) / (m11·m22 − m12²),   a = 2β
    其中 Si=Σw·c^i、Ri=Σw·c^i·p（k=0 时必须显式乘 w）。
    物理上限 MAX_ACCEL_MPS2；不满足（点数<3 / 行列式退化 / 超上限）返回 0。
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
    c = (tau - mean_tau.unsqueeze(1)) * w                             # [B,SL,N]

    def mom(k):
        """Σ w·c^k，返回 [B,N]。k=0 用 n_eff（=Σw），不能用 SL。"""
        return n_eff if k == 0 else (c ** k).sum(dim=1)

    def r(k):
        """Σ w·c^k·p，返回 [B,N,2]。"""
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

    fps = max(1e-6, float(samples_per_second))
    max_step2 = float(max_accel_mps2) / (fps * fps)                  # 米/步²
    too_big = torch.linalg.vector_norm(acc, dim=-1) > max_step2
    ok = ok & (~too_big)
    return torch.where(ok.unsqueeze(-1), acc, torch.zeros_like(acc))


def take_at(coords, step):
    """按 [B,N] 的时间下标，从 coords [B,SL,N,2] 取出对应帧 → [B,N,2]。"""
    B, SL, N, C = coords.shape
    idx = step.clamp_min(0).view(B, 1, N, 1).expand(B, 1, N, C)
    return coords.gather(1, idx).squeeze(1)


def constant_velocity_baseline(coords, valid, future_steps, span=None,
                               anchor_step=None, max_coord_m=1e4,
                               samples_per_second=1.0):
    """匀速外推基线。

    返回 (baseline [B,T,N,2], anchor [B,N,2], velocity [B,N,2])。
    外推式（t 从 0 起）：
        baseline[t] = anchor + elapsed_t · velocity
        elapsed_t   = (t + 1) + gap,  gap = (SL−1) − anchor_step
    锚点是该车最后一个有效帧（不一定是 SL−1）；gap 是它在历史窗口里提前消失了几帧，
    未来窗口仍从 SL 开始，所以原始步数要加上 gap（否则基线早退 gap 步）。
    """
    if anchor_step is None:
        anchor_step = last_valid_step(valid)

    B, SL, N, _ = coords.shape
    anchor = take_at(coords, anchor_step)
    has_hist = (anchor_step >= 0).unsqueeze(-1)
    anchor = torch.where(has_hist, anchor, torch.zeros_like(anchor))

    velocity = fit_velocity(coords, valid, anchor_step, span=span,
                            samples_per_second=samples_per_second)

    gap = (SL - 1 - anchor_step).clamp_min(0).to(coords.dtype)
    offsets = torch.arange(1, future_steps + 1, device=coords.device,
                           dtype=coords.dtype).view(1, -1, 1)
    elapsed = offsets + gap.unsqueeze(1)

    baseline = anchor.unsqueeze(1) + elapsed.unsqueeze(-1) * velocity.unsqueeze(1)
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
        decay(e) = exp(−e / accel_decay_steps)

    ⚠ 衰减不是可选项：½·a·t² 随 t² 增长，a 偏 0.01 m/步² 在 t=30 处就是 4.5 米。
      衰减让二阶项在中远期自动退回匀速（IMM 类"多模型加权"思想的简化版）。
    返回 (baseline [B,T,N,2], anchor [B,N,2], velocity [B,N,2], accel [B,N,2])。
    anchor / velocity 可外部传入复用（启用 CV+CA 混合时 CV 已算过）。
    """
    if anchor_step is None:
        anchor_step = last_valid_step(valid)

    B, SL, N, _ = coords.shape
    if anchor is None:
        anchor = take_at(coords, anchor_step)
        has_hist = (anchor_step >= 0).unsqueeze(-1)
        anchor = torch.where(has_hist, anchor, torch.zeros_like(anchor))

    if velocity is None:
        velocity = fit_velocity(coords, valid, anchor_step, span=span,
                                samples_per_second=samples_per_second)
    accel = fit_acceleration(coords, valid, anchor_step,
                             span=accel_span if accel_span is not None else span,
                             samples_per_second=samples_per_second)

    gap = (SL - 1 - anchor_step).clamp_min(0).to(coords.dtype)
    offsets = torch.arange(1, future_steps + 1, device=coords.device,
                           dtype=coords.dtype).view(1, -1, 1)
    elapsed = offsets + gap.unsqueeze(1)

    if accel_decay_steps is not None and float(accel_decay_steps) > 0:
        decay = torch.exp(-elapsed / float(accel_decay_steps))
    else:
        decay = torch.ones_like(elapsed)

    second = 0.5 * decay.unsqueeze(-1) * elapsed.square().unsqueeze(-1) * accel.unsqueeze(1)
    baseline = anchor.unsqueeze(1) + elapsed.unsqueeze(-1) * velocity.unsqueeze(1) + second
    if max_coord_m is not None:
        baseline = baseline.clamp(-float(max_coord_m), float(max_coord_m))
    return baseline, anchor, velocity, accel


def blend_baselines(cv, ca, weight):
    """按权重混合两条基线：out = (1−w)·cv + w·ca。

    cv, ca : [B,T,N,2]；weight : [B,T,N] 或 [B,N]（[0,1]）。
    """
    if weight.dim() == 2:
        weight = weight.unsqueeze(1)
    w = weight.unsqueeze(-1)
    return (1.0 - w) * cv + w * ca


def heading_basis(short_vel, long_vel, samples_per_second=1.0):
    """由历史速度构造每条车的正交基 (along, lateral)。

    short_vel / long_vel : [B, N, 2] 米/采样步
    速度低于 STILL_SPEED_MPS 时用长窗速度（静止车方向由噪声主导）。
    幅值阈值用 m/s（MIN_HEADING_M，与同学一致）：低于此值用默认朝向 (1,0)。
    """
    sps = max(1e-6, float(samples_per_second))
    speed = torch.linalg.vector_norm(short_vel, dim=-1) * sps
    pick = torch.where(speed.unsqueeze(-1) > STILL_SPEED_MPS, short_vel, long_vel)
    mag = torch.linalg.vector_norm(pick, dim=-1, keepdim=True)
    thr = MIN_HEADING_M / sps
    fallback = torch.tensor([1.0, 0.0], dtype=pick.dtype, device=pick.device)
    unit = torch.where(mag > thr, pick / mag.clamp_min(thr), fallback)
    lateral = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
    return unit, lateral


def to_local(world_xy, basis):
    """世界坐标 → 车体系：local_j = Σ_k world_k · b[k,j]，b 的列是 unit/lateral。"""
    unit, lateral = basis
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2]
    return torch.einsum('btnk,bnkj->btnj', world_xy, b)


def to_world(local_xy, basis):
    """车体系 → 世界坐标（to_local 的严格逆）：world = local @ bᵀ。"""
    unit, lateral = basis
    b = torch.stack((unit, lateral), dim=-1)                         # [B,N,2,2]
    return torch.einsum('btnj,bnkj->btnk', local_xy, b)
