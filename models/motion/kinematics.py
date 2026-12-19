"""models/motion/kinematics.py —— 纯数学：速度拟合、匀速基线、车体系变换

只有张量运算：不含 nn.Module、不读 config。所有张量都是米制。
（旧版里的 fit_acceleration / constant_acceleration_baseline / blend_baselines /
  damped_arc_correction 都是可选实验分支，当前主线只用匀速基线 CV，已删。）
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
