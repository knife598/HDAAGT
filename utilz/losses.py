"""
utilz/losses.py —— 损失函数的唯一出口

三类损失都可在这里选择，train_test.py 只调用 compute_loss()：

    loss_type = 'ce'     纯交叉熵（原版行为：mask_empty_in_loss 决定是否忽略空槽）
    loss_type = 'ce_l1'  交叉熵 + λ·L1(期望位置, 真值)/scale（"实验二"）
    兼容旧写法：不写 loss_type，只写 expect_l1_lambda > 0 → 自动视为 'ce_l1'

为什么要有 L1 项
---------------------------
逐轴 1024 类交叉熵只判断"真值那格的概率够不够高"，对"错 1 格"与"错 400 格"
给同样的惩罚；模型一旦没把握就把概率押到远处的峰上，解码出来离真值几百像素
"""
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# 交叉熵（分类项）
# ----------------------------------------------------------------------------
def build_criterion(config):
    """ignore_index=0：空槽（target 全 0）不进 loss。真实坐标 >= 1"""
    if loss_type(config) in ('smooth_l1', 'gmm_nll', 'gmm_wta', 'gmm_dad', 'gmm_mtr', 'gmm_nll_wta'):
        return None
    if config.get('mask_empty_in_loss', False):
        return nn.CrossEntropyLoss(ignore_index=0)
    return nn.CrossEntropyLoss()
"""nn.CrossEntropyLoss()为torch内部函数"""

# ----------------------------------------------------------------------------
# 交叉熵 + λ·L1(期望位置, 真值)
# ----------------------------------------------------------------------------
def expect_distance_loss(outputs, Target, lam, scale=50.0, ignore_empty=True):
    """分类交叉熵 + λ·L1(期望位置, 真值)／scale

    参数
    ----
    outputs : [B, SL, N, 2, 1024]  每个槽、每个轴（x/y）的 1024 类 logits
    Target  : [B, SL, N, 2]        真值格子编号（空槽 = 0）
    lam     : 距离项权重；=0 时调用方应走纯 CE 分支
    scale   : 把像素折算成与交叉熵同量纲的常数（默认 50 px）
    ignore_empty : True = 空槽（target==0）不参与 CE，等价于实验 A 的开关

    SOS/EOS 两帧由 compute_loss 统一切掉，这里不管。
    返回 (loss, ce, l1_px)：后两个是 detach 过的标量，只用于日志观察
    """
    n_cls = outputs.size(-1)
    idx = torch.arange(n_cls, device=outputs.device, dtype=outputs.dtype)

    logp = torch.log_softmax(outputs, dim=-1)                  # [B,SL,N,2,1024]
    tgt = Target.long().unsqueeze(-1)                          # [B,SL,N,2,1]
    tgt_safe = tgt.clamp(0, n_cls - 1)
    valid = tgt.squeeze(-1) != 0                               # [B,SL,N,2] 真车才算数

    # ---- 1) 交叉熵 ----
    ce_pos = -logp.gather(-1, tgt_safe).squeeze(-1)            # [B,SL,N,2]
    w_ce = valid.to(ce_pos.dtype) if ignore_empty else torch.ones_like(ce_pos)
    ce = (ce_pos * w_ce).sum() / w_ce.sum().clamp(min=1.0)     # 加权平均，避免整批全空时 nan

    # ---- 2) 期望位置：按类别概率加权求和（分块算）----
    expect = torch.zeros(Target.shape, device=outputs.device, dtype=outputs.dtype)
    for s in range(0, n_cls, 256):
        e = min(s + 256, n_cls)
        expect += (logp[..., s:e].exp() * idx[s:e]).sum(-1)

    # ---- 3) 距离项：只对真车生效----
    l1 = (expect - Target.float()).abs()
    w_l1 = valid.to(l1.dtype)
    l1_px = (l1 * w_l1).sum() / w_l1.sum().clamp(min=1.0)

    loss = ce + lam * (l1_px / scale)
    return loss, ce.detach(), l1_px.detach()


# ----------------------------------------------------------------------------
# 米制连续回归：smooth-L1（Huber，β 默认 1 米）
# ----------------------------------------------------------------------------
def _time_weights(SL, config, device):
    """逐帧损失权重。uniform=全 1；ramp/quad/cubic=从 1 升到 loss_time_weight_end。"""
    mode = str(config.get('loss_time_weight', 'uniform')).strip().lower()
    if mode == 'uniform':
        return torch.ones(SL, device=device, dtype=torch.float)
    end = float(config.get('loss_time_weight_end', 15.0))
    t = torch.arange(SL, device=device, dtype=torch.float) / max(SL - 1, 1)
    if mode == 'ramp':
        return 1.0 + (end - 1.0) * t
    if mode == 'quad':
        return 1.0 + (end - 1.0) * t ** 2
    if mode == 'cubic':
        return 1.0 + (end - 1.0) * t ** 3
    raise ValueError("loss_time_weight 只支持 uniform / ramp / quad / cubic，当前 %r" % mode)


def smooth_l1_loss(outputs, Target, valid, beta=1.0, time_weights=None):
    """绝对米坐标的 smooth-L1 损失，只对真车/有效帧求平均。

    outputs : [B, SL, N, 2]  预测绝对坐标（米）
    Target  : [B, SL, N, 2]  真值绝对坐标（米）
    valid   : [B, SL, N]     0/1 空槽掩码
    """
    diff = outputs - Target
    abs_d = diff.abs()
    loss = torch.where(abs_d <= beta,
                       0.5 * diff * diff / beta,
                       abs_d - 0.5 * beta)
    # 每个 (帧, 车) 两个坐标轴都算，再对有效位置求平均
    w = valid.unsqueeze(-1).to(loss.dtype)          # [B, SL, N, 1]
    if time_weights is not None:
        w = w * time_weights.view(1, -1, 1, 1)
    return (loss * w).sum() / w.sum().clamp(min=1.0)


# ----------------------------------------------------------------------------
# 米制多模态回归：GMM 负对数似然（每分量独立 x/y 高斯 + softmax 混合权重）
# ----------------------------------------------------------------------------
def gmm_nll_loss(outputs, Target, valid, n_components=5,
                 log_std_min=-2.0, log_std_max=2.0, residual_clip=20.0,
                 time_weights=None, entropy_weight=0.0):
    """GMM NLL，只对真车/有效帧求平均。

    outputs : [B, SL, N, K*5]，布局为
              [logit_0..logit_{K-1}, mu0_x,mu0_y,...,mu{K-1}_x,mu{K-1}_y,
               logstd0_x,logstd0_y,...,logstd{K-1}_x,logstd{K-1}_y]
    Target  : [B, SL, N, 2] 真值绝对坐标（米）
    valid   : [B, SL, N]    0/1 空槽掩码
    """
    import math
    B, SL, N, D = outputs.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = outputs[..., :K]                       # [B,SL,N,K]
    means = outputs[..., K:K + 2*K].view(B, SL, N, K, 2)
    log_std = outputs[..., K + 2*K:].view(B, SL, N, K, 2).clamp(log_std_min, log_std_max)
    std = log_std.exp()

    tgt = Target.unsqueeze(3)                       # [B,SL,N,1,2]
    diff = tgt - means                              # [B,SL,N,K,2]
    # 残差 clamp：防止远点相对小方差分量时 (diff/std)^2 溢出 → 梯度爆炸
    r = (diff / std).clamp(-residual_clip, residual_clip)
    log_p = -0.5 * r * r - log_std - 0.5 * math.log(2 * math.pi)
    log_p = log_p.sum(-1)                           # [B,SL,N,K]
    log_pi = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    log_p_total = torch.logsumexp(log_pi + log_p, dim=-1)   # [B,SL,N]
    nll = -log_p_total
    w = valid.to(nll.dtype)
    if time_weights is not None:
        w = w * time_weights.view(1, -1, 1)
    loss = (nll * w).sum() / w.sum().clamp(min=1.0)
    if entropy_weight != 0.0:
        # 熵正则：λ>0 惩罚高熵（逼 π 更尖）；λ<0 奖励高熵（鼓励多峰）
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp(min=1e-8))).sum(-1)   # [B,SL,N]
        ent = (entropy * valid).sum() / valid.sum().clamp(min=1.0)
        loss = loss + entropy_weight * ent
    return loss


# ----------------------------------------------------------------------------
# GMM winner-take-all（WTA）：每辆车整条轨迹只训练最接近真值的那个模式，
# 同时用交叉熵把混合权重校准到“选中最优模式”。直接针对 top-1 模式选不中的瓶颈。
# ----------------------------------------------------------------------------
def gmm_wta_loss(outputs, Target, valid, n_components=5,
                 log_std_min=-2.0, log_std_max=2.0, residual_clip=20.0,
                 weight_loss_coef=1.0):
    import math
    B, SL, N, D = outputs.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = outputs[..., :K]                       # [B,SL,N,K]
    means = outputs[..., K:K + 2*K].view(B, SL, N, K, 2)
    log_std = outputs[..., K + 2*K:].view(B, SL, N, K, 2).clamp(log_std_min, log_std_max)
    std = log_std.exp()

    tgt = Target.unsqueeze(3)                       # [B,SL,N,1,2]
    diff = tgt - means
    r = (diff / std).clamp(-residual_clip, residual_clip)
    log_p = -0.5 * r * r - log_std - 0.5 * math.log(2 * math.pi)   # [B,SL,N,K,2]
    log_p = log_p.sum(-1)                           # [B,SL,N,K]

    w = valid.unsqueeze(-1)                         # [B,SL,N,1]
    # 每辆车整条轨迹上，各模式的负对数似然，取最小者作为 winner
    nll_k = -(log_p * w).sum(1)                     # [B,N,K]
    winner = nll_k.argmin(-1)                       # [B,N]
    winner_idx = winner.unsqueeze(1).unsqueeze(-1).expand(B, SL, N, 1)  # [B,SL,N,1]

    # 重建项：只回传 winner 模式的梯度
    nll = -log_p                                    # [B,SL,N,K]
    nll_winner = nll.gather(3, winner_idx).squeeze(3)   # [B,SL,N]
    recon = (nll_winner * valid).sum() / valid.sum().clamp(min=1.0)

    # 权重项：预测 logits 与 winner one-hot 的交叉熵，让混合权重学会选最优模式
    log_softmax = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -log_softmax.gather(3, winner_idx).squeeze(3)    # [B,SL,N]
    wce = (ce * valid).sum() / valid.sum().clamp(min=1.0)

    return recon + float(weight_loss_coef) * wce


# ----------------------------------------------------------------------------
# DAD：赢者重建（WTA）+ 多样性损失（把 K 个模式拉开）+ 弱权重校准（π 对齐赢者）
# ----------------------------------------------------------------------------
def gmm_dad_loss(outputs, Target, valid, n_components=5,
                 dad_weight=1.0, dad_tau=1.0, weight_ce_coef=0.1):
    """DAD（Diverse and Admissible Trajectory forecasting）风格损失。

    1) WTA 重建：只训练最接近真值的那个模式的均值（L2）；
    2) 多样性：把 K 个模式的整条轨迹彼此推开（exp(-dist/τ) 惩罚近邻模式）；
    3) 弱权重校准：用交叉熵让 π 对齐 winner，保证 top-1 有据可依（系数小）。
    """
    B, SL, N, D = outputs.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = outputs[..., :K]                          # [B,SL,N,K]
    means = outputs[..., K:K + 2*K].view(B, SL, N, K, 2)

    tgt = Target.unsqueeze(3)                          # [B,SL,N,1,2]
    err_k = torch.sqrt(torch.pow(means - tgt, 2).sum(-1) + 1e-8)   # [B,SL,N,K]
    w = valid.unsqueeze(-1)                            # [B,SL,N,1]
    den = w.sum(1).clamp(min=1.0)                      # [B,N,1]
    ade_k = (err_k * w).sum(1) / den                   # [B,N,K] 每模式整轨迹 ADE
    winner = ade_k.argmin(-1)                          # [B,N]
    winner_idx = winner.unsqueeze(1).unsqueeze(-1).expand(B, SL, N, 1)  # [B,SL,N,1]

    # 1) WTA 重建
    recon = err_k.gather(3, winner_idx).squeeze(3)     # [B,SL,N]
    recon = (recon * valid).sum() / valid.sum().clamp(min=1.0)

    # 2) 多样性：每个真车 K 个模式两两距离尽量大
    mi = means.unsqueeze(3)                            # [B,SL,N,K,1,2]
    mj = means.unsqueeze(4)                            # [B,SL,N,1,K,2]
    dist = torch.sqrt(torch.pow(mi - mj, 2).sum(-1) + 1e-8) * w.unsqueeze(-1)  # [B,SL,N,K,K]
    mean_dist = dist.sum(1) / den.unsqueeze(-1)        # [B,N,K,K]
    triu = torch.triu(torch.ones(K, K, device=means.device), diagonal=1).bool()
    pairs = mean_dist.masked_select(triu.unsqueeze(0)) # 每对模式的距离
    dad = torch.exp(-pairs / dad_tau).mean()

    # 3) 弱权重校准：π 对齐 winner
    log_softmax = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -log_softmax.gather(3, winner_idx).squeeze(3) # [B,SL,N]
    wce = (ce * valid).sum() / valid.sum().clamp(min=1.0)

    return recon + dad_weight * dad + weight_ce_coef * wce


# ----------------------------------------------------------------------------
# MTR 式：轨迹级 soft WTA + 模式分类软目标。
# 模式权重按“整条轨迹 ADE”的 softmax 计算（对齐 minADE），而不是逐帧似然。
# ----------------------------------------------------------------------------
def gmm_mtr_loss(outputs, Target, valid, n_components=5, tau=1.0, ce_weight=1.0):
    """轨迹级 soft WTA 回归 + 模式分类软目标。

    1) 对每辆车算每个模式的整轨迹 ADE，软目标 p = softmax(-ADE_k / tau)；
    2) soft WTA 回归：各模式均值按 p 加权回归（最接近真值的模式梯度最大）；
    3) 分类：预测 logits（按有效帧平均）对齐软目标 p，训练“该选哪个模式”。
    """
    B, SL, N, D = outputs.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = outputs[..., :K]                          # [B,SL,N,K]
    means = outputs[..., K:K + 2*K].view(B, SL, N, K, 2)
    tgt = Target.unsqueeze(3)                          # [B,SL,N,1,2]
    err_k = torch.sqrt(torch.pow(means - tgt, 2).sum(-1) + 1e-8)   # [B,SL,N,K]
    w = valid.unsqueeze(-1)                            # [B,SL,N,1]
    den = w.sum(1).clamp(min=1.0)                      # [B,N,1]
    ade_k = (err_k * w).sum(1) / den                   # [B,N,K] 每模式整轨迹 ADE

    p = torch.softmax(-ade_k / tau, dim=-1).detach()   # [B,N,K] 软目标（不回传）

    # 硬 WTA 回归：只训练最接近真值的那个模式（避免软加权把模式拉坍缩）
    winner = ade_k.argmin(-1)                          # [B,N]
    winner_idx = winner.unsqueeze(1).unsqueeze(-1).expand(B, SL, N, 1)  # [B,SL,N,1]
    recon = err_k.gather(3, winner_idx).squeeze(3)     # [B,SL,N] 赢者的逐帧 L2
    reg = (recon * valid).sum() / valid.sum().clamp(min=1.0)

    # 分类：预测 logits 对齐软目标
    logits_agent = (logits * w).sum(1) / den           # [B,N,K]
    logp = logits_agent - torch.logsumexp(logits_agent, dim=-1, keepdim=True)
    ce = -(p * logp).sum(-1).mean()

    return reg + ce_weight * ce


# ----------------------------------------------------------------------------
# 混合：NLL（校准 π，保 top-1）+ 硬 WTA 赢者 L2（磨尖最接近真值的模式，保 minADE_K）
# ----------------------------------------------------------------------------
def gmm_nll_wta_loss(outputs, Target, valid, n_components=5,
                     log_std_min=-2.0, log_std_max=2.0, residual_clip=20.0,
                     wta_weight=0.5):
    import math
    B, SL, N, D = outputs.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = outputs[..., :K]                          # [B,SL,N,K]
    means = outputs[..., K:K + 2*K].view(B, SL, N, K, 2)
    log_std = outputs[..., K + 2*K:].view(B, SL, N, K, 2).clamp(log_std_min, log_std_max)
    std = log_std.exp()

    tgt = Target.unsqueeze(3)                          # [B,SL,N,1,2]
    diff = tgt - means
    r = (diff / std).clamp(-residual_clip, residual_clip)
    log_p = -0.5 * r * r - log_std - 0.5 * math.log(2 * math.pi)
    log_p = log_p.sum(-1)                              # [B,SL,N,K]
    log_pi = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    log_p_total = torch.logsumexp(log_pi + log_p, dim=-1)   # [B,SL,N]
    nll = -log_p_total
    w = valid.to(nll.dtype)
    nll_loss = (nll * w).sum() / w.sum().clamp(min=1.0)

    # 硬 WTA 赢者 L2：只磨尖最接近真值的那个模式
    err_k = torch.sqrt(torch.pow(means - tgt, 2).sum(-1) + 1e-8)   # [B,SL,N,K]
    den = w.unsqueeze(-1).sum(1).clamp(min=1.0)                    # [B,N,1]
    ade_k = (err_k * w.unsqueeze(-1)).sum(1) / den                 # [B,N,K]
    winner = ade_k.argmin(-1)                                      # [B,N]
    winner_idx = winner.unsqueeze(1).unsqueeze(-1).expand(B, SL, N, 1)
    winner_err = err_k.gather(3, winner_idx).squeeze(3)            # [B,SL,N]
    wta = (winner_err * valid).sum() / valid.sum().clamp(min=1.0)

    return nll_loss + wta_weight * wta


# ----------------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------------
def loss_type(config):
    t = config.get('loss_type')
    if t:
        return str(t).strip().lower()
    if float(config.get('expect_l1_lambda', 0) or 0) > 0:
        return 'ce_l1'
    return 'ce'


def compute_loss(outputs, Target, valid, config, criterion):
    """返回 (loss, ce, l1_px)；纯 CE 分支的 ce/l1_px 为 None。

    统一切掉 SOS/EOS 两帧：它们的目标是哨兵值 1008/1016（借用了坐标词表
    的两个格子），是无意义的分类项。原码评测时用 outputs[:, 1:-1]，训练里却
    算进了 loss，这里对齐
    """
    o, t = (outputs[:, 1:-1], Target[:, 1:-1]) if outputs.size(1) > 2 else (outputs, Target)
    v = valid   # Valid 是未来窗掩码（无 SOS/EOS），不要切帧
    if loss_type(config) == 'smooth_l1':
        beta = float(config.get('smooth_l1_beta', 1.0))
        tw = _time_weights(o.size(1), config, o.device)
        loss = smooth_l1_loss(o, t, v, beta=beta, time_weights=tw)
        return loss, None, None
    if loss_type(config) == 'gmm_nll':
        tw = _time_weights(o.size(1), config, o.device)
        loss = gmm_nll_loss(o, t, v,
                            n_components=int(config.get('gmm_components', 5)),
                            log_std_min=float(config.get('gmm_log_std_min', -2.0)),
                            log_std_max=float(config.get('gmm_log_std_max', 2.0)),
                            residual_clip=float(config.get('gmm_residual_clip', 20.0)),
                            time_weights=tw,
                            entropy_weight=float(config.get('gmm_entropy_weight', 0.0)))
        return loss, None, None
    if loss_type(config) == 'gmm_wta':
        loss = gmm_wta_loss(o, t, v,
                            n_components=int(config.get('gmm_components', 5)),
                            log_std_min=float(config.get('gmm_log_std_min', -2.0)),
                            log_std_max=float(config.get('gmm_log_std_max', 2.0)),
                            residual_clip=float(config.get('gmm_residual_clip', 20.0)),
                            weight_loss_coef=float(config.get('gmm_wta_weight', 1.0)))
        return loss, None, None
    if loss_type(config) == 'gmm_dad':
        loss = gmm_dad_loss(o, t, v,
                            n_components=int(config.get('gmm_components', 5)),
                            dad_weight=float(config.get('gmm_dad_weight', 1.0)),
                            dad_tau=float(config.get('gmm_dad_tau', 1.0)),
                            weight_ce_coef=float(config.get('gmm_dad_weight_ce', 0.1)))
        return loss, None, None
    if loss_type(config) == 'gmm_mtr':
        loss = gmm_mtr_loss(o, t, v,
                            n_components=int(config.get('gmm_components', 5)),
                            tau=float(config.get('gmm_mtr_tau', 1.0)),
                            ce_weight=float(config.get('gmm_mtr_ce_weight', 1.0)))
        return loss, None, None
    if loss_type(config) == 'gmm_nll_wta':
        loss = gmm_nll_wta_loss(o, t, v,
                                n_components=int(config.get('gmm_components', 5)),
                                log_std_min=float(config.get('gmm_log_std_min', -2.0)),
                                log_std_max=float(config.get('gmm_log_std_max', 2.0)),
                                residual_clip=float(config.get('gmm_residual_clip', 20.0)),
                                wta_weight=float(config.get('gmm_nll_wta_weight', 0.5)))
        return loss, None, None
    if loss_type(config) == 'ce_l1':
        return expect_distance_loss(o, t,
                                    float(config.get('expect_l1_lambda', 0.3)),
                                    float(config.get('expect_l1_scale', 50.0)),
                                    ignore_empty=bool(config.get('mask_empty_in_loss', False)))
    loss = criterion(o.reshape(-1, o.size(-1)), t.reshape(-1).long())
    return loss, None, None


def describe(config):
    """一行摘要，写进日志方便回溯本实验用了什么损失。"""
    tw = config.get('loss_time_weight', 'uniform')
    tw_str = "" if tw == 'uniform' else \
        ", 时间权重=%s(end=%g)" % (tw, float(config.get('loss_time_weight_end', 15.0)))
    if loss_type(config) == 'gmm_wta':
        return "loss = GMM winner-take-all(K=%d, log_std∈[%g,%g] m, weight_coef=%g)%s" % (
            int(config.get('gmm_components', 5)),
            float(config.get('gmm_log_std_min', -2.0)),
            float(config.get('gmm_log_std_max', 2.0)),
            float(config.get('gmm_wta_weight', 1.0)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")
    if loss_type(config) == 'gmm_dad':
        return "loss = GMM DAD(K=%d, dad_w=%g, tau=%g, ce=%g)%s" % (
            int(config.get('gmm_components', 5)),
            float(config.get('gmm_dad_weight', 1.0)),
            float(config.get('gmm_dad_tau', 1.0)),
            float(config.get('gmm_dad_weight_ce', 0.1)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")
    if loss_type(config) == 'gmm_mtr':
        return "loss = GMM MTR(K=%d, tau=%g, ce=%g)%s" % (
            int(config.get('gmm_components', 5)),
            float(config.get('gmm_mtr_tau', 1.0)),
            float(config.get('gmm_mtr_ce_weight', 1.0)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")
    if loss_type(config) == 'gmm_nll_wta':
        return "loss = GMM NLL + λ·WTA-赢者L2(K=%d, λ=%g)%s" % (
            int(config.get('gmm_components', 5)),
            float(config.get('gmm_nll_wta_weight', 0.5)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")
    if loss_type(config) == 'gmm_nll':
        ent = config.get('gmm_entropy_weight', 0.0)
        ent_str = "" if ent == 0 else ", 熵正则λ=%g" % float(ent)
        return "loss = GMM NLL(K=%d, log_std∈[%g,%g] m)%s%s%s" % (
            int(config.get('gmm_components', 5)),
            float(config.get('gmm_log_std_min', -2.0)),
            float(config.get('gmm_log_std_max', 2.0)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "",
            ent_str,
            tw_str)
    if loss_type(config) == 'smooth_l1':
        return "loss = smooth-L1/Huber(β=%.2f m)%s%s" % (
            float(config.get('smooth_l1_beta', 1.0)),
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "",
            tw_str)
    if loss_type(config) == 'ce_l1':
        return "loss = CE%s + λ·L1(期望位置)/scale  [λ=%g, scale=%g]" % (
            "(忽略空槽)" if config.get('mask_empty_in_loss', False) else "",
            float(config.get('expect_l1_lambda', 0.3)),
            float(config.get('expect_l1_scale', 50.0)))
    return "loss = CrossEntropy%s" % ("(忽略空槽)" if config.get('mask_empty_in_loss', False) else "")
