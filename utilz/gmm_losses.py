"""GMM objectives retained from jwj, applied to the full future in meters."""
import torch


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
    pairs = mean_dist[valid.bool().any(dim=1)][:, triu] # 每对模式的距离
    dad = torch.exp(-pairs / dad_tau).mean() if pairs.numel() else means.sum() * 0.0

    # 3) 弱权重校准：π 对齐 winner
    log_softmax = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = -log_softmax.gather(3, winner_idx).squeeze(3) # [B,SL,N]
    wce = (ce * valid).sum() / valid.sum().clamp(min=1.0)

    return recon + dad_weight * dad + weight_ce_coef * wce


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
    agent_valid = valid.bool().any(dim=1)
    ce = (-(p * logp).sum(-1) * agent_valid).sum() / agent_valid.sum().clamp_min(1)

    return reg + ce_weight * ce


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
