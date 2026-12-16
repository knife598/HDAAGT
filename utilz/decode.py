"""
utilz/decode.py —— 类别 logits → 连续坐标 的唯一步骤，以及 ADE/FDE 的定义

----------------------------------
模型的输出是"每个轴 1024 个格子"的分类分布（x 轴一个 1024 类，y 轴一个 1024 类），
必须先把分布"解码"成坐标才能算误差。解码方式直接决定指标：

    topk5  (top_indices*top_values).sum()/top_values.sum()   原版做法，概率加权
    argmax 取概率最大的那一格                                 实测比 topk5 好约 17%
    expect 全分布期望 Σ(i·p_i)                              实测更差，不推荐

注意：训练用 CE 只优化"真值那格的概率"，并不约束"概率质量离真值多远"；而
ADE/FDE 却是欧氏距离。这个错位是本项目误差的主要来源（见 losses.py 的说明）。

指标口径（务必分清）
--------------------
Find_topk_selected_words 里把空槽的预测乘 0（`*flg`），于是空槽误差恒为 0：

    ADE(原始口径) = ADE(只算真车) × 填充率

所以不同数据集/不同窗口长度的"原始口径 ADE"不可直接比较（SinD 填充率≈0.33、
Fisheye-MARC≈0.44）。tools/ 里的分析脚本请用 agent_metrics() 取车口径。
"""
import torch


DEFAULT_K = 5


def decode_positions(pred_logits, mode='topk5', k=DEFAULT_K, ignore_classes=None):
    """把 [..., 2, 1024] 的 logits 解码成 [..., 2] 的坐标。

    pred_logits  : 未 softmax 的 logits，最后一维是 1024 个整数格子
    mode         : 'topk5' | 'argmax' | 'expect'
    ignore_classes : 参与解码前先置零概率的类别列表（例如 SOS/EOS 的 1008/1016）
    """
    probs = pred_logits.softmax(dim=-1)
    if ignore_classes:
        idx = torch.as_tensor(list(ignore_classes), dtype=torch.long, device=probs.device)
        probs = probs.clone()
        probs[..., idx] = 0.0

    mode = str(mode or 'topk5').strip().lower()
    if mode == 'topk5':
        top_values, top_indices = torch.topk(probs, k=k, dim=-1)
        # 只用前 k 个峰做概率加权平均：峰值附近取连续坐标，避免量化误差
        return (top_indices * top_values).sum(-1) / top_values.sum(-1).clamp(min=1e-12)
    if mode == 'argmax':
        return probs.argmax(dim=-1).to(probs.dtype)
    if mode == 'expect':
        n_cls = probs.size(-1)
        idx = torch.arange(n_cls, device=probs.device, dtype=probs.dtype)
        return (probs * idx).sum(-1)
    raise ValueError("未知的 decode_mode: %r（可选 topk5 / argmax / expect）" % (mode,))


def _errors(words, target):
    """返回逐 (样本, 帧, 槽) 的欧氏误差；空槽误差为 0（与原版定义一致）。"""
    flg = target[:, :, :, :1] != 0                  # 空位标记
    diff = words * flg - target
    return torch.sqrt(torch.pow(diff, 2).sum(-1))   # [B, SL, N]


def find_topk_selected_words(pred_logits, target, mode='topk5', k=DEFAULT_K,
                             ignore_classes=None):
    """评估函数：模型输出 + 真值 → (解码坐标, ADE, FDE)。

    默认参数（mode='topk5'）与改造前逐位一致，因此历史结果仍可复现。
    """
    words = decode_positions(pred_logits, mode=mode, k=k, ignore_classes=ignore_classes)
    err = _errors(words, target)
    ade = err.mean()
    fde = err[:, -1].mean()
    return words, ade, fde


def agent_metrics(pred_logits, target, mode='topk5', k=DEFAULT_K, ignore_classes=None,
                  skip_edge_frames=True):
    """车口径指标：只对真实车求平均，并给出填充率，便于跨数据集比较。

    返回 dict: ade / fde（只算真车）、ade_raw / fde_raw（原始口径）、fill_ratio
    """
    tgt = target
    prd = pred_logits
    if skip_edge_frames and tgt.size(1) > 2:        # 训练/测试调用时通常已切掉 SOS/EOS
        tgt, prd = tgt[:, 1:-1], prd[:, 1:-1]
    words = decode_positions(prd, mode=mode, k=k, ignore_classes=ignore_classes)
    flg = (tgt[:, :, :, 0] != 0).to(words.dtype)
    err = torch.sqrt(torch.pow(words - tgt, 2).sum(-1))
    valid = flg.expand_as(err)
    ade_agent = (err * valid).sum() / valid.sum().clamp(min=1.0)
    last = err[:, -1]
    last_valid = valid[:, -1]
    fde_agent = (last * last_valid).sum() / last_valid.sum().clamp(min=1.0)
    fill = flg.mean()
    return dict(ade=float(ade_agent), fde=float(fde_agent),
                ade_raw=float(ade_agent * fill), fde_raw=float(fde_agent * fill),
                fill_ratio=float(fill))


def agent_metrics_meters(pred_logits, target, grid_to_m, mode='topk5', k=DEFAULT_K,
                         ignore_classes=None, skip_edge_frames=False):
    """车口径 + 米制：解码成 grid 后按每样本仿射转米，只对真车求 ADE/FDE。

    grid_to_m : [B, 4] = [scale_x, offset_x, scale_y, offset_y]，每行对应一个样本。
    调用方通常已切掉 SOS/EOS（skip_edge_frames=False）；若传满长序列则设 True。
    """
    tgt = target
    prd = pred_logits
    if skip_edge_frames and tgt.size(1) > 2:
        tgt, prd = tgt[:, 1:-1], prd[:, 1:-1]

    words = decode_positions(prd, mode=mode, k=k, ignore_classes=ignore_classes)  # [B, SL, N, 2]
    sx = grid_to_m[:, 0].view(-1, 1, 1)
    ox = grid_to_m[:, 1].view(-1, 1, 1)
    sy = grid_to_m[:, 2].view(-1, 1, 1)
    oy = grid_to_m[:, 3].view(-1, 1, 1)

    words_m = torch.stack([
        words[..., 0] * sx + ox,
        words[..., 1] * sy + oy,
    ], dim=-1)
    tgt_m = torch.stack([
        tgt[..., 0].float() * sx + ox,
        tgt[..., 1].float() * sy + oy,
    ], dim=-1)

    flg = (tgt[..., 0] != 0).to(words_m.dtype)          # [B, SL, N] 真车
    err = torch.sqrt(torch.pow(words_m - tgt_m, 2).sum(-1))
    ade = (err * flg).sum() / flg.sum().clamp(min=1.0)
    fde = (err[:, -1] * flg[:, -1]).sum() / flg[:, -1].sum().clamp(min=1.0)
    return dict(ade=float(ade), fde=float(fde))


def regression_metrics(pred, target, valid):
    """米制连续回归的车口径 ADE/FDE。

    pred   : [B, SL, N, 2] 预测绝对坐标（米）
    target : [B, SL, N, 2] 真值绝对坐标（米）
    valid  : [B, SL, N]    0/1 空槽掩码
    """
    flg = valid.to(pred.dtype)
    err = torch.sqrt(torch.pow(pred - target, 2).sum(-1))  # [B, SL, N]
    ade = (err * flg).sum() / flg.sum().clamp(min=1.0)
    fde = (err[:, -1] * flg[:, -1]).sum() / flg[:, -1].sum().clamp(min=1.0)
    return dict(ade=float(ade), fde=float(fde))


def regression_metrics_scaled(pred, target, valid, scales):
    """网格 Δ 回归的车口径 ADE/FDE：把 token 位移按每样本 scale 换算成米。

    pred / target : [B, SL, N, 2] token 位移
    scales        : [B, 2] = [scale_x, scale_y]（GridToMeters 的第 0、2 列）
    """
    s = scales.to(pred.dtype).view(-1, 1, 1, 2)
    pred_m = pred * s
    target_m = target * s
    flg = valid.to(pred.dtype)
    err = torch.sqrt(torch.pow(pred_m - target_m, 2).sum(-1))
    ade = (err * flg).sum() / flg.sum().clamp(min=1.0)
    fde = (err[:, -1] * flg[:, -1]).sum() / flg[:, -1].sum().clamp(min=1.0)
    return dict(ade=float(ade), fde=float(fde))


def gmm_metrics(pred, target, valid, n_components=5, oracle=False):
    """GMM 输出的车口径 ADE/FDE。

    默认（oracle=False）取混合权重最大的分量均值作为预测点（top-1，公平口径）。
    oracle=True 时额外给出 best-of-K minADE：每辆车整条轨迹在 K 个模式里选
    最接近真值的那个模式，再用它算 ADE/FDE。这是乐观上界，只用于诊断多模态潜力。
    """
    B, SL, N, D = pred.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"

    logits = pred[..., :K]                          # [B,SL,N,K]
    means = pred[..., K:K + 2*K].view(B, SL, N, K, 2)
    probs = torch.softmax(logits, dim=-1)
    best = probs.argmax(dim=-1, keepdim=True)       # [B,SL,N,1]
    idx = best.unsqueeze(-1).expand(B, SL, N, 1, 2) # [B,SL,N,1,2]
    mu = torch.gather(means, 3, idx).squeeze(3)     # [B,SL,N,2]

    flg = valid.to(mu.dtype)
    err = torch.sqrt(torch.pow(mu - target, 2).sum(-1))
    ade = (err * flg).sum() / flg.sum().clamp(min=1.0)
    fde = (err[:, -1] * flg[:, -1]).sum() / flg[:, -1].sum().clamp(min=1.0)
    out = dict(ade=float(ade), fde=float(fde))

    # 混合均值解码：Σ π_k · μ_k，一个更稳的非 oracle 单点预测
    mu_mix = (probs.unsqueeze(-1) * means).sum(3)    # [B,SL,N,2]
    err_mix = torch.sqrt(torch.pow(mu_mix - target, 2).sum(-1))
    out['ade_mixture'] = float((err_mix * flg).sum() / flg.sum().clamp(min=1.0))
    out['fde_mixture'] = float((err_mix[:, -1] * flg[:, -1]).sum() / flg[:, -1].sum().clamp(min=1.0))

    if oracle:
        tgt = target.unsqueeze(3)                    # [B,SL,N,1,2]
        err_k = torch.sqrt(torch.pow(means - tgt, 2).sum(-1))   # [B,SL,N,K]
        w = valid.unsqueeze(-1)                      # [B,SL,N,1]
        den = w.sum(1).clamp(min=1.0)                # [B,N,1] 每辆车有效帧数
        ade_k = (err_k * w).sum(1) / den             # [B,N,K] 每模式整轨迹 ADE
        best_k = ade_k.argmin(-1)                    # [B,N] 每辆车选最优模式
        ade_oracle = torch.gather(ade_k, 2, best_k.unsqueeze(-1)).squeeze(-1)  # [B,N]
        fde_k = err_k[:, -1]                         # [B,N,K]
        fde_oracle = torch.gather(fde_k, 2, best_k.unsqueeze(-1)).squeeze(-1)  # [B,N]

        agent_valid = (den.squeeze(-1) > 0).to(flg.dtype)   # [B,N] 有未来轨迹的车
        last_valid = flg[:, -1]                              # [B,N]
        out['ade_oracle'] = float((ade_oracle * agent_valid).sum() / agent_valid.sum().clamp(min=1.0))
        out['fde_oracle'] = float((fde_oracle * last_valid).sum() / last_valid.sum().clamp(min=1.0))
    return out


def gmm_decode_top1(pred, n_components=5):
    """GMM 输出解码：取混合权重最大的分量均值，返回 [B, SL, N, 2] 的位移/坐标。"""
    B, SL, N, D = pred.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"
    logits = pred[..., :K]
    means = pred[..., K:K + 2*K].view(B, SL, N, K, 2)
    best = logits.argmax(dim=-1, keepdim=True)       # [B,SL,N,1]
    idx = best.unsqueeze(-1).expand(B, SL, N, 1, 2)  # [B,SL,N,1,2]
    return torch.gather(means, 3, idx).squeeze(3)    # [B,SL,N,2]


def gmm_decode_mixture_mean(pred, n_components=5):
    """GMM 输出解码：混合均值 Σ π_k · μ_k，返回 [B, SL, N, 2] 的位移/坐标。"""
    B, SL, N, D = pred.shape
    K = n_components
    assert D == K * 5, f"GMM 输出维度应为 K*5={K*5}，实际 {D}"
    logits = pred[..., :K]
    means = pred[..., K:K + 2*K].view(B, SL, N, K, 2)
    probs = torch.softmax(logits, dim=-1)             # [B,SL,N,K]
    return (probs.unsqueeze(-1) * means).sum(3)       # [B,SL,N,2]
