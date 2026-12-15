"""utilz/losses.py —— 回归损失（重构版）

设计参考 HDAAGT-structure-new/utilz/losses.py：

    L = ADE + w_fde * FDE          （w_fde = config['fde_loss_weight']，默认 0.5）

其中
    ADE = mean_{valid} ||pred - target||_2         全部未来帧
    FDE = mean_{valid_T} ||pred_T - target_T||_2   最后一帧

为什么用这个而不是 SoftL1 / CE
------------------------------
· 它是**直接优化评测指标**，训练目标和考试标准完全一致，不存在"训练优化的量
  和最终度量的量不是一回事"的错位。
· 距离用 L2：||·||_2 的梯度是单位向量，量级恒为 1，天然有界。
· 只对 target_valid 为真的位置统计，空槽不进分子也不进分母；
  按 count 加权（而非按 batch 平均），避免不同 batch 有效样本数差异造成偏差。

可选回退：config['regression_loss'] = 'smooth_l1' 时改用逐点 SmoothL1。
"""
import torch


def _valid_mask(target_xy, target_valid):
    """优先用显式传入的 target_valid；没给就按 xy 是否为 0 现算。"""
    if target_valid is not None:
        return target_valid.to(device=target_xy.device, dtype=torch.bool)
    return (target_xy[..., 0] != 0) | (target_xy[..., 1] != 0)


def _apply_hist_mask(valid, input_valid, n_nodes=None, min_hist_ratio=0.5):
    """再乘一个"该槽位是否可预测"的掩码。

    槽位号按 ID 排序分配、跨样本不固定，因此会出现"历史 30 帧全空、未来却有车"
    的槽位。这种槽位模型没有任何依据（anchor 只能取 (0,0)、速度只能取 0），
    预测恒为原点，实测单槽位基线 ADE 可达 54.96 m。

    判定口径与同学 utilz/features.py::select_history_agents 对齐：
      ① 历史有效帧数 >= SL * min_hist_ratio   （他写 SL//2，即 0.5）
      ② 每个样本只保留历史上有效帧最多的 n_nodes 个（n_nodes=None 时跳过）
    """
    if input_valid is None:
        return valid
    iv = input_valid.to(device=valid.device, dtype=torch.bool)
    counts = iv.sum(dim=1)                                          # [B,N]
    need = max(1, int(iv.size(1) * float(min_hist_ratio)))
    keep = counts >= need                                           # [B,N]
    if n_nodes is not None and int(n_nodes) > 0:
        order = torch.argsort(counts, dim=1, descending=True, stable=True)
        rank = torch.zeros_like(order)
        rank.scatter_(1, order, torch.arange(order.size(1), device=order.device)
                      .view(1, -1).expand_as(order))
        keep = keep & (rank < int(n_nodes))
    return valid & keep.unsqueeze(1)                                # [B,T,N]


def trajectory_sums(pred_xy, target_xy, valid):
    """返回 (ade_sum, ade_count, fde_sum, fde_count)，均为张量，便于跨 batch 累加。

    pred_xy / target_xy : [B, T, N, 2]
    valid               : [B, T, N] bool
    """
    if pred_xy.shape != target_xy.shape or pred_xy.size(-1) != 2:
        raise ValueError('pred 与 target 必须是同形状的 [...,2]，实际 %s vs %s'
                         % (tuple(pred_xy.shape), tuple(target_xy.shape)))
    dist = torch.linalg.vector_norm(pred_xy - target_xy, dim=-1)      # [B,T,N]
    vf = valid.to(dist.dtype)
    ade_sum = (dist * vf).sum()
    ade_count = vf.sum()
    last_v = valid[:, -1].to(dist.dtype)
    fde_sum = (dist[:, -1] * last_v).sum()
    fde_count = last_v.sum()
    return ade_sum, ade_count, fde_sum, fde_count


def compute_loss(pred_xy, target_xy, target_valid, config, criterion=None,
                 input_valid=None, n_nodes=None):
    """返回 (loss, ade, fde)，单位米。loss 是标量张量，ade/fde 是 float。

    input_valid 可选：给了就只统计"可预测槽位"（历史 >= SL/2 帧，
    且取历史最长的 n_nodes 个），口径与同学的 select_history_agents 一致。
    n_nodes 不给时取 config['Nnodes']，传 0 表示不做数量截断。
    """
    if n_nodes is None:
        n_nodes = config.get('Nnodes')
    valid = _valid_mask(target_xy, target_valid)
    valid = _apply_hist_mask(valid, input_valid, n_nodes)
    if not bool(valid.any()):
        # 整批没有有效目标：给一个挂在计算图上、值为 0 的损失，避免 backward 报错
        return pred_xy.sum() * 0.0, 0.0, 0.0

    mode = str(config.get('regression_loss', 'ade_fde')).strip().lower()

    if mode == 'smooth_l1':
        beta = float(config.get('smooth_l1_beta_m', 1.0))
        if beta <= 0:
            raise ValueError("smooth_l1_beta_m 必须 > 0，当前 %r" % (beta,))
        diff = pred_xy - target_xy
        absd = diff.abs()
        per = torch.where(absd < beta, 0.5 * diff.pow(2) / beta, absd - 0.5 * beta)
        w = valid.to(per.dtype)
        loss = (per.sum(-1) * w).sum() / w.sum().clamp(min=1.0)
        with torch.no_grad():
            ade_sum, ade_cnt, fde_sum, fde_cnt = trajectory_sums(pred_xy, target_xy, valid)
            ade = float(ade_sum / ade_cnt.clamp(min=1))
            fde = float(fde_sum / fde_cnt.clamp(min=1)) if float(fde_cnt) > 0 else float('nan')
        return loss, ade, fde

    # 默认：ADE + w * FDE —— 直接对齐评测指标
    ade_sum, ade_cnt, fde_sum, fde_cnt = trajectory_sums(pred_xy, target_xy, valid)
    ade = ade_sum / ade_cnt.clamp(min=1.0)
    # 【修复】FDE 分母不能 clamp(min=1) 静默过零。
    # 若整批的最后一帧恰好全空（fde_cnt=0），fde_sum 也是 0，clamp 会给出 0/1=0，
    # 于是 loss 里 FDE 项凭空消失、网络在末帧上失去约束 —— 是"静默降级"。
    # 正确做法：fde_cnt==0 时该 batch 不提供 FDE 信号，用 ade_sum*0 保持计算图连通。
    w = float(config.get('fde_loss_weight', 0.5))
    if float(fde_cnt) > 0:
        fde = fde_sum / fde_cnt
        loss = ade + w * fde
        fde_val = float(fde.detach())
    else:
        loss = ade
        fde_val = float('nan')
    return loss, float(ade.detach()), fde_val


def describe(config):
    """一行摘要，写进日志。"""
    mode = str(config.get('regression_loss', 'ade_fde')).strip().lower()
    if mode == 'smooth_l1':
        return 'masked SmoothL1 regression (beta=%g m)，仅统计 target_valid' % float(
            config.get('smooth_l1_beta_m', 1.0))
    return ('masked displacement loss: ADE + %g * FDE（米），仅统计 target_valid'
            % float(config.get('fde_loss_weight', 0.5)))
