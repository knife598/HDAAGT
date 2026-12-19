# -*- coding: utf-8 -*-
"""utilz/metrics.py —— ADE/FDE 指标 + 回归损失（共用同一套有效掩码）

合并了原来的 utilz/decode.py（指标）与 utilz/losses.py（损失）：
两者都在回答同一个问题「哪些槽位/帧该计入」，掩码口径只能有一份。
  可预测槽位（hist_slot_mask）：历史有效帧 >= SL/2，且每样本取历史最长的 n_nodes 个
                                （与同学 dev-wwy 的 select_history_agents 同口径）
  目标有效（target_valid）    ：该帧该槽位 xy 不同时为 0
"""
import torch


def hist_slot_mask(input_valid, n_nodes=None):
    """[B, SL, N] bool → [B, N] bool：哪些槽位算「可预测」。

    ① 历史有效帧数 >= SL // 2
    ② 每样本只保留历史帧数最多的 n_nodes 个（n_nodes=None/0 时跳过）
    """
    if input_valid is None:
        return None
    iv = input_valid.to(torch.bool)
    counts = iv.sum(dim=1)                                  # [B,N]
    need = max(1, iv.size(1) // 2)
    keep = counts >= need
    if n_nodes is not None and int(n_nodes) > 0:
        order = torch.argsort(counts, dim=1, descending=True, stable=True)
        rank = torch.zeros_like(order)
        rank.scatter_(1, order, torch.arange(order.size(1), device=order.device)
                      .view(1, -1).expand_as(order))
        keep = keep & (rank < int(n_nodes))
    return keep


def trajectory_sums(pred_xy, target_xy, valid):
    """返回 (ade_sum, ade_count, fde_sum, fde_count) 张量，便于跨 batch 累加。"""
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


def compute_loss(pred_xy, target_xy, target_valid, config, input_valid=None,
                 n_nodes=None):
    """ADE + w_fde * FDE 损失（只统计可预测槽位的有效目标），返回 (loss, ade, fde)。

    pred_xy/target_xy : [B,T,N,2] 米；target_valid : [B,T,N] bool
    input_valid 可选：给了就只统计 hist_slot_mask 的槽位（口径与指标一致）
    n_nodes 不给时取 config['Nnodes']；传 0 表示不做数量截断。
    """
    if n_nodes is None:
        n_nodes = config.get('Nnodes')
    valid = target_valid.to(device=pred_xy.device, dtype=torch.bool)
    hm = hist_slot_mask(input_valid, n_nodes)
    if hm is not None:
        valid = valid & hm.to(valid.device).unsqueeze(1)
    if not bool(valid.any()):
        # 整批没有有效目标：给一个挂在计算图上、值为 0 的损失，避免 backward 报错
        return pred_xy.sum() * 0.0, 0.0, 0.0

    ade_sum, ade_cnt, fde_sum, fde_cnt = trajectory_sums(pred_xy, target_xy, valid)
    ade = ade_sum / ade_cnt.clamp(min=1.0)
    w = float(config.get('fde_loss_weight', 0.5))
    if float(fde_cnt) > 0:
        fde = fde_sum / fde_cnt
        loss = ade + w * fde
        fde_val = float(fde.detach())
    else:
        # 最后一帧全空：该 batch 不提供 FDE 信号（仍用 ade 保持计算图连通）
        loss = ade
        fde_val = float('nan')
    return loss, float(ade.detach()), fde_val


def position_metrics(pred_xy, target_xy, target_valid=None, input_valid=None,
                     n_nodes=None):
    """返回 dict：ade_m / fde_m / fill_ratio（米；与 compute_loss 同一套掩码）。"""
    if pred_xy.shape != target_xy.shape or pred_xy.size(-1) != 2:
        raise ValueError('pred 与 target 必须是同形状的 [...,2]，实际 %s vs %s'
                         % (tuple(pred_xy.shape), tuple(target_xy.shape)))
    if target_valid is None:
        target_valid = (target_xy[..., 0] != 0) | (target_xy[..., 1] != 0)
    tv = target_valid.to(pred_xy.device, dtype=torch.bool)
    hm = hist_slot_mask(input_valid, n_nodes)
    if hm is not None:
        tv = tv & hm.to(pred_xy.device).unsqueeze(1)
    v = tv.to(pred_xy.dtype)
    err = torch.linalg.vector_norm(pred_xy - target_xy, dim=-1)
    ade = (err * v).sum() / v.sum().clamp(min=1.0)
    last_v = v[:, -1]
    fde = (err[:, -1] * last_v).sum() / last_v.sum().clamp(min=1.0)
    return dict(ade_m=float(ade), fde_m=float(fde), fill_ratio=float(v.mean()))


def describe(config):
    """一行损失摘要，写进日志。"""
    return ('masked displacement loss: ADE + %g * FDE（米），仅统计可预测槽位的 target_valid'
            % float(config.get('fde_loss_weight', 0.5)))
