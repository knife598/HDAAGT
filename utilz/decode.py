"""utilz/decode.py —— 回归路径的指标（重构版）

模型输出已经是米坐标 [B,T,N,2]，不再有"类 logits → 解码"这一步，
所以这里只剩「按 target_valid 统计 ADE/FDE」。

关于 input_valid：无历史槽位必须排除
------------------------------------
槽位只按 ID 排序分配，不同样本里同一个槽位号属于不同的车。于是完全可能出现
"历史 30 帧全空、未来 19 帧有车"的槽位：它的 anchor 只能取 (0,0)、速度只能取 0，
基线恒定输出 (0,0)，误差可达几十米（实测单槽位 ADE = 54.96 m）。
这类槽位对模型是不可预测的，计入指标只会污染全局 ADE。
传 input_valid 后，只统计"历史至少有一帧观测"的槽位。
"""
import torch


def hist_slot_mask(input_valid, n_nodes=None):
    """[B,SL,N] bool → [B,N] bool：哪些槽位算"可预测"。

    与同学 utilz/features.py::select_history_agents 的口径对齐（stride=1 时）：

      ① eligible = 历史有效帧数 >= SL // 2
         —— 他那句 `counts >= max(1, sampled_valid.size(0) // 2)`，
            SL=30 时门槛是 15 帧。历史不足一半的槽位连速度都估不出来。
      ② 每个样本只保留历史上有效帧最多的 n_nodes 个
         —— 他那句 `candidates[order[:max_nodes]]`，按 counts 降序取前 Nnodes。

    两道过滤缺一不可：只做①会让不同样本的可评估槽位数不一致，
    只做②会把"历史仅 1 帧"的槽位也留下。
    """
    if input_valid is None:
        return None
    iv = input_valid.to(torch.bool)
    counts = iv.sum(dim=1)                                  # [B,N]
    need = max(1, iv.size(1) // 2)                          # 30//2 = 15
    keep = counts >= need                                   # [B,N]  条件①
    if n_nodes is not None and int(n_nodes) > 0:
        order = torch.argsort(counts, dim=1, descending=True, stable=True)
        rank = torch.zeros_like(order)
        rank.scatter_(1, order, torch.arange(order.size(1), device=order.device)
                      .view(1, -1).expand_as(order))
        keep = keep & (rank < int(n_nodes))                 # [B,N]  条件②
    return keep


def position_metrics(pred_xy, target_xy, target_valid=None, input_valid=None,
                     n_nodes=None):
    """返回 dict：ade_m / fde_m / ade_raw / fde_raw / fill_ratio，单位米。

    pred_xy     : [B, T, N, 2] 米
    target_xy   : [B, T, N, 2] 米
    target_valid: [B, T, N] bool（None 时按 xy 是否为 0 现算）
    input_valid : [B, SL, N] bool（可选）。给了就只统计"可预测槽位"，
                  口径见 hist_slot_mask（历史 >= SL//2 帧，且取历史最长的 n_nodes 个）。
    n_nodes     : 槽位上限，None 表示不做条件②（只按历史帧数过滤）。
    """
    if pred_xy.shape != target_xy.shape or pred_xy.size(-1) != 2:
        raise ValueError('pred 与 target 必须是同形状的 [...,2]，实际 %s vs %s'
                         % (tuple(pred_xy.shape), tuple(target_xy.shape)))
    if target_valid is None:
        target_valid = (target_xy[..., 0] != 0) | (target_xy[..., 1] != 0)
    tv = target_valid.to(pred_xy.device, dtype=torch.bool)                # [B,T,N]
    hm = hist_slot_mask(input_valid, n_nodes)
    if hm is not None:
        tv = tv & hm.to(pred_xy.device).unsqueeze(1)                      # [B,T,N]
    v = tv.to(pred_xy.dtype)
    err = torch.linalg.vector_norm(pred_xy - target_xy, dim=-1)           # [B,T,N]
    ade = (err * v).sum() / v.sum().clamp(min=1.0)
    last_v = v[:, -1]
    fde_num = (err[:, -1] * last_v).sum()
    fde_den = last_v.sum().clamp(min=1.0)
    fde = fde_num / fde_den
    err_v = err * v
    return dict(ade_m=float(ade), fde_m=float(fde),
                ade_raw=float(err_v.mean()), fde_raw=float(err_v[:, -1].mean()),
                fill_ratio=float(v.mean()))


def evaluate_batch(outputs, target_xy, target_valid=None, input_valid=None,
                   n_nodes=None):
    """统一评测入口：{'pred': ...} → (ADE, FDE, dict)，单位米。"""
    m = position_metrics(outputs['pred'], target_xy, target_valid, input_valid,
                         n_nodes)
    return m['ade_m'], m['fde_m'], m
