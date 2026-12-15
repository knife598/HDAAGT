"""test.py —— 评估循环（重构版）

与改造前的区别：模型输出已是米坐标，指标按 target_valid 统计；
额外支持 return_loss=True，供训练时用验证集 loss 做早停。
"""
import torch

from utilz.utils import savelog
from utilz.losses import compute_loss
from utilz.decode import position_metrics, hist_slot_mask
from utilz.prep import prep_model_input


def test_model(model, loader, config, return_loss=False):
    """在 loader 上评估。

    返回 (ADE, FDE) 或 (ADE, FDE, loss)。
    ADE/FDE 按有效坐标数加权（跨 batch 累加分子分母），不是按 batch 平均。
    """
    if len(loader) == 0:
        raise ValueError('评估集为空（检查 Validation/Test 划分）')

    dev = config['device']
    model.eval()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    ade_sum, ade_cnt, fde_sum, fde_cnt = 0.0, 0, 0.0, 0
    loss_sum, loss_cnt = 0.0, 0
    fill_sum, n_met = 0.0, 0
    test_size = 0

    with torch.no_grad():
        start_event.record()
        for Scene, Target, Adj, input_valid, target_valid in loader:
            Scene = Scene.to(dev)
            Target = Target.to(dev)
            Adj = Adj.to(dev)
            input_valid = input_valid.to(dev)
            target_valid = target_valid.to(dev)

            # 运动分支用原始历史坐标，必须在 prep 之前取
            hist_xy = Scene[:, :, :, list(config['xy_indx'])].float()
            hist_valid = input_valid

            Scene, Scene_mask, Adj, target_xy, target_valid = prep_model_input(
                Scene, Adj, Target, input_valid, target_valid, config)
            outputs = model(Scene, Scene_mask, Adj,
                            baseline_inputs=(hist_xy, hist_valid))

            m = position_metrics(outputs['pred'], target_xy, target_valid,
                                 input_valid=hist_valid, n_nodes=config['Nnodes'])
            fill_sum += m['fill_ratio']
            n_met += 1
            test_size += Scene.size(0)

            # 与 position_metrics 完全同口径：复用同一个 hist_slot_mask，
            # 不再自己写 .any(dim=1)，避免两处口径漂移。
            hm = hist_slot_mask(hist_valid, config['Nnodes']).unsqueeze(1)  # [B,1,N]
            vmask = target_valid.to(torch.bool) & hm
            vf = vmask.to(torch.float32)
            err = torch.linalg.vector_norm(outputs['pred'] - target_xy, dim=-1)
            ade_sum += float((err * vf).sum())
            ade_cnt += int(vf.sum().item())
            lv = vf[:, -1]
            err_last = torch.linalg.vector_norm(outputs['pred'][:, -1] - target_xy[:, -1], dim=-1)
            fde_sum += float((err_last * lv).sum())
            fde_cnt += int(lv.sum().item())

            if return_loss:
                loss, _, _ = compute_loss(outputs['pred'], target_xy, target_valid, config,
                                          input_valid=hist_valid,
                                          n_nodes=config['Nnodes'])
                this = int(vf.sum().item()) * 2
                loss_sum += float(loss.detach()) * this
                loss_cnt += this

        end_event.record()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    ade = ade_sum / max(ade_cnt, 1)
    fde = fde_sum / fde_cnt if fde_cnt else float('nan')
    avg_loss = loss_sum / max(loss_cnt, 1)

    infer_ms = ((start_event.elapsed_time(end_event) / max(test_size, 1))
                if torch.cuda.is_available() else 0.0)
    log = ("ADE is : %.4f m（车口径，空槽不计）\n"
           "FDE is : %.4f m（车口径）\n"
           "fill_ratio: %.4f\n"
           "Inference time: %.3f ms"
           % (ade, fde, fill_sum / max(n_met, 1), infer_ms))
    savelog(log, config['ct'])

    if return_loss:
        return ade, fde, avg_loss
    return ade, fde


if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
