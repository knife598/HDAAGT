"""test.py —— 评估循环

模型输出已是米坐标，指标按「可预测槽位 + target_valid」统计；
return_loss=True 时额外返回验证 loss（训练早停用）。
"""
import torch

from utilz.utils import savelog
from utilz.metrics import compute_loss, hist_slot_mask
from utilz.metrics import position_metrics


def test_model(model, loader, config, return_loss=False):
    """在 loader 上评估。返回 (ADE, FDE) 或 (ADE, FDE, loss)。"""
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
        for batch in loader:
            Scene, Target, input_valid, target_valid = batch
            Scene = Scene.to(dev)
            Target = Target.to(dev)
            input_valid = input_valid.to(dev)
            target_valid = target_valid.to(dev)

            hist_xy = Scene[:, :, :, list(config['xy_indx'])].float()
            target_xy = Target[:, :, :, list(config['xy_indx'])].float()
            outputs = model(Scene.float(), baseline_inputs=(hist_xy, input_valid))

            m = position_metrics(outputs['pred'], target_xy, target_valid,
                                 input_valid=input_valid, n_nodes=config['Nnodes'])
            fill_sum += m['fill_ratio']
            n_met += 1
            test_size += Scene.size(0)

            # 与 position_metrics 完全同口径：复用同一个 hist_slot_mask
            hm = hist_slot_mask(input_valid, config['Nnodes']).unsqueeze(1)  # [B,1,N]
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
                                          input_valid=input_valid,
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
