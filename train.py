"""train.py —— 训练循环（重构版）

与改造前的关键区别
------------------
1) 数据里带两套掩码：input_valid（历史占用）与 target_valid（未来占用）。
2) prep_model_input 不再补 SOS/EOS，输入输出逐帧对齐。
3) 损失 = ADE + w_fde * FDE（utilz/losses.py），只统计 target_valid。
4) 跨 batch 按 coord_count（有效坐标数）加权，而不是按 batch 数平均。
5) 早停看**验证集 loss**，不是训练集（旧版验证集为空、用训练 loss 早停，是错的）。
"""
import copy

import torch

from utilz.utils import savelog
from utilz.losses import compute_loss
from utilz.decode import hist_slot_mask
from utilz.prep import prep_model_input
from test import test_model


def train_model(model, optimizer, criterion, scheduler, train_loader, val_loader, config):
    print("Training the model ...")
    patience_limit = int(config['patience_limit'])
    dev = config['device']

    train_loss_hist, train_ade_hist, train_fde_hist = [], [], []
    best_val_loss, best_state, best_epoch = float('inf'), None, 0
    best_val_ade = float('nan')
    patience = 0
    _n_skip = 0
    _n_sanitize = 0

    for epoch in range(int(config['epochs'])):
        model.train()
        loss_sum, coord_count = 0.0, 0
        ade_sum, ade_cnt, fde_sum, fde_cnt = 0.0, 0, 0.0, 0

        for Scene, Target, Adj, input_valid, target_valid in train_loader:
            Scene = Scene.to(dev)
            Target = Target.to(dev)
            Adj = Adj.to(dev)
            input_valid = input_valid.to(dev)
            target_valid = target_valid.to(dev)

            # 运动分支要的是**原始历史坐标**，必须在 prep 之前取出（prep 会改 Scene 的引用）
            hist_xy = Scene[:, :, :, list(config['xy_indx'])].float()
            hist_valid = input_valid

            # 无 SOS/EOS，输入输出同长度
            Scene, Scene_mask, Adj, target_xy, target_valid = prep_model_input(
                Scene, Adj, Target, input_valid, target_valid, config)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(Scene, Scene_mask, Adj,
                            baseline_inputs=(hist_xy, hist_valid))
            loss, _ade, _fde = compute_loss(outputs['pred'], target_xy, target_valid, config,
                                            input_valid=hist_valid,
                                            n_nodes=config['Nnodes'])

            if not torch.isfinite(loss):
                savelog("[nan] 第 %d 轮 loss 非有限，跳过该 batch" % (epoch + 1), config['ct'])
                optimizer.zero_grad()
                continue

            loss.backward()

            # 梯度消毒：把 nan/inf 置 0；全部坏才跳步
            params = list(model.parameters())
            n_bad = 0
            for p in params:
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    n_bad += 1
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            if n_bad >= len(params):
                _n_skip += 1
                optimizer.zero_grad()
                continue
            if n_bad:
                _n_sanitize += 1

            torch.nn.utils.clip_grad_norm_(params, float(config['clip']))
            optimizer.step()

            # 按有效坐标数（×2 轴）加权
            this_count = int(target_valid.sum().item()) * 2
            if this_count == 0:
                continue
            loss_sum += float(loss.detach()) * this_count
            coord_count += this_count
            with torch.no_grad():
                # 与 compute_loss / test.py 完全同口径：排除"不可预测槽位"
                # （历史有效帧 < SL/2，或历史长度排在前 Nnodes 之外）。
                # 之前这里只乘 target_valid，把"历史全空、未来有车"的幽灵槽位
                # 也算进去了 —— 这类槽位预测恒为原点、误差可达 55 m，
                # 导致日志里 train ADE 3.28 而 val ADE 0.58 的假象（差 5.7 倍）。
                # 注意：这只影响日志统计，loss/梯度走的是 compute_loss，一直是干净的。
                hm = hist_slot_mask(hist_valid, config['Nnodes']).unsqueeze(1)  # [B,1,N]
                vf = (target_valid.to(torch.bool) & hm).to(torch.float32)       # [B,T,N]
                err = torch.linalg.vector_norm(outputs['pred'] - target_xy, dim=-1)
                ade_sum += float((err * vf).sum())
                ade_cnt += int(vf.sum().item())
                lv = vf[:, -1]
                err_last = torch.linalg.vector_norm(outputs['pred'][:, -1] - target_xy[:, -1], dim=-1)
                fde_sum += float((err_last * lv).sum())
                fde_cnt += int(lv.sum().item())

        if coord_count == 0:
            raise ValueError('训练集没有有效的未来坐标，检查 target_valid')

        train_loss_hist.append(loss_sum / coord_count)
        train_ade_hist.append(ade_sum / max(ade_cnt, 1))
        train_fde_hist.append(fde_sum / fde_cnt if fde_cnt else float('nan'))

        if scheduler is not None:
            scheduler.step()

        # ---- 验证 ----
        val_ade, val_fde, val_loss = test_model(model, val_loader, config, return_loss=True)

        msg = ("Epoch [%d/%d], train loss %.4f, train ADE %.3f m, train FDE %.3f m | "
               "val loss %.4f, val ADE %.3f m, val FDE %.3f m"
               % (epoch + 1, int(config['epochs']), train_loss_hist[-1], train_ade_hist[-1],
                  train_fde_hist[-1], val_loss, val_ade, val_fde))
        if _n_skip:
            msg += ', 跳步 %d' % _n_skip
        if _n_sanitize:
            msg += ', 梯度消毒 %d' % _n_sanitize
        savelog(msg, config['ct'])

        # ---- 早停：看验证集 ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_ade = val_ade
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            patience = 0
            savelog('[save] 新的最佳验证 loss %.4f（第 %d 轮，val ADE %.4f）'
                    % (best_val_loss, best_epoch, val_ade), config['ct'])
        else:
            patience += 1
            if patience >= patience_limit:
                savelog('Early stopping：验证 loss 连续 %d 轮未改善' % patience, config['ct'])
                break

    if best_state is None:
        raise RuntimeError('训练没有产生任何验证检查点')
    model.load_state_dict(best_state)
    return {'best_state': best_state, 'train_loss': train_loss_hist,
            'train_ade': train_ade_hist, 'train_fde': train_fde_hist,
            'best_val_loss': best_val_loss, 'best_val_ade': best_val_ade,
            'best_epoch': best_epoch}


if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
