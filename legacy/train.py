"""
train.py —— 训练循环（训练相关的代码都在这里）

    train_model(...)   完整的训练流程：前向 → 损失 → 反传 → 更新参数 → 早停
    evaluate(...)      在验证集上计算加权平均 loss / ADE（no_grad，不更新参数）

配套文件：
    test.py         最终测试  test_model(...)
    utilz/prep.py   两者共用的输入预处理  prep_model_input(...)

拆分理由：训练需要反传与优化器，评估只需 no_grad 前向，两者生命周期不同。
"""
import copy

import torch

from legacy.utilz.utils import savelog
from legacy.utilz.losses import compute_loss          # 损失统一出口（CE 或 CE+λ·L1）
from legacy.utilz.prep import prep_model_input        # 输入预处理（test.py 也用同一个）
from legacy.utilz.decode import agent_metrics, regression_metrics, regression_metrics_scaled, gmm_metrics  # 车口径 ADE/FDE（剔除空槽）


@torch.no_grad()
def evaluate(model, loader, config, criterion):
    """在给定 loader 上算加权平均 loss 与 ADE（px 原始口径）。返回 (avg_loss, avg_ade)。"""
    model.eval()
    sos = config['sos']
    eos = config['eos']
    total_loss = 0.0
    total_ade = 0.0
    count = 0
    for Scene, Target, Adj_Mat_Scene, GridToMeters, Valid in loader:
        Scene = Scene.to(config['device'])
        Target = Target.to(config['device'])
        Adj_Mat_Scene = Adj_Mat_Scene.to(config['device'])
        GridToMeters = GridToMeters.to(config['device'])
        Valid = Valid.to(config['device'])

        Scene, Scene_mask, Adj_Mat, Target = prep_model_input(Scene, Adj_Mat_Scene, Target, sos, eos, config)
        outputs = model(Scene, Scene_mask, Adj_Mat)
        loss, _ce, _l1 = compute_loss(outputs, Target, Valid, config, criterion)
        if config.get('output_mode') == 'gmm':
            _px = gmm_metrics(outputs[:, 1:-1], Target[:, 1:-1], Valid,
                              n_components=int(config.get('gmm_components', 5)))
        elif config.get('output_mode') == 'regression':
            _px = regression_metrics(outputs[:, 1:-1], Target[:, 1:-1], Valid)
        elif config.get('output_mode') == 'grid_delta':
            _px = regression_metrics_scaled(outputs[:, 1:-1], Target[:, 1:-1], Valid,
                                            GridToMeters[:, [0, 2]])
        else:
            _px = agent_metrics(outputs[:, 1:-1], Target[:, 1:-1],
                                mode=config.get('decode_mode'), skip_edge_frames=False)
        n = Scene.size(0)
        total_loss += float(loss) * n
        total_ade += float(_px['ade']) * n
        count += n
    if count == 0:
        return float('inf'), 0.0
    return total_loss / count, total_ade / count


def train_model(model, optimizer, criterion, scheduler, train_loader, val_loader, config):
    print("Training the model ...")
    patience_limit = config['patience_limit']
    sos = config['sos']
    eos = config['eos']

    train_loss, trainFDE, trainADE = [], [], []
    best_metric = float('inf')
    best_epoch = -1
    Best_Model = copy.deepcopy(model)
    patience = 0
    has_val = len(val_loader) > 0
    select = str(config.get('select_metric', 'loss')).strip().lower()

    for epoch in range(config['epochs']):
        model.train()
        epoch_losses, epoch_ADE, epoch_FDE = [], [], []
        epoch_ce, epoch_l1 = [], []

        for Scene, Target, Adj_Mat_Scene, GridToMeters, Valid in train_loader:
            Scene = Scene.to(config['device'])
            Target = Target.to(config['device'])
            Adj_Mat_Scene = Adj_Mat_Scene.to(config['device'])
            GridToMeters = GridToMeters.to(config['device'])
            Valid = Valid.to(config['device'])

            optimizer.zero_grad()
            Scene, Scene_mask, Adj_Mat, Target = prep_model_input(Scene, Adj_Mat_Scene, Target, sos, eos, config)
            outputs = model(Scene, Scene_mask, Adj_Mat)

            loss, _ce, _l1 = compute_loss(outputs, Target, Valid, config, criterion)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"NaN/Inf loss @ epoch {epoch+1}: "
                    f"Scene finite={bool(torch.isfinite(Scene).all())}, "
                    f"outputs finite={bool(torch.isfinite(outputs).all())}, "
                    f"outputs abs max={float(outputs.abs().max()) if torch.isfinite(outputs).all() else 'inf'}, "
                    f"Target finite={bool(torch.isfinite(Target).all())}, "
                    f"Valid finite={bool(torch.isfinite(Valid).all())}")
            if _ce is not None:
                epoch_ce.append(float(_ce))
                epoch_l1.append(float(_l1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['clip'])
            optimizer.step()

            with torch.no_grad():
                if config.get('output_mode') == 'gmm':
                    _px = gmm_metrics(outputs[:, 1:-1], Target[:, 1:-1], Valid,
                                      n_components=int(config.get('gmm_components', 5)))
                elif config.get('output_mode') == 'regression':
                    _px = regression_metrics(outputs[:, 1:-1], Target[:, 1:-1], Valid)
                elif config.get('output_mode') == 'grid_delta':
                    _px = regression_metrics_scaled(outputs[:, 1:-1], Target[:, 1:-1], Valid,
                                                    GridToMeters[:, [0, 2]])
                else:
                    _px = agent_metrics(outputs[:, 1:-1], Target[:, 1:-1],
                                        mode=config.get('decode_mode'), skip_edge_frames=False)
            epoch_losses.append(loss.item())
            epoch_ADE.append(_px['ade'])
            epoch_FDE.append(_px['fde'])

        trainADE.append(sum(epoch_ADE) / len(train_loader))
        trainFDE.append(sum(epoch_FDE) / len(train_loader))
        train_loss.append(sum(epoch_losses) / len(train_loader))
        scheduler.step()

        # 验证集评估：有验证集用 val loss 选模型/早停，否则退回 train loss
        if has_val:
            val_loss, val_ade = evaluate(model, val_loader, config, criterion)
            metric = val_ade if select == 'ade' else val_loss
        else:
            val_loss, val_ade = None, None
            metric = trainADE[-1] if select == 'ade' else train_loss[-1]

        log = (f"Epoch [{epoch+1}/{config['epochs']}], Loss: {train_loss[-1]:.2f}, "
               f"ADE: {trainADE[-1]:.3f}, FDE: {trainFDE[-1]:.2f}")
        if epoch_ce:
            log += f", CE: {sum(epoch_ce)/len(epoch_ce):.3f}, 期望偏差: {sum(epoch_l1)/len(epoch_l1):.1f}px"
        if has_val:
            unit = "m" if config.get('output_mode') in ('regression', 'gmm', 'grid_delta') else "px"
            log += f", val_loss: {val_loss:.3f}, val_ADE: {val_ade:.3f}{unit}"
        savelog(log, config['ct'])

        # 用 val loss 挑最佳模型（deepcopy），并据此早停
        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            Best_Model = copy.deepcopy(model)
            patience = 0
        else:
            patience += 1
        if patience > patience_limit:
            metric_name = ('val_ADE' if select == 'ade' else 'val_loss') if has_val \
                else ('train_ADE' if select == 'ade' else 'train_loss')
            savelog(f"early stopping, {metric_name} 连续 {patience} 轮未改善", config['ct'])
            break

    metric_name = ('val_ADE' if select == 'ade' else 'val_loss') if has_val \
        else ('train_ADE' if select == 'ade' else 'train_loss')
    savelog(f"Best epoch: {best_epoch+1}, best {metric_name}: {best_metric:.4f}",
            config['ct'])
    return Best_Model, train_loss, trainADE, trainFDE


if __name__ == "__main__":
    print("Yohoooo, Ran a Wrong Script!")
