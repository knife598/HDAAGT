"""Training loop for masked, continuous-coordinate trajectory regression."""
import copy
import math

import torch
from utilz.startup import startup_loss, startup_targets

from test import evaluate_loader
from utilz.decode import trajectory_metric_sums
from utilz.multimodal import point_prediction
from utilz.losses import aggregate_loss, compute_loss
from utilz.prep import prep_model_input
from utilz.utils import savelog


def log_saved_training_history(path, checkpoint, log_id):
    history = checkpoint.get('history') or {}
    metrics = (
        ('train_loss', 'train loss', ''),
        ('train_ade', 'train ADE', ' m'),
        ('train_fde', 'train FDE', ' m'),
        ('val_loss', 'val loss', ''),
        ('val_ade', 'val ADE', ' m'),
        ('val_fde', 'val FDE', ' m'),
        ('train_startup_loss', 'train startup CE', ''),
        ('val_startup_loss', 'val startup CE', ''),
    )
    values_by_metric = [(label, unit, history.get(key, ())) for key, label, unit in metrics]
    epoch_count = max(len(values) for _, _, values in values_by_metric)
    if epoch_count == 0:
        savelog(f'No per-epoch training history stored in {path}', log_id)
        return
    best_epoch = history.get('best_epoch')
    title = f'Saved training history for {path} ({epoch_count} completed epochs)'
    if best_epoch is not None:
        title += f', selected epoch {best_epoch}'
    lines = [title]
    for index in range(epoch_count):
        fields = [f'{label} {values[index]:.4f}{unit}'
                  for label, unit, values in values_by_metric
                  if index < len(values) and math.isfinite(values[index])]
        if index + 1 == best_epoch:
            fields.append('selected checkpoint')
        lines.append(f'Epoch [{index + 1}/{epoch_count}]  ' + ' | '.join(fields))
    savelog('\n'.join(lines), log_id)


def train_model(model, optimizer, criterion, scheduler,
                train_loader, val_loader, config):
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise ValueError('training and validation splits must both contain samples')

    train_loss, train_ade, train_fde = [], [], []
    train_startup_loss = []
    val_loss, val_ade, val_fde = [], [], []
    val_startup_loss = []
    best_val_loss = float('inf')
    best_score = float('inf')
    select_metric = config.get('select_metric', 'loss')
    best_state = None
    patience = 0
    patience_limit = int(config['patience_limit'])

    for epoch in range(int(config['epochs'])):
        model.train()
        loss_sum = 0.0
        coord_count = 0
        ade_sum = 0.0
        ade_count = 0
        fde_sum = 0.0
        fde_count = 0
        startup_loss_sum = 0.0
        startup_count = 0

        for Scene, Target, Adj, input_valid, target_valid in train_loader:
            Scene = Scene.to(config['device'])
            Target = Target.to(config['device'])
            Adj = Adj.to(config['device'])
            input_valid = input_valid.to(config['device'])
            target_valid = target_valid.to(config['device'])
            Scene, Scene_mask, Adj, target_xy, target_valid = prep_model_input(
                Scene, Adj, Target, input_valid, target_valid, config)

            optimizer.zero_grad(set_to_none=True)
            if config.get('startup_prediction'):
                predictions, startup_logits = model(
                    Scene, Scene_mask, Adj, input_valid, return_startup=True)
                startup_label, startup_valid = startup_targets(
                    Scene, target_xy, input_valid, target_valid, config)
                activation_loss = startup_loss(
                    startup_logits, startup_label, startup_valid,
                    float(config['startup_no_event_weight']))
                loss = (compute_loss(predictions, target_xy, target_valid, config, criterion)
                        + float(config['startup_loss_weight']) * activation_loss)
                startup_count += int(startup_valid.sum().item())
                startup_loss_sum += float(activation_loss.detach()) * int(startup_valid.sum().item())
            else:
                predictions = model(Scene, Scene_mask, Adj, input_valid)
                loss = compute_loss(predictions, target_xy, target_valid, config, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config['clip']), error_if_nonfinite=True)
            optimizer.step()

            this_count = int(target_valid.sum().item()) * 2
            loss_sum += float(loss.detach()) * this_count
            coord_count += this_count
            with torch.no_grad():
                sums = trajectory_metric_sums(
                    point_prediction(predictions, config.get('decode_mode', 'top1')),
                    target_xy, target_valid)
            ade_sum += float(sums[0])
            ade_count += int(sums[1])
            fde_sum += float(sums[2])
            fde_count += int(sums[3])

        if coord_count == 0:
            raise ValueError('training split has no valid future coordinates')
        train_ade.append(ade_sum / max(ade_count, 1))
        train_fde.append(fde_sum / fde_count if fde_count else float('nan'))
        train_startup_loss.append(
            startup_loss_sum / startup_count if startup_count else float('nan'))
        train_loss.append(aggregate_loss(criterion, loss_sum / coord_count,
                                         train_ade[-1], train_fde[-1], fde_count))

        validation = evaluate_loader(model, val_loader, config, criterion=criterion)
        val_loss.append(validation['loss'])
        val_ade.append(validation['ade'])
        val_fde.append(validation['fde'])
        val_startup_loss.append(validation.get('startup_loss', float('nan')))
        if scheduler is not None:
            scheduler.step()

        message = (
            'Epoch [%d/%d], train loss %.4f, train ADE %.3f m, train FDE %.3f m, '
            'val loss %.4f, val ADE %.3f m, val FDE %.3f m'
            % (epoch + 1, int(config['epochs']), train_loss[-1], train_ade[-1],
               train_fde[-1], val_loss[-1], val_ade[-1], val_fde[-1]))
        if config.get('startup_prediction'):
            message += ', train startup CE %.4f, val startup CE %.4f' % (
                train_startup_loss[-1], val_startup_loss[-1])
        savelog(message, config['ct'])

        score = validation[select_metric]
        if math.isfinite(score) and score < best_score:
            best_score = score
            best_val_loss = val_loss[-1]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience = 0
        else:
            patience += 1
            if patience >= patience_limit:
                savelog('Early stopping after %d validation checks' % patience,
                        config['ct'])
                break

    if best_state is None:
        raise RuntimeError('training did not produce a validation checkpoint')
    model.load_state_dict(best_state)
    return {
        'train_loss': train_loss,
        'train_ade': train_ade,
        'train_fde': train_fde,
        'val_loss': val_loss,
        'val_ade': val_ade,
        'val_fde': val_fde,
        'best_epoch': best_epoch + 1,
        'best_val_loss': best_val_loss,
        'best_val_ade': val_ade[best_epoch],
        'best_val_fde': val_fde[best_epoch],
        'select_metric': select_metric,
        'best_score': best_score,
        'train_startup_loss': train_startup_loss,
        'val_startup_loss': val_startup_loss,
    }
