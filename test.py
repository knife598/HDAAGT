"""Evaluation for continuous coordinate outputs measured in meters."""
import math
import time
from collections import Counter

import torch

from utilz.losses import aggregate_loss, compute_loss
from utilz.decode import prediction_metric_sums
from utilz.multimodal import point_prediction
from utilz.features import build_features, distance_adjacency
from utilz.interactions import direct_front_indices
from utilz.prep import prep_model_input
from utilz.startup import startup_loss, startup_metrics, startup_targets, sustained_start_step
from utilz.utils import savelog


def noisy_history(scene, valid, config, noise_std_m, noise_generator):
    """Perturb observed history coordinates before rebuilding derived inputs."""
    raw = scene[..., :config['NFeatures']].clone()
    xy = raw[..., :2]
    noise = torch.randn(xy.shape, dtype=xy.dtype, device='cpu', generator=noise_generator)
    xy.add_(noise.to(xy.device) * noise_std_m * valid[..., None])
    features = torch.stack([build_features(history, config, observed)
                            for history, observed in zip(raw, valid)])
    return features, distance_adjacency(features, valid, config)


def evaluate_loader(model, loader, config, criterion=None, *, noise_std_m=None):
    if len(loader) == 0:
        raise ValueError('evaluation split contains no samples')
    if noise_std_m is not None:
        if not math.isfinite(noise_std_m) or noise_std_m <= 0:
            raise ValueError('history noise standard deviation must be finite and positive')
        if config['dwn_smple'] != 1:
            raise ValueError('history noise requires every original history frame to be available')
        noise_generator = torch.Generator(device='cpu').manual_seed(int(config['seed']))
    model.eval()
    loss_sum = 0.0
    coord_count = 0
    ade_sum = 0.0
    ade_count = 0
    fde_sum = 0.0
    fde_count = 0
    last_predictions = None
    startup_loss_sum = 0.0
    startup_count = 0
    startup_logits_all = []
    startup_labels_all = []
    startup_valid_all = []
    startup_leader_all = []
    trajectory_start_counts = Counter()
    extra_totals = {}

    with torch.no_grad():
        for batch in loader:
            Scene, Target, Adj, input_valid, target_valid = batch[:5]
            clock_inputs = ('green_phase_age_steps', 'red_release_offset_frames')
            context = {name: value.to(config['device']) for name, value in zip(clock_inputs, batch[5:])}
            Scene = Scene.to(config['device'])
            Target = Target.to(config['device'])
            Adj = Adj.to(config['device'])
            input_valid = input_valid.to(config['device'])
            target_valid = target_valid.to(config['device'])
            Scene, Scene_mask, Adj, target_xy, target_valid = prep_model_input(
                Scene, Adj, Target, input_valid, target_valid, config)
            observed_scene = Scene
            if noise_std_m is not None:
                observed_scene, Adj = noisy_history(Scene, input_valid, config, noise_std_m, noise_generator)
            if config.get('startup_prediction'):
                predictions, startup_logits = model(
                    observed_scene, Scene_mask, Adj, input_valid, return_startup=True, **context)
                startup_labels, startup_valid = startup_targets(
                    Scene, target_xy, input_valid, target_valid, config)
                activation_loss = startup_loss(
                    startup_logits, startup_labels, startup_valid,
                    float(config['startup_no_event_weight']))
                startup_count += int(startup_valid.sum().item())
                startup_loss_sum += float(activation_loss) * int(startup_valid.sum().item())
                startup_logits_all.append(startup_logits.detach().cpu())
                startup_labels_all.append(startup_labels.detach().cpu())
                startup_valid_all.append(startup_valid.detach().cpu())
                first_car = Scene[:, -1, :, int(config['first_car_index'])] == 1
                startup_leader_all.append(first_car.detach().cpu())
                if 'queue_baseline_checkpoint' in config:
                    last = Scene[:, -1]
                    threshold = float(config['startup_move_speed_mps']) * config['dwn_smple'] / config['frame_rate_hz']
                    steps = sustained_start_step(
                        observed_scene[:, -1, :, :2],
                        point_prediction(predictions, config.get('decode_mode', 'top1')),
                        torch.ones_like(target_valid), threshold)
                    horizon = predictions.size(1)
                    first_valid = startup_valid & first_car
                    first_start = first_valid & (startup_labels < horizon)
                    front = direct_front_indices(last, input_valid[:, -1], config)
                    front_slot = front.clamp_min(0)
                    pair = startup_valid & ~first_car & (front >= 0) & startup_valid.gather(1, front_slot)
                    early = pair & (steps < horizon) & (steps <= steps.gather(1, front_slot))
                    trajectory_start_counts.update(
                        first_true=int(first_start.sum()), first_predicted=int((first_valid & (steps < horizon)).sum()),
                        first_detected=int((first_start & (steps < horizon)).sum()),
                        first_false_positives=int((first_valid & ~first_start & (steps < horizon)).sum()),
                        pairs=int(pair.sum()), premature_followers=int(early.sum()))
            else:
                predictions = model(observed_scene, Scene_mask, Adj, input_valid)
            last_predictions = predictions

            this_count = int(target_valid.sum().item()) * 2
            if criterion is not None:
                loss = compute_loss(predictions, target_xy, target_valid, config, criterion)
                loss_sum += float(loss) * this_count
                coord_count += this_count

            all_sums = prediction_metric_sums(predictions, target_xy, target_valid)
            for name, values in all_sums.items():
                totals = extra_totals.setdefault(name, [0.0, 0, 0.0, 0])
                for index, value in enumerate(values):
                    totals[index] += float(value) if index % 2 == 0 else int(value)
            primary = config.get('decode_mode', 'top1') if predictions.size(-1) != 2 else 'top1'
            sums = all_sums[primary]
            ade_sum += float(sums[0])
            ade_count += int(sums[1])
            fde_sum += float(sums[2])
            fde_count += int(sums[3])

    if ade_count == 0:
        raise ValueError('evaluation split has no valid future coordinates')
    ade = ade_sum / ade_count
    fde = fde_sum / fde_count if fde_count else float('nan')
    result = {
        'loss': aggregate_loss(criterion, loss_sum / max(coord_count, 1), ade, fde, fde_count),
        'ade': ade,
        'fde': fde,
        'predictions': last_predictions,
    }
    for name, (total_ade, count_ade, total_fde, count_fde) in extra_totals.items():
        result[name + '_ade'] = total_ade / max(count_ade, 1)
        result[name + '_fde'] = total_fde / count_fde if count_fde else float('nan')
    if config.get('startup_prediction'):
        logits = torch.cat(startup_logits_all)
        logits[..., -1] += float(config.get('startup_no_event_logit_bias', 0.0))
        labels = torch.cat(startup_labels_all)
        valid = torch.cat(startup_valid_all)
        startup_summary = startup_metrics(
            logits, labels, valid, float(config['frame_rate_hz']),
            int(config['dwn_smple']))
        result.update({
            'startup_loss': startup_loss_sum / startup_count if startup_count else float('nan'),
            **{'startup_' + key: value for key, value in startup_summary.items()},
        })
        leaders = torch.cat(startup_leader_all)
        for name, role_mask in (('first_car', leaders), ('follower', ~leaders)):
            metrics = startup_metrics(
                logits, labels, valid & role_mask,
                float(config['frame_rate_hz']), int(config['dwn_smple']))
            result.update({
                f'startup_{name}_{key}': value for key, value in metrics.items()
            })
    if trajectory_start_counts:
        result['trajectory_start_counts'] = trajectory_start_counts
    return result


def test_ablations(model, test_loader, config, names):
    modules = config['inference_modules']
    baseline = evaluate_loader(model, test_loader, config)
    savelog('Ablation baseline uses the current configuration. Each variant turns off one module.',
            config['ct'])
    for name in (None, *names):
        if name is None:
            result = baseline
        elif not modules.get(name, True):
            savelog(f'Ablation skipped {name} (already disabled)', config['ct'])
            continue
        else:
            original = modules.copy()
            modules[name] = False
            try:
                result = evaluate_loader(model, test_loader, config)
            finally:
                modules.clear()
                modules.update(original)
        label = 'baseline' if name is None else f'{name}=false'
        message = (f'Ablation {label} | ADE {result["ade"]:.6f} m ({result["ade"] - baseline["ade"]:+.6f})'
                   f' | FDE {result["fde"]:.6f} m ({result["fde"] - baseline["fde"]:+.6f})')
        if 'trajectory_start_counts' in result:
            counts = result['trajectory_start_counts']
            message += (' | first-car starts %(first_detected)d/%(first_true)d'
                        ' | first-car false positives %(first_false_positives)d'
                        ' | premature followers %(premature_followers)d/%(pairs)d' % counts)
        savelog(message, config['ct'])


def test_model(model, test_loader, config, *, noise_std_m=None):
    if noise_std_m is None:
        savelog('Starting testing phase', config['ct'])
    else:
        savelog('Starting noisy-history testing phase (coordinate std %.4g m, seed %d)'
                % (noise_std_m, config['seed']), config['ct'])
    if str(config['device']).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = evaluate_loader(model, test_loader, config, noise_std_m=noise_std_m)
    if str(config['device']).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds_per_sample = (time.perf_counter() - start) / len(test_loader.dataset)
    savelog('ADE is: %.3f m\nFDE is: %.3f m\nInference time: %.3f ms/sample'
            % (result['ade'], result['fde'], seconds_per_sample * 1000), config['ct'])
    if 'oracle_ade' in result:
        for name, label in (('top1', 'Top-1'), ('mixture', 'Mixture mean'),
                            ('oracle', 'Oracle candidate selected by minimum ADE')):
            savelog('%s: ADE %.6f m / FDE %.6f m'
                    % (label, result[name + '_ade'], result[name + '_fde']), config['ct'])
    if 'startup_loss' in result:
        savelog('Startup head cross-entropy %.4f, event time MAE %.3f s, event precision %.3f, recall %.3f'
                % (result['startup_loss'], result['startup_time_mae_s'],
                   result['startup_event_precision'], result['startup_event_recall']), config['ct'])
        for role in ('first_car', 'follower'):
            savelog('%s startup rows %d, starts %d, event time MAE %.3f s, precision %.3f, recall %.3f'
                    % (role, result[f'startup_{role}_count'], result[f'startup_{role}_event_count'],
                       result[f'startup_{role}_time_mae_s'], result[f'startup_{role}_event_precision'],
                       result[f'startup_{role}_event_recall']), config['ct'])
    if 'trajectory_start_counts' in result:
        counts = result['trajectory_start_counts']
        savelog('Trajectory starts detected %(first_detected)d/%(first_true)d for first cars, '
                '%(first_false_positives)d false positives out of %(first_predicted)d predictions. '
                'Premature followers %(premature_followers)d/'
                '%(pairs)d observed queue pairs.' % counts, config['ct'])
    return result['predictions'], result['ade'], result['fde']
