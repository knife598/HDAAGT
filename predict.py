"""Predict future meter coordinates from a history-only NumPy archive."""
import argparse

import numpy as np
import torch

from utilz.checkpoint import load_inference_model
from utilz.config import categorical_fields, load_config
from utilz.csv_input import feature_columns, validate_countdown_inputs
from utilz.features import build_features, select_history_agents
from utilz.prep import prepare_history
from utilz.multimodal import point_prediction, trajectory_probabilities, unpack_gmm


@torch.no_grad()
def predict_history(model, raw_history, valid_mask, config, green_phase_age_s=None,
                    red_release_earliest_s=None, *, return_distribution=False):
    """Accept raw history and return meter xy and slot validity."""
    device = next(model.parameters()).device
    raw = torch.as_tensor(raw_history, dtype=torch.float32, device=device)
    valid = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)
    raw_channels = int(config['NFeatures'])
    if raw.ndim != 3 or raw.shape[-1] != raw_channels or raw.size(0) != int(config['sl']):
        raise ValueError('raw_history must have shape (sl, agents, %d) before downsampling' % raw_channels)
    if valid.shape != raw.shape[:2]:
        raise ValueError('valid_mask must have shape (sl, agents)')
    if raw.size(1) > config['Nnodes']:
        raise ValueError('history agent count exceeds Nnodes; select the agents to predict first')
    if not torch.isfinite(raw).all():
        raise ValueError('raw_history must contain finite numbers; use valid_mask for missing detections')
    for index, size in categorical_fields(config):
        values = raw[..., index][valid]
        if ((values != values.round()) | (values < 0) | (values >= size)).any():
            raise ValueError('categorical input channel %d must contain indices from 0 to %d' % (index, size - 1))
    if 'signal_by_zone' in config:
        first_car = feature_columns(config).index('FirstCar')
        validate_countdown_inputs(raw[..., first_car][valid], raw[..., 5:7][valid])
        if config.get('signal_phase_only'):
            raw = raw.clone()
            signals = raw[..., 5:7]
            raw[..., 5:7] = torch.where(signals == -1, -1.0, (signals > 0).to(raw.dtype))
    stride = int(config['dwn_smple'])
    n_agents = raw.size(1)
    selected = select_history_agents(valid, stride, config['Nnodes'])
    eligible = torch.zeros(n_agents, dtype=torch.bool, device=device)
    eligible[selected] = True
    selected_valid = valid[:, selected]
    features = build_features(raw[:, selected], config, selected_valid)[stride - 1::stride]
    sampled_valid = selected_valid[stride - 1::stride]
    padding = config['Nnodes'] - features.size(1)
    if padding:
        features = torch.cat((features, features.new_zeros(features.size(0), padding, features.size(2))), dim=1)
        sampled_valid = torch.cat((sampled_valid, sampled_valid.new_zeros(sampled_valid.size(0), padding)), dim=1)
    distance_m = torch.cdist(features[..., config['xy_indx']], features[..., config['xy_indx']])
    active = sampled_valid & (features[..., 2] != 100) & (features[..., 2] != 200)
    pairs = active.unsqueeze(-1) & active.unsqueeze(-2)
    adjacency = torch.exp(-distance_m / float(config['adjacency_scale_m'])) * pairs
    scene = features.unsqueeze(0)
    valid_batch = sampled_valid.unsqueeze(0)
    model.eval()
    context = {}
    if green_phase_age_s is not None:
        if 'queue_green_profile' not in config:
            raise ValueError('green_phase_age_s requires a queue green profile')
        age = torch.as_tensor(green_phase_age_s, dtype=torch.float32, device=device)
        if age.shape != (2,) or not torch.isfinite(age).all() or ((age < 0) & (age != -1)).any():
            raise ValueError('green_phase_age_s must contain two finite nonnegative ages or -1')
        steps = torch.where(age >= 0, (age * config['frame_rate_hz']).round(), -1).long()
        context['green_phase_age_steps'] = steps.unsqueeze(0)
    if red_release_earliest_s is not None:
        if 'queue_red_guard_margin_s' not in config:
            raise ValueError('red_release_earliest_s requires the queue red guard')
        remaining = torch.as_tensor(red_release_earliest_s, dtype=torch.float32, device=device)
        if remaining.shape != (2,) or not torch.isfinite(remaining).all() or ((remaining < 0) & (remaining != -1)).any():
            raise ValueError('red_release_earliest_s must contain two finite nonnegative waits or -1')
        # Round down so converting seconds into frames cannot extend the hold.
        offsets = torch.where(remaining >= 0, (remaining * config['frame_rate_hz']).floor(), -1).long()
        context['red_release_offset_frames'] = offsets.unsqueeze(0)
    predictions = model(scene, prepare_history(scene, valid_batch), adjacency.unsqueeze(0),
                        valid_batch, **context)
    result = predictions.new_zeros(predictions.size(1), n_agents, 2)
    decoded = point_prediction(predictions, config.get('decode_mode', 'top1'))
    result[:, selected] = decoded[0, :, :selected.numel()]
    if return_distribution:
        details = {}
        if predictions.size(-1) != 2:
            _, means, log_std = unpack_gmm(predictions)
            count = means.size(-2)
            candidates = means.new_zeros(means.size(1), n_agents, count, 2)
            scales = torch.zeros_like(candidates)
            weights = means.new_zeros(n_agents, count)
            candidates[:, selected] = means[0, :, :selected.numel()]
            scales[:, selected] = log_std[0, :, :selected.numel()].clamp(
                float(config.get('gmm_log_std_min', -1.0)),
                float(config.get('gmm_log_std_max', 2.0))).exp()
            weights[selected] = trajectory_probabilities(predictions)[0, :selected.numel()]
            details = {'candidate_xy_m': candidates, 'candidate_weights': weights,
                       'candidate_std_m': scales}
        return result, eligible, details
    return result, eligible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', default='configs/config_sind_gmm_full.yaml')
    parser.add_argument('--checkpoint', action='append', help='Load weights; repeat to average predictions')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    model = load_inference_model(args.checkpoint or [config['Load_Model_Path']], config, device)
    with np.load(args.input, allow_pickle=False) as archive:
        raw = archive['raw_history']
        valid = archive['valid_mask']
        green_age = archive.get('green_phase_age_s')
        red_release = archive.get('red_release_earliest_s')
    predictions, eligible, distribution = predict_history(
        model, raw, valid, config, green_age, red_release, return_distribution=True)
    future_offset_s = ((1 + np.arange(predictions.size(0))) * config['dwn_smple']) / config['frame_rate_hz']
    np.savez_compressed(args.output, predicted_xy_m=predictions.cpu().numpy(),
                        agent_valid=eligible.cpu().numpy(), future_offset_s=future_offset_s,
                        **{key: value.cpu().numpy() for key, value in distribution.items()})


if __name__ == '__main__':
    main()
