"""Metrics for direct continuous-coordinate trajectory predictions."""
import torch
from utilz.multimodal import oracle_prediction, point_prediction


def prediction_metric_sums(outputs, target_xy, valid_mask):
    """Aggregate top-1, mixture and same-candidate oracle metrics over valid points."""
    predictions = {'top1': point_prediction(outputs)}
    if outputs.size(-1) != 2:
        predictions.update(
            mixture=point_prediction(outputs, 'mixture'),
            oracle=oracle_prediction(outputs, target_xy, valid_mask))
    return {name: trajectory_metric_sums(prediction, target_xy, valid_mask)
            for name, prediction in predictions.items()}


def trajectory_metric_sums(predicted_xy, target_xy, valid_mask):
    """Return ADE/FDE numerators and counts, ignoring unobserved agent frames."""
    if predicted_xy.shape != target_xy.shape or predicted_xy.size(-1) != 2:
        raise ValueError('predictions and targets must have matching [..., 2] shapes')
    valid = valid_mask.to(device=target_xy.device, dtype=torch.bool)
    if valid.shape != target_xy.shape[:-1]:
        raise ValueError('valid_mask must match all dimensions except x/y')

    distance = torch.linalg.vector_norm(predicted_xy - target_xy, dim=-1)
    ade_sum = (distance * valid.to(distance.dtype)).sum()
    ade_count = valid.sum()

    final_valid = valid[:, -1]
    fde_sum = (distance[:, -1] * final_valid.to(distance.dtype)).sum()
    fde_count = final_valid.sum()
    return ade_sum, ade_count, fde_sum, fde_count


def trajectory_metrics(predicted_xy, target_xy, valid_mask):
    ade_sum, ade_count, fde_sum, fde_count = trajectory_metric_sums(
        predicted_xy, target_xy, valid_mask)
    ade = ade_sum / ade_count.clamp(min=1)
    fde = (fde_sum / fde_count) if fde_count > 0 else fde_sum.new_tensor(float('nan'))
    return predicted_xy, ade, fde


def agent_metrics(predicted_xy, target_xy, valid_mask):
    _, ade, fde = trajectory_metrics(predicted_xy, target_xy, valid_mask)
    return {'ade': float(ade), 'fde': float(fde)}
