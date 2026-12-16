"""Masked regression loss for direct predictions in meters."""
import torch
import torch.nn as nn
from utilz.decode import trajectory_metric_sums


def build_criterion(config):
    if 'fde_loss_weight' in config:
        return DisplacementLoss(float(config['fde_loss_weight']))
    beta = float(config.get('smooth_l1_beta_m', 1.0))
    if beta <= 0:
        raise ValueError("config['smooth_l1_beta_m'] must be positive")
    return nn.SmoothL1Loss(beta=beta, reduction='none')


class DisplacementLoss(nn.Module):
    def __init__(self, fde_weight):
        super().__init__()
        self.fde_weight = fde_weight

    def forward(self, outputs, target, valid):
        ade_sum, ade_count, fde_sum, fde_count = trajectory_metric_sums(outputs, target, valid)
        return ade_sum / ade_count.clamp_min(1) + self.fde_weight * fde_sum / fde_count.clamp_min(1)


def aggregate_loss(criterion, smooth_l1, ade, fde, fde_count):
    if isinstance(criterion, DisplacementLoss):
        return ade + criterion.fde_weight * (fde if fde_count else 0.0)
    return smooth_l1


def compute_loss(outputs, target_xy, valid_mask, config, criterion):
    if outputs.shape != target_xy.shape or outputs.size(-1) != 2:
        raise ValueError('model output and target must have matching [..., 2] shapes')
    valid = valid_mask.to(device=outputs.device, dtype=torch.bool)
    if valid.shape != outputs.shape[:-1]:
        raise ValueError('valid_mask must match model output before the x/y dimension')
    if not torch.isfinite(outputs).all():
        raise FloatingPointError('model produced non-finite meter coordinates')
    if isinstance(criterion, DisplacementLoss):
        return criterion(outputs, target_xy.to(outputs.dtype), valid)
    weights = valid.unsqueeze(-1).expand_as(outputs).to(outputs.dtype)
    loss_values = criterion(outputs, target_xy.to(outputs.dtype))
    return (loss_values * weights).sum() / weights.sum().clamp(min=1.0)


def describe(config):
    if 'fde_loss_weight' in config:
        return 'masked displacement loss: ADE + %g * FDE' % float(config['fde_loss_weight'])
    return 'masked Smooth L1 regression in meters (beta=%g m)' % float(
        config.get('smooth_l1_beta_m', 1.0))
