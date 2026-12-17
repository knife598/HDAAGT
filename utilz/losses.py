"""Masked regression loss for direct predictions in meters."""
import torch
import torch.nn as nn
from utilz.decode import trajectory_metric_sums
from utilz import gmm_losses


def build_criterion(config):
    if config.get('output_mode', 'regression') == 'gmm':
        return GmmLoss(config)
    if 'fde_loss_weight' in config:
        return DisplacementLoss(float(config['fde_loss_weight']))
    beta = float(config.get('smooth_l1_beta_m', 1.0))
    if beta <= 0:
        raise ValueError("config['smooth_l1_beta_m'] must be positive")
    return nn.SmoothL1Loss(beta=beta, reduction='none')


class GmmLoss(nn.Module):
    """Use jwj's probabilistic objectives on main's absolute-meter future targets."""

    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, outputs, target, valid):
        config = self.config
        kind = config.get('loss_type', 'gmm_nll')
        common = {'n_components': int(config['gmm_components'])}
        gaussian = {
            **common,
            'log_std_min': float(config.get('gmm_log_std_min', -1.0)),
            'log_std_max': float(config.get('gmm_log_std_max', 2.0)),
            'residual_clip': float(config.get('gmm_residual_clip', 20.0)),
        }
        if kind == 'gmm_nll':
            return gmm_losses.gmm_nll_loss(
                outputs, target, valid, **gaussian,
                time_weights=gmm_losses._time_weights(outputs.size(1), config, outputs.device),
                entropy_weight=float(config.get('gmm_entropy_weight', 0.0)))
        if kind == 'gmm_wta':
            return gmm_losses.gmm_wta_loss(
                outputs, target, valid, **gaussian,
                weight_loss_coef=float(config.get('gmm_wta_weight', 1.0)))
        if kind == 'gmm_dad':
            return gmm_losses.gmm_dad_loss(
                outputs, target, valid, **common,
                dad_weight=float(config.get('gmm_dad_weight', 1.0)),
                dad_tau=float(config.get('gmm_dad_tau', 1.0)),
                weight_ce_coef=float(config.get('gmm_dad_weight_ce', 0.1)))
        if kind == 'gmm_mtr':
            return gmm_losses.gmm_mtr_loss(
                outputs, target, valid, **common,
                tau=float(config.get('gmm_mtr_tau', 1.0)),
                ce_weight=float(config.get('gmm_mtr_ce_weight', 1.0)))
        if kind == 'gmm_nll_wta':
            return gmm_losses.gmm_nll_wta_loss(
                outputs, target, valid, **gaussian,
                wta_weight=float(config.get('gmm_nll_wta_weight', 0.5)))
        raise ValueError('unsupported GMM loss_type: %s' % kind)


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
    if isinstance(criterion, GmmLoss):
        expected = (*target_xy.shape[:-1], int(config['gmm_components']) * 5)
        if outputs.shape != expected or valid_mask.shape != target_xy.shape[:-1]:
            raise ValueError('GMM outputs, future targets and validity masks have incompatible shapes')
        if not torch.isfinite(outputs).all():
            raise FloatingPointError('model produced non-finite GMM parameters')
        return criterion(outputs, target_xy.to(outputs.dtype), valid_mask.bool())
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
    if config.get('output_mode', 'regression') == 'gmm':
        return ('masked %s, K=%d, absolute-meter means, world-axis diagonal scales; '
                'top-1 selects one complete trajectory per agent'
                % (config.get('loss_type', 'gmm_nll'), config['gmm_components']))
    if 'fde_loss_weight' in config:
        return 'masked displacement loss: ADE + %g * FDE' % float(config['fde_loss_weight'])
    return 'masked Smooth L1 regression in meters (beta=%g m)' % float(
        config.get('smooth_l1_beta_m', 1.0))
